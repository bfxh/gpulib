//! 两层 conv+bias+ReLU 的 CUDA 链：中间激活留在显存 vs 每层 sync vs CPU round-trip。
//!
//! L1: 16→8 通道，32×32 输入，2x 上采样到 64×64。
//! L2: 8→8 通道，64×64 输入，2x 上采样到 128×128。
//! L1 的输出形状正好是 L2 的输入形状。
//!
//! 只测 dispatch + sync（round-trip 版额外包含一次 download + upload），
//! 不包含上传/编译。所有 buffer 在显存里，L1 的输出直接作为 L2 的输入 binding。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource, PipelineId};
use gpulib_cuda::CudaDevice;
use gpulib_trit::conv::Conv2xFusedSpec;
use std::time::Instant;

fn bench<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        f();
        samples.push(start.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn compile(dev: &CudaDevice, ptx: String, entry: &str) -> PipelineId {
    dev.compile(&Kernel {
        source: KernelSource::Ptx(ptx),
        entry: entry.to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 7],
    })
    .expect("compile conv chain")
}

fn pack_i8(vals: &[i8]) -> Vec<u32> {
    vals.chunks(4)
        .map(|c| {
            let mut w = 0u32;
            for (i, &v) in c.iter().enumerate() {
                w |= ((v as u8) as u32) << (i * 8);
            }
            w
        })
        .collect()
}

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip conv chain bench：{e}");
            return;
        }
    };

    let l1 = Conv2xFusedSpec {
        cout: 8,
        cin: 16,
        h: 128,
        w: 128,
    };
    let l2 = Conv2xFusedSpec {
        cout: 8,
        cin: 8,
        h: 256,
        w: 256,
    };

    let l1_in = l1.cin * (l1.h / 2) * (l1.w / 2);
    let mid = l1.cout * l1.h * l1.w;
    let out = l2.cout * l2.h * l2.w;
    assert_eq!(mid, l2.cin * (l2.h / 2) * (l2.w / 2));

    let input: Vec<f32> = (0..l1_in).map(|i| (i as f32) * 0.0003 - 4.0).collect();
    let weights1: Vec<i8> = (0..l1.cout * l1.cin * 9)
        .map(|i| ((i * 7) % 9) as i8 - 4)
        .collect();
    let weights2: Vec<i8> = (0..l2.cout * l2.cin * 9)
        .map(|i| ((i * 5) % 9) as i8 - 4)
        .collect();
    let p1 = pack_i8(&weights1);
    let p2 = pack_i8(&weights2);
    let scale1 = vec![0.5f32; l1.cout];
    let scale2 = vec![0.5f32; l2.cout];

    let bi = dev.create_buffer(l1_in * 4).expect("input");
    let bm = dev.create_buffer(mid * 4).expect("mid");
    let bo = dev.create_buffer(out * 4).expect("out");
    let bw1 = dev.create_buffer(p1.len() * 4).expect("w1");
    let bw2 = dev.create_buffer(p2.len() * 4).expect("w2");
    let bs1 = dev.create_buffer(l1.cout * 4).expect("s1");
    let bs2 = dev.create_buffer(l2.cout * 4).expect("s2");
    let bb1 = dev.create_buffer(l1.cout * 4).expect("b1");
    let bb2 = dev.create_buffer(l2.cout * 4).expect("b2");
    let bga1 = dev.create_buffer(l1.cout * 4).expect("ga1");
    let bga2 = dev.create_buffer(l2.cout * 4).expect("ga2");
    let bgb1 = dev.create_buffer(l1.cout * 4).expect("gb1");
    let bgb2 = dev.create_buffer(l2.cout * 4).expect("gb2");

    dev.upload(bi, bytemuck::cast_slice(&input)).expect("upload input");
    dev.upload(bw1, bytemuck::cast_slice(&p1)).expect("upload w1");
    dev.upload(bw2, bytemuck::cast_slice(&p2)).expect("upload w2");
    dev.upload(bs1, bytemuck::cast_slice(&scale1)).expect("upload s1");
    dev.upload(bs2, bytemuck::cast_slice(&scale2)).expect("upload s2");
    let zeros = vec![0.0f32; 8];
    let ones = vec![1.0f32; 8];
    dev.upload(bb1, bytemuck::cast_slice(&zeros)).expect("upload b1");
    dev.upload(bb2, bytemuck::cast_slice(&zeros)).expect("upload b2");
    dev.upload(bga1, bytemuck::cast_slice(&ones)).expect("upload ga1");
    dev.upload(bga2, bytemuck::cast_slice(&ones)).expect("upload ga2");
    dev.upload(bgb1, bytemuck::cast_slice(&zeros)).expect("upload gb1");
    dev.upload(bgb2, bytemuck::cast_slice(&zeros)).expect("upload gb2");

    let p1p = compile(
        &dev,
        l1.lower_ptx_tiled_vec4_oc8_pair("conv_l1").expect("l1"),
        "conv_l1",
    );
    let p2p = compile(
        &dev,
        l2.lower_ptx_tiled_vec4_oc8_pair("conv_l2").expect("l2"),
        "conv_l2",
    );

    let g1 = [(l1.w / 16) as u32, (l1.h / 16) as u32, (l1.cout / 8) as u32];
    let g2 = [(l2.w / 16) as u32, (l2.h / 16) as u32, (l2.cout / 8) as u32];
    let b1 = [bi, bw1, bs1, bb1, bga1, bgb1, bm];
    let b2 = [bm, bw2, bs2, bb2, bga2, bgb2, bo];

    let resident = bench(
        || {
            dev.dispatch(p1p, &b1, g1).expect("l1 dispatch");
            dev.dispatch(p2p, &b2, g2).expect("l2 dispatch");
            dev.sync().expect("chain sync");
        },
        21,
    );

    let two_sync = bench(
        || {
            dev.dispatch(p1p, &b1, g1).expect("l1 dispatch");
            dev.sync().expect("l1 sync");
            dev.dispatch(p2p, &b2, g2).expect("l2 dispatch");
            dev.sync().expect("l2 sync");
        },
        21,
    );

    let roundtrip = bench(
        || {
            dev.dispatch(p1p, &b1, g1).expect("l1 dispatch");
            dev.sync().expect("l1 sync");
            let bytes = dev.download(bm).expect("download mid");
            dev.upload(bm, &bytes).expect("upload mid");
            dev.dispatch(p2p, &b2, g2).expect("l2 dispatch");
            dev.sync().expect("l2 sync");
        },
        21,
    );

    println!(
        "conv chain 16→8→8 (128×128, 256×256): resident {:.3} ms, two_sync {:.3} ms, roundtrip {:.3} ms | resident/two_sync {:.2}×, resident/roundtrip {:.2}×",
        resident * 1e3,
        two_sync * 1e3,
        roundtrip * 1e3,
        two_sync / resident,
        roundtrip / resident,
    );

    for b in [
        bi, bm, bo, bw1, bw2, bs1, bs2, bb1, bb2, bga1, bga2, bgb1, bgb2,
    ] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
