//! 同一份 2x conv + bias + ReLU 计算，naive 全局读 vs 16×16 shared-memory tile
//! vs 4 oc/block + 4 px/thread。
//!
//! 只测 dispatch + sync，不包含上传/编译。正确性由 `tests/conv_fusion_cuda.rs` 覆盖。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource, PipelineId};
use gpulib_cuda::CudaDevice;
use gpulib_trit::conv::Conv2xFusedSpec;
use std::time::Instant;

fn bench<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn compile(dev: &CudaDevice, ptx: String, entry: &str, workgroup: [u32; 3]) -> PipelineId {
    dev.compile(&Kernel {
        source: KernelSource::Ptx(ptx),
        entry: entry.to_string(),
        workgroup,
        bindings: vec![BindingKind::Storage; 7],
    })
    .expect("compile conv")
}

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip conv bench：{e}");
            return;
        }
    };

    // 可选命令行参数：输出边长（默认 1024，必须是 16 的倍数）。
    let size = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1024);
    assert!(size >= 16 && size % 16 == 0, "size 必须是 16 的倍数");
    let batch = std::env::args()
        .nth(2)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2);
    assert!(batch > 0, "batch 必须大于 0");
    let spec = Conv2xFusedSpec {
        cout: 8,
        cin: 16,
        h: size,
        w: size,
    };
    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let in_plane = ih * iw;
    let out_plane = spec.h * spec.w;
    let in_batch = spec.cin * in_plane;
    let out_batch = spec.cout * out_plane;

    let input: Vec<f32> = (0..batch * in_batch)
        .map(|i| (i as f32) * 0.0001 - 3.0)
        .collect();
    let raw_weights: Vec<i8> = (0..spec.cout * spec.cin * 9)
        .map(|i| ((i * 7) % 9) as i8 - 4)
        .collect();
    let weights: Vec<u32> = raw_weights
        .chunks(4)
        .map(|c| {
            let mut w = 0u32;
            for (i, &v) in c.iter().enumerate() {
                w |= ((v as u8) as u32) << (i * 8);
            }
            w
        })
        .collect();
    let scale = vec![0.5f32; spec.cout];
    let bias = vec![0.0f32; spec.cout];
    let ga = vec![1.0f32; spec.cout];
    let gb = vec![0.0f32; spec.cout];

    let bi = dev.create_buffer(input.len() * 4).expect("input");
    let bw = dev.create_buffer(weights.len() * 4).expect("weights");
    let bs = dev.create_buffer(scale.len() * 4).expect("scale");
    let bb = dev.create_buffer(bias.len() * 4).expect("bias");
    let bga = dev.create_buffer(ga.len() * 4).expect("ga");
    let bgb = dev.create_buffer(gb.len() * 4).expect("gb");
    let bo = dev.create_buffer(batch * out_batch * 4).expect("out");
    dev.upload(bi, bytemuck::cast_slice(&input)).expect("upload input");
    dev.upload(bw, bytemuck::cast_slice(&weights)).expect("upload weights");
    dev.upload(bs, bytemuck::cast_slice(&scale)).expect("upload scale");
    dev.upload(bb, bytemuck::cast_slice(&bias)).expect("upload bias");
    dev.upload(bga, bytemuck::cast_slice(&ga)).expect("upload ga");
    dev.upload(bgb, bytemuck::cast_slice(&gb)).expect("upload gb");

    let naive = compile(
        &dev,
        spec.lower_ptx("conv_naive").expect("naive"),
        "conv_naive",
        [256, 1, 1],
    );
    let tiled = compile(
        &dev,
        spec.lower_ptx_tiled("conv_tiled").expect("tiled"),
        "conv_tiled",
        [256, 1, 1],
    );
    let vec4 = compile(
        &dev,
        spec.lower_ptx_tiled_vec4("conv_vec4").expect("vec4"),
        "conv_vec4",
        [256, 1, 1],
    );
    let vec4_oc8 = compile(
        &dev,
        spec.lower_ptx_tiled_vec4_oc8("conv_vec4_oc8")
            .expect("vec4 oc8"),
        "conv_vec4_oc8",
        [512, 1, 1],
    );
    let vec4_oc8_pair = compile(
        &dev,
        spec.lower_ptx_tiled_vec4_oc8_pair("conv_vec4_oc8_pair")
            .expect("vec4 oc8 pair"),
        "conv_vec4_oc8_pair",
        [256, 1, 1],
    );
    let vec4_oc8_pair_batch = compile(
        &dev,
        spec.lower_ptx_tiled_vec4_oc8_pair_batch("conv_vec4_oc8_pair_batch", batch)
            .expect("vec4 oc8 pair batch"),
        "conv_vec4_oc8_pair_batch",
        [256, 1, 1],
    );

    let total = (spec.cout * out_plane) as u32;
    let naive_groups = [total.div_ceil(256), 1, 1];
    let tiled_groups = [(spec.w / 16) as u32, (spec.h / 16) as u32, spec.cout as u32];
    let vec4_groups = [
        (spec.w / 16) as u32,
        (spec.h / 16) as u32,
        (spec.cout / 4) as u32,
    ];
    let vec4_oc8_groups = [
        (spec.w / 16) as u32,
        (spec.h / 16) as u32,
        (spec.cout / 8) as u32,
    ];
    let vec4_oc8_pair_groups = vec4_oc8_groups;
    let vec4_oc8_pair_batch_groups = [
        (spec.w / 16) as u32,
        (spec.h / 16) as u32,
        (batch * (spec.cout / 8)) as u32,
    ];
    let buffers = [bi, bw, bs, bb, bga, bgb, bo];

    let naive_time = bench(
        || {
            dev.dispatch(naive, &buffers, naive_groups).expect("naive dispatch");
            dev.sync().expect("naive sync");
        },
        3,
    );
    let tiled_time = bench(
        || {
            dev.dispatch(tiled, &buffers, tiled_groups).expect("tiled dispatch");
            dev.sync().expect("tiled sync");
        },
        3,
    );
    let vec4_time = bench(
        || {
            dev.dispatch(vec4, &buffers, vec4_groups).expect("vec4 dispatch");
            dev.sync().expect("vec4 sync");
        },
        3,
    );
    let vec4_oc8_time = bench(
        || {
            dev.dispatch(vec4_oc8, &buffers, vec4_oc8_groups)
                .expect("vec4 oc8 dispatch");
            dev.sync().expect("vec4 oc8 sync");
        },
        3,
    );
    let vec4_oc8_pair_time = bench(
        || {
            dev.dispatch(vec4_oc8_pair, &buffers, vec4_oc8_pair_groups)
                .expect("vec4 oc8 pair dispatch");
            dev.sync().expect("vec4 oc8 pair sync");
        },
        3,
    );
    let vec4_oc8_pair_batch_time = bench(
        || {
            dev.dispatch(
                vec4_oc8_pair_batch,
                &buffers,
                vec4_oc8_pair_batch_groups,
            )
            .expect("vec4 oc8 pair batch dispatch");
            dev.sync().expect("vec4 oc8 pair batch sync");
        },
        3,
    );

    println!(
        "conv {}x{} cout={} cin={} batch={}: naive {:.3} ms, tiled {:.3} ms, vec4 {:.3} ms, oc8 {:.3} ms, oc8_pair {:.3} ms, oc8_pair_batch {:.3} ms ({:.3} ms/img) | vec4/tiled {:.2}×, pair/vec4 {:.2}×, pair_batch/img vs pair {:.2}×",
        spec.h,
        spec.w,
        spec.cout,
        spec.cin,
        batch,
        naive_time * 1e3,
        tiled_time * 1e3,
        vec4_time * 1e3,
        vec4_oc8_time * 1e3,
        vec4_oc8_pair_time * 1e3,
        vec4_oc8_pair_batch_time * 1e3,
        vec4_oc8_pair_batch_time * 1e3 / batch as f64,
        tiled_time / vec4_time,
        vec4_time / vec4_oc8_pair_time,
        vec4_oc8_pair_time / (vec4_oc8_pair_batch_time / batch as f64),
    );

    for b in [bi, bw, bs, bb, bga, bgb, bo] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
