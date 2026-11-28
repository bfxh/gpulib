//! 两层 conv+bias+ReLU 的 CUDA 链正确性：L1 输出直接作为 L2 输入，不回读 CPU。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::conv::Conv2xFusedSpec;

fn cuda() -> CudaDevice {
    match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip conv chain：{e}");
            std::process::exit(0);
        }
    }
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

fn cpu_conv(
    spec: &Conv2xFusedSpec,
    input: &[f32],
    weights: &[i8],
    scale: &[f32],
    bias: &[f32],
    ga: &[f32],
    gb: &[f32],
) -> Vec<f32> {
    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let in_plane = ih * iw;
    let out_plane = spec.h * spec.w;
    let mut out = vec![0.0f32; spec.cout * out_plane];
    for oc in 0..spec.cout {
        for y in 0..spec.h {
            for x in 0..spec.w {
                let mut acc = 0.0f32;
                for c in 0..spec.cin {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (iy, ix) = spec.input_coord(y, x, ky, kx);
                            if iy >= 0 && iy < ih as isize && ix >= 0 && ix < iw as isize {
                                let k = c * 9 + ky * 3 + kx;
                                acc += input[c * in_plane + iy as usize * iw + ix as usize]
                                    * weights[oc * spec.cin * 9 + k] as f32;
                            }
                        }
                    }
                }
                let v = ((acc * scale[oc] + bias[oc]) * ga[oc] + gb[oc]).max(0.0);
                out[oc * out_plane + y * spec.w + x] = v;
            }
        }
    }
    out
}

#[test]
fn conv_chain_matches_cpu() {
    let l1 = Conv2xFusedSpec {
        cout: 8,
        cin: 8,
        h: 32,
        w: 32,
    };
    let l2 = Conv2xFusedSpec {
        cout: 8,
        cin: 8,
        h: 64,
        w: 64,
    };
    let l1_in = l1.cin * (l1.h / 2) * (l1.w / 2);
    let mid = l1.cout * l1.h * l1.w;
    let out_n = l2.cout * l2.h * l2.w;
    assert_eq!(mid, l2.cin * (l2.h / 2) * (l2.w / 2));

    let dev = cuda();
    let input: Vec<f32> = (0..l1_in).map(|i| (i as f32) * 0.01 - 2.0).collect();
    let w1: Vec<i8> = (0..l1.cout * l1.cin * 9)
        .map(|i| ((i * 7) % 9) as i8 - 4)
        .collect();
    let w2: Vec<i8> = (0..l2.cout * l2.cin * 9)
        .map(|i| ((i * 5) % 9) as i8 - 4)
        .collect();
    let scale1: Vec<f32> = (0..l1.cout).map(|i| 0.5 + i as f32 * 0.05).collect();
    let scale2: Vec<f32> = (0..l2.cout).map(|i| 0.4 + i as f32 * 0.07).collect();
    let bias1: Vec<f32> = (0..l1.cout).map(|i| i as f32 * 0.1 - 0.3).collect();
    let bias2: Vec<f32> = (0..l2.cout).map(|i| i as f32 * 0.2 - 0.6).collect();
    let ga1 = vec![1.0f32; l1.cout];
    let ga2 = vec![1.0f32; l2.cout];
    let gb1 = vec![-0.1f32; l1.cout];
    let gb2 = vec![-0.2f32; l2.cout];

    let expect_mid = cpu_conv(&l1, &input, &w1, &scale1, &bias1, &ga1, &gb1);
    let expect = cpu_conv(&l2, &expect_mid, &w2, &scale2, &bias2, &ga2, &gb2);

    let bi = dev.create_buffer(l1_in * 4).expect("input");
    let bm = dev.create_buffer(mid * 4).expect("mid");
    let bo = dev.create_buffer(out_n * 4).expect("out");
    let bw1 = dev.create_buffer(pack_i8(&w1).len() * 4).expect("w1");
    let bw2 = dev.create_buffer(pack_i8(&w2).len() * 4).expect("w2");
    let bs1 = dev.create_buffer(l1.cout * 4).expect("s1");
    let bs2 = dev.create_buffer(l2.cout * 4).expect("s2");
    let bb1 = dev.create_buffer(l1.cout * 4).expect("b1");
    let bb2 = dev.create_buffer(l2.cout * 4).expect("b2");
    let bga1 = dev.create_buffer(l1.cout * 4).expect("ga1");
    let bga2 = dev.create_buffer(l2.cout * 4).expect("ga2");
    let bgb1 = dev.create_buffer(l1.cout * 4).expect("gb1");
    let bgb2 = dev.create_buffer(l2.cout * 4).expect("gb2");

    dev.upload(bi, bytemuck::cast_slice(&input)).expect("upload input");
    dev.upload(bw1, bytemuck::cast_slice(&pack_i8(&w1))).expect("upload w1");
    dev.upload(bw2, bytemuck::cast_slice(&pack_i8(&w2))).expect("upload w2");
    dev.upload(bs1, bytemuck::cast_slice(&scale1)).expect("upload s1");
    dev.upload(bs2, bytemuck::cast_slice(&scale2)).expect("upload s2");
    dev.upload(bb1, bytemuck::cast_slice(&bias1)).expect("upload b1");
    dev.upload(bb2, bytemuck::cast_slice(&bias2)).expect("upload b2");
    dev.upload(bga1, bytemuck::cast_slice(&ga1)).expect("upload ga1");
    dev.upload(bga2, bytemuck::cast_slice(&ga2)).expect("upload ga2");
    dev.upload(bgb1, bytemuck::cast_slice(&gb1)).expect("upload gb1");
    dev.upload(bgb2, bytemuck::cast_slice(&gb2)).expect("upload gb2");

    let p1 = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(l1.lower_ptx_tiled_vec4_oc8_pair("conv_l1").unwrap()),
            entry: "conv_l1".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 7],
        })
        .expect("compile l1");
    let p2 = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(l2.lower_ptx_tiled_vec4_oc8_pair("conv_l2").unwrap()),
            entry: "conv_l2".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 7],
        })
        .expect("compile l2");

    let g1 = [(l1.w / 16) as u32, (l1.h / 16) as u32, (l1.cout / 8) as u32];
    let g2 = [(l2.w / 16) as u32, (l2.h / 16) as u32, (l2.cout / 8) as u32];
    dev.dispatch(p1, &[bi, bw1, bs1, bb1, bga1, bgb1, bm], g1)
        .expect("dispatch l1");
    dev.dispatch(p2, &[bm, bw2, bs2, bb2, bga2, bgb2, bo], g2)
        .expect("dispatch l2");
    dev.sync().expect("sync chain");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    for i in 0..got.len() {
        let tol = 1e-3f32.max(expect[i].abs() * 1e-5);
        assert!(
            (got[i] - expect[i]).abs() <= tol,
            "i={i}: got {}, expected {} (tol {tol})",
            got[i],
            expect[i]
        );
    }
    println!("conv chain OK: {} outputs", got.len());
}
