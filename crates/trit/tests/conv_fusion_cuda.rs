//! conv3x3(2x) + scale/bias + affine + ReLU 的 CUDA 正确性测试。
//!
//! naive、16×16 tiled、4 oc/block vec4、8 oc/block 512 线程、8 oc/block
//! 每线程 2 oc，以及 pair batch=2 的 CPU 对照。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::conv::Conv2xFusedSpec;

fn cuda() -> CudaDevice {
    match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip conv fusion：{e}");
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

fn check(spec: Conv2xFusedSpec, mode: u8) {
    check_batch(spec, mode, 1);
}

fn check_batch(spec: Conv2xFusedSpec, mode: u8, batch: usize) {
    let dev = cuda();
    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let in_plane = ih * iw;
    let out_plane = spec.h * spec.w;
    let in_batch = spec.cin * in_plane;
    let out_batch = spec.cout * out_plane;

    let input: Vec<f32> = (0..batch * in_batch)
        .map(|i| (i as f32) * 0.03125 - 1.0)
        .collect();
    let mut weights = vec![0i8; spec.cout * spec.cin * 9];
    for oc in 0..spec.cout {
        for k in 0..spec.cin * 9 {
            weights[oc * spec.cin * 9 + k] = (((oc * 11 + k * 7) % 9) as i8) - 4;
        }
    }
    let packed = pack_i8(&weights);
    assert_eq!(packed.len(), spec.cout * spec.words());

    let scale: Vec<f32> = (0..spec.cout).map(|oc| 0.5 + oc as f32 * 0.1).collect();
    let bias: Vec<f32> = (0..spec.cout).map(|oc| oc as f32 * 0.2 - 0.4).collect();
    let ga: Vec<f32> = (0..spec.cout).map(|oc| 1.0 + oc as f32 * 0.05).collect();
    let gb: Vec<f32> = (0..spec.cout).map(|oc| -0.15 * oc as f32).collect();

    let (ptx, entry) = match mode {
        0 => (
            spec.lower_ptx("conv_bias_relu").expect("lower conv"),
            "conv_bias_relu",
        ),
        1 => (
            spec.lower_ptx_tiled("conv_bias_relu_tiled")
                .expect("lower tiled conv"),
            "conv_bias_relu_tiled",
        ),
        2 => (
            spec.lower_ptx_tiled_vec4("conv_bias_relu_vec4")
                .expect("lower vec4 tiled conv"),
            "conv_bias_relu_vec4",
        ),
        3 => (
            spec.lower_ptx_tiled_vec4_oc8("conv_bias_relu_vec4_oc8")
                .expect("lower vec4 oc8 tiled conv"),
            "conv_bias_relu_vec4_oc8",
        ),
        4 => (
            spec.lower_ptx_tiled_vec4_oc8_pair("conv_bias_relu_vec4_oc8_pair")
                .expect("lower vec4 oc8 pair tiled conv"),
            "conv_bias_relu_vec4_oc8_pair",
        ),
        5 => (
            spec.lower_ptx_tiled_vec4_oc8_pair_batch("conv_bias_relu_vec4_oc8_pair_batch", batch)
                .expect("lower vec4 oc8 pair batch"),
            "conv_bias_relu_vec4_oc8_pair_batch",
        ),
        _ => unreachable!(),
    };

    let bi = dev.create_buffer(input.len() * 4).expect("input");
    let bw = dev.create_buffer(packed.len() * 4).expect("weights");
    let bs = dev.create_buffer(scale.len() * 4).expect("scale");
    let bb = dev.create_buffer(bias.len() * 4).expect("bias");
    let bga = dev.create_buffer(ga.len() * 4).expect("ga");
    let bgb = dev.create_buffer(gb.len() * 4).expect("gb");
    let bo = dev.create_buffer(batch * out_batch * 4).expect("out");

    dev.upload(bi, bytemuck::cast_slice(&input)).expect("upload input");
    dev.upload(bw, bytemuck::cast_slice(&packed)).expect("upload weights");
    dev.upload(bs, bytemuck::cast_slice(&scale)).expect("upload scale");
    dev.upload(bb, bytemuck::cast_slice(&bias)).expect("upload bias");
    dev.upload(bga, bytemuck::cast_slice(&ga)).expect("upload ga");
    dev.upload(bgb, bytemuck::cast_slice(&gb)).expect("upload gb");

    let workgroup = if mode == 3 { [512, 1, 1] } else { [256, 1, 1] };
    let kernel = Kernel {
        source: KernelSource::Ptx(ptx),
        entry: entry.into(),
        workgroup,
        bindings: vec![BindingKind::Storage; 7],
    };
    let pipe = dev.compile(&kernel).expect("compile conv");

    let groups = match mode {
        0 => {
            let total = (spec.cout * out_plane) as u32;
            [total.div_ceil(256), 1, 1]
        }
        1 => [(spec.w / 16) as u32, (spec.h / 16) as u32, spec.cout as u32],
        2 => [(spec.w / 16) as u32, (spec.h / 16) as u32, (spec.cout / 4) as u32],
        3 => [(spec.w / 16) as u32, (spec.h / 16) as u32, (spec.cout / 8) as u32],
        4 => [(spec.w / 16) as u32, (spec.h / 16) as u32, (spec.cout / 8) as u32],
        5 => [
            (spec.w / 16) as u32,
            (spec.h / 16) as u32,
            (batch * (spec.cout / 8)) as u32,
        ],
        _ => unreachable!(),
    };
    dev.dispatch(pipe, &[bi, bw, bs, bb, bga, bgb, bo], groups)
        .expect("dispatch conv");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    for b in 0..batch {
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
                                    acc += input[b * in_batch
                                        + c * in_plane
                                        + iy as usize * iw
                                        + ix as usize]
                                        * weights[oc * spec.cin * 9 + k] as f32;
                                }
                            }
                        }
                    }
                    let expected = ((acc * scale[oc] + bias[oc]) * ga[oc] + gb[oc]).max(0.0);
                    let idx = b * out_batch + oc * out_plane + y * spec.w + x;
                    assert!(
                        (got[idx] - expected).abs() <= 1e-3,
                        "mode={mode} batch={b} oc={oc} y={y} x={x}: got {}, expected {expected}",
                        got[idx]
                    );
                }
            }
        }
    }
}

#[test]
fn conv_bias_relu_naive_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 4,
            cin: 4,
            h: 8,
            w: 8,
        },
        0,
    );
}

#[test]
fn conv_bias_relu_tiled_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 4,
            cin: 4,
            h: 32,
            w: 32,
        },
        1,
    );
}

#[test]
fn conv_bias_relu_tiled_cin8_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 2,
            cin: 8,
            h: 48,
            w: 48,
        },
        1,
    );
}

#[test]
fn conv_bias_relu_vec4_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 4,
            cin: 4,
            h: 32,
            w: 32,
        },
        2,
    );
}

#[test]
fn conv_bias_relu_vec4_cin8_cout8_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 8,
            cin: 8,
            h: 32,
            w: 32,
        },
        2,
    );
}

#[test]
fn conv_bias_relu_vec4_oc8_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 8,
            cin: 4,
            h: 32,
            w: 32,
        },
        3,
    );
}

#[test]
fn conv_bias_relu_vec4_oc8_pair_matches_cpu() {
    check(
        Conv2xFusedSpec {
            cout: 8,
            cin: 8,
            h: 32,
            w: 32,
        },
        4,
    );
}

#[test]
fn conv_bias_relu_vec4_oc8_pair_batch2_matches_cpu() {
    check_batch(
        Conv2xFusedSpec {
            cout: 8,
            cin: 8,
            h: 32,
            w: 32,
        },
        5,
        2,
    );
}
