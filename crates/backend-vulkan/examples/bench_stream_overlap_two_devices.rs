//! 双 stream 重叠基准（双 VkDevice 对照）：conv 和 gemm 分别跑在两个独立的
//! `VulkanDevice` 上，绕过“同一 VkDevice 内两个 compute queue 被驱动别名”的变量。
//!
//! 串行：device0 上先跑 8 次 conv，再跑 8 次 gemm。
//! 并行：device0 跑 conv，device1 跑 gemm，先录完再连续 submit。
//! 这是性能基准，不进 conformance；不达标就如实打印。

use gpulib_core::{upload_f32, BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const CONV_TILED_SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");
const GEMM_TILED_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_tiled.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct ConvWorkload {
    bufs: Vec<Buffer>,
    groups: [u32; 3],
}

fn make_conv(
    dev: &VulkanDevice,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    batch: usize,
) -> ConvWorkload {
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9;

    let inp = vec![0.01f32; batch * cin * ih * iw];
    let wgt = vec![0x0101_0101u32; cout * words];
    let scale = vec![0.5f32; cout];
    let bias = vec![0.0f32; cout];
    let ga = vec![1.0f32; cout];
    let gb = vec![0.0f32; cout];

    let buf_f32 = |data: &[f32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        upload_f32(dev, b, data).expect("上传");
        b
    };
    let b_inp = buf_f32(&inp);
    let b_wgt = {
        let b = dev.create_buffer(wgt.len() * 4).expect("分配 wgt");
        dev.upload(b, &u32_bytes(&wgt)).expect("上传 wgt");
        b
    };
    let b_scale = buf_f32(&scale);
    let b_bias = buf_f32(&bias);
    let b_ga = buf_f32(&ga);
    let b_gb = buf_f32(&gb);
    let b_out = dev
        .create_buffer(batch * cout * h * w * 4)
        .expect("分配 out");
    let params: Vec<u32> = vec![
        cout as u32,
        cin as u32,
        h as u32,
        w as u32,
        words as u32,
        batch as u32,
    ];
    let b_params = {
        let b = dev.create_buffer(params.len() * 4).expect("分配 P");
        dev.upload(b, &u32_bytes(&params)).expect("上传 P");
        b
    };

    let blocks = cout / 32;
    let per_img = (w / 16) * (h / 16) * blocks;
    ConvWorkload {
        bufs: vec![b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params],
        groups: [(per_img * batch) as u32, 1, 1],
    }
}

struct GemmWorkload {
    bufs: Vec<Buffer>,
    groups: [u32; 3],
}

fn make_gemm(dev: &VulkanDevice, m: usize, k: usize, batch: usize) -> GemmWorkload {
    let words = k / 16;
    let wgt = vec![0x0101_0101u32; m * words];
    let x = vec![0x0101_0101u32; batch * words];
    let y = vec![0i32; m * batch];

    let b_w = {
        let b = dev.create_buffer(wgt.len() * 4).expect("分配 w");
        dev.upload(b, &u32_bytes(&wgt)).expect("上传 w");
        b
    };
    let b_x = {
        let b = dev.create_buffer(x.len() * 4).expect("分配 x");
        dev.upload(b, &u32_bytes(&x)).expect("上传 x");
        b
    };
    let b_y = {
        let b = dev.create_buffer(y.len() * 4).expect("分配 y");
        dev.upload(
            b,
            &u32_bytes(&y.into_iter().map(|v| v as u32).collect::<Vec<_>>()),
        )
        .expect("上传 y");
        b
    };
    let params = [m as u32, k as u32, batch as u32, 0u32];
    let b_p = {
        let b = dev.create_buffer(16).expect("分配 P");
        dev.upload(b, &u32_bytes(&params)).expect("上传 P");
        b
    };

    GemmWorkload {
        bufs: vec![b_w, b_x, b_y, b_p],
        groups: [1, 1, 1],
    }
}

fn compile_conv(dev: &VulkanDevice) -> gpulib_core::PipelineId {
    dev.compile(&Kernel {
        source: KernelSource::SpirV(spv_words(CONV_TILED_SPV)),
        entry: "main".to_string(),
        workgroup: [128, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    })
    .expect("编译 conv_tiled")
}

fn compile_gemm(dev: &VulkanDevice) -> gpulib_core::PipelineId {
    dev.compile(&Kernel {
        source: KernelSource::SpirV(spv_words(GEMM_TILED_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    })
    .expect("编译 gemm_trit_tiled")
}

fn bench(mut f: impl FnMut(), iters: usize) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    let d0 = VulkanDevice::new().expect("创建 device 0");
    let d1 = VulkanDevice::new().expect("创建 device 1");
    println!("device0：{}｜device1：{}", d0.name(), d1.name());

    let (cin, cout, h, w, batch) = (4096usize, 32usize, 16usize, 16usize, 1usize);
    let repeats = 8usize;
    let conv0 = make_conv(&d0, cin, cout, h, w, batch);
    let gemm0 = make_gemm(&d0, 1024, 4096, 64);
    let gemm1 = make_gemm(&d1, 1024, 4096, 64);

    let conv_pipe0 = compile_conv(&d0);
    let gemm_pipe0 = compile_gemm(&d0);
    let gemm_pipe1 = compile_gemm(&d1);

    let s0 = d0.create_stream().expect("创建 stream 0");
    let s1 = d1.create_stream().expect("创建 stream 1");

    for _ in 0..3 {
        s0.dispatch(conv_pipe0, &conv0.bufs, conv0.groups)
            .expect("预热 conv0");
        s0.dispatch(gemm_pipe0, &gemm0.bufs, gemm0.groups)
            .expect("预热 gemm0");
        s1.dispatch(gemm_pipe1, &gemm1.bufs, gemm1.groups)
            .expect("预热 gemm1");
    }
    s0.sync().expect("预热 sync 0");
    s1.sync().expect("预热 sync 1");

    let serial = bench(
        || {
            for _ in 0..repeats {
                s0.dispatch(conv_pipe0, &conv0.bufs, conv0.groups)
                    .expect("serial conv");
            }
            let e0 = s0.submit().expect("serial submit conv");
            s0.wait(e0).expect("serial wait conv");
            for _ in 0..repeats {
                s0.dispatch(gemm_pipe0, &gemm0.bufs, gemm0.groups)
                    .expect("serial gemm");
            }
            let e1 = s0.submit().expect("serial submit gemm");
            s0.wait(e1).expect("serial wait gemm");
        },
        10,
    );

    let parallel = bench(
        || {
            for _ in 0..repeats {
                s0.dispatch(conv_pipe0, &conv0.bufs, conv0.groups)
                    .expect("parallel conv");
            }
            for _ in 0..repeats {
                s1.dispatch(gemm_pipe1, &gemm1.bufs, gemm1.groups)
                    .expect("parallel gemm");
            }
            let e0 = s0.submit().expect("parallel submit conv");
            let e1 = s1.submit().expect("parallel submit gemm");
            s0.wait(e0).expect("parallel wait conv");
            s1.wait(e1).expect("parallel wait gemm");
        },
        10,
    );

    let speedup = serial / parallel;
    println!("\n双 VkDevice：device0 CONV_TILED vs device1 GEMM_TRIT_TILED");
    println!(
        "  conv：{} workgroups × {repeats}｜gemm：{} workgroups × {repeats}",
        conv0.groups[0], gemm1.groups[0]
    );
    println!("  串行同 device0：{:>8.3} ms", serial * 1e3);
    println!("  并行双 device：{:>8.3} ms", parallel * 1e3);
    println!("  speedup（串行/并行）：{:>5.2}×", speedup);
    if speedup >= 1.2 {
        println!("  结论：双 device 能重叠，瓶颈在单 VkDevice 的 queue alias。");
    } else {
        println!("  结论：双 device 也没有重叠，问题不在单设备 queue alias，可能是负载/驱动调度。");
    }
}
