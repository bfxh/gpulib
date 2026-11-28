//! 双 stream 重叠基准（独立 pipeline 对照）：conv_tiled 与 gemm_trit_tiled
//! 是两个不同的 shader/pipeline，排除“同 pipeline 被驱动串行化”的可能。
//!
//! 串行：同一条 stream 先跑 8 次 conv，再跑 8 次 gemm。
//! 并行：两条 stream 分别跑 conv / gemm，先录完再连续 submit。
//! 这是性能基准，不进 conformance；不达标就如实打印，不硬说并行。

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
    let wgt = vec![0x0101_0101u32; cout * words]; // 每字节 1，避免全 0 被优化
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
    // 每字 0x01010101，避免 0 被驱动/编译器走快速路径。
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
        // m=1024, R=4, 256 线程正好一个 workgroup。
        groups: [1, 1, 1],
    }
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
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!(
        "设备：{}（multi_queue={}）",
        dev.name(),
        dev.caps().multi_queue
    );

    let (cin, cout, h, w, batch) = (4096usize, 32usize, 16usize, 16usize, 1usize);
    let repeats = 8usize;
    let conv = make_conv(&dev, cin, cout, h, w, batch);
    // 把 gemm 的单次时长压到和 conv 同一量级（8 次约 45–60 ms），
    // 否则并行时间会被更长的 gemm 单独支配，看不出是否重叠。
    let gemm = make_gemm(&dev, 1024, 4096, 64);

    let conv_pipe = dev
        .compile(&Kernel {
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
        .expect("编译 conv_tiled");
    let gemm_pipe = dev
        .compile(&Kernel {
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
        .expect("编译 gemm_trit_tiled");

    let s0 = dev.create_stream().expect("创建 stream 0");
    let s1 = dev.create_stream().expect("创建 stream 1");

    // 预热：两条 pipeline 各跑几遍，别把首次编译/上传算进基准。
    for _ in 0..3 {
        s0.dispatch(conv_pipe, &conv.bufs, conv.groups)
            .expect("预热 conv");
        s1.dispatch(gemm_pipe, &gemm.bufs, gemm.groups)
            .expect("预热 gemm");
    }
    s0.sync().expect("预热 sync 0");
    s1.sync().expect("预热 sync 1");

    let serial = bench(
        || {
            for _ in 0..repeats {
                s0.dispatch(conv_pipe, &conv.bufs, conv.groups)
                    .expect("serial conv");
            }
            let e0 = s0.submit().expect("serial submit conv");
            s0.wait(e0).expect("serial wait conv");
            for _ in 0..repeats {
                s0.dispatch(gemm_pipe, &gemm.bufs, gemm.groups)
                    .expect("serial gemm");
            }
            let e1 = s0.submit().expect("serial submit gemm");
            s0.wait(e1).expect("serial wait gemm");
        },
        10,
    );

    let parallel = bench(
        || {
            // 两条都录完再连续 submit，避免先提交 s0 后 GPU 已经开工。
            for _ in 0..repeats {
                s0.dispatch(conv_pipe, &conv.bufs, conv.groups)
                    .expect("parallel conv");
            }
            for _ in 0..repeats {
                s1.dispatch(gemm_pipe, &gemm.bufs, gemm.groups)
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
    println!("\n独立 pipeline：CONV_TILED vs GEMM_TRIT_TILED");
    println!(
        "  conv：{} workgroups × {repeats}｜gemm：{} workgroups × {repeats}",
        conv.groups[0], gemm.groups[0]
    );
    println!("  串行同一条 stream：{:>8.3} ms", serial * 1e3);
    println!("  并行两条 stream：{:>8.3} ms", parallel * 1e3);
    println!("  speedup（串行/并行）：{:>5.2}×", speedup);
    if speedup >= 1.2 {
        println!("  结论：达到 ≥1.2× 重叠门（独立 pipeline）。");
    } else {
        println!("  结论：未达到 ≥1.2×；不是同 pipeline 串行化，需查驱动 queue alias/负载占用。");
    }
}
