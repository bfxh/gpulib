//! 双 stream 重叠基准：同一份 CONV_TILED workload 的两组独立输出，
//! 对比“串行两条 stream”和“两条 stream 同时提交”的墙钟时间。
//!
//! 说明：这是性能基准，不进 conformance。两条 stream 会轮询绑定 queue 0/1；
//! 如果驱动/负载不允许重叠，`parallel / serial` 会接近 1.0，不会硬说并行。

use gpulib_core::{upload_f32, BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const CONV_TILED_SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Workload {
    bufs: Vec<Buffer>,
    groups: [u32; 3],
}

fn make_workload(
    dev: &VulkanDevice,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    batch: usize,
) -> Workload {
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
    Workload {
        bufs: vec![b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params],
        groups: [(per_img * batch) as u32, 1, 1],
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

    // 每个 workload 只有 1 个 workgroup，但每 stream 连续 dispatch 8 次：
    // 单个 kernel 故意不占满 GPU，且单次 GPU 时间足够长，便于观察 queue 重叠。
    let (cin, cout, h, w, batch) = (4096usize, 32usize, 16usize, 16usize, 1usize);
    let repeats = 8usize;
    let w0 = make_workload(&dev, cin, cout, h, w, batch);
    let w1 = make_workload(&dev, cin, cout, h, w, batch);

    let pipe = dev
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

    let s0 = dev.create_stream().expect("创建 stream 0");
    let s1 = dev.create_stream().expect("创建 stream 1");

    // 预热 + 正确性冒烟：能跑完、不报错。
    for w in [&w0, &w1] {
        for _ in 0..4 {
            s0.dispatch(pipe, &w.bufs, w.groups).expect("预热 dispatch");
        }
        s0.sync().expect("预热 sync");
    }

    let serial = bench(
        || {
            for w in [&w0, &w1] {
                for _ in 0..repeats {
                    s0.dispatch(pipe, &w.bufs, w.groups)
                        .expect("serial dispatch");
                }
                let e = s0.submit().expect("serial submit");
                s0.wait(e).expect("serial wait");
            }
        },
        10,
    );

    let parallel = bench(
        || {
            // 先把两条 stream 都录完，再连续 submit，避免“先提交 s0 后 GPU 已开工”
            // 带来的提交时间差。
            for _ in 0..repeats {
                s0.dispatch(pipe, &w0.bufs, w0.groups)
                    .expect("parallel dispatch 0");
            }
            for _ in 0..repeats {
                s1.dispatch(pipe, &w1.bufs, w1.groups)
                    .expect("parallel dispatch 1");
            }
            let e0 = s0.submit().expect("parallel submit 0");
            let e1 = s1.submit().expect("parallel submit 1");
            s0.wait(e0).expect("parallel wait 0");
            s1.wait(e1).expect("parallel wait 1");
        },
        10,
    );

    let speedup = serial / parallel;
    println!("\nCONV_TILED cin={cin} cout={cout} h={h} w={w} batch={batch}");
    println!(
        "  两组独立 workload｜每组 {} workgroups × {} 次 dispatch",
        w0.groups[0], repeats
    );
    println!("  串行两条 stream：{:>8.3} ms", serial * 1e3);
    println!("  并行两条 stream：{:>8.3} ms", parallel * 1e3);
    println!("  speedup（串行/并行）：{:>5.2}×", speedup);
    if speedup >= 1.2 {
        println!("  结论：达到 ≥1.2× 重叠门。");
    } else {
        println!("  结论：未达到 ≥1.2×；可能受负载/驱动/队列调度限制。");
    }
}
