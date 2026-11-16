//! 批处理口径下 trit vs int8：把两种精度放进同一条提交曲线。
//!
//! 背景：现有所有 bench 都是「dispatch + sync」配对，每次付约 50~60 µs 的
//! 提交开销（`bench_overhead` 已分解）。而 LLM 推理是连续多步、不会每步同步。
//! 若只测单次口径，trit 与 int8 都被同一笔固定开销稀释，比值会失真。
//!
//! 本 bench 对两种精度同时跑 N = 1/4/16/32/64 的批处理曲线，给出：
//!   - 各自每次摊薄时间
//!   - trit 相对 int8 的加速比随 N 的变化

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_I8_SPV: &[u8] = include_bytes!("../../../kernels/gemv_i8.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, m: u32, k: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&m.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    let buf = dev.create_buffer(16).expect("params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

fn bench<F: Fn()>(iters: usize, f: F) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let (m, k) = (4096usize, 4096usize);
    let groups = [(m as u32).div_ceil(256), 1, 1];

    // ---------------- 三值（双位平面，4.2 MB）----------------
    let tw = m * k / 32;
    let wpos = vec![0x5555_5555u32; tw];
    let wneg = vec![0u32; tw];
    let xw = k / 32;
    let xpos = vec![0x5555_5555u32; xw];
    let xneg = vec![0u32; xw];

    let mk_u32 = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &u32s_bytes(data)).expect("上传");
        b
    };
    let b_wpos = mk_u32(&wpos);
    let b_wneg = mk_u32(&wneg);
    let b_xpos = mk_u32(&xpos);
    let b_xneg = mk_u32(&xneg);
    let b_y_trit = dev.create_buffer(m * 4).expect("y");
    let b_p_trit = params_buf(&dev, m as u32, k as u32);

    let trit_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_trit");

    // ---------------- int8（16.8 MB）----------------
    let iw = m * k / 4;
    let w_i8 = vec![0x0101_0101u32; iw];
    let b_w_i8 = mk_u32(&w_i8);
    let x_f32 = vec![1.0f32; k];
    let b_x_f32 = dev.create_buffer(k * 4).expect("x");
    dev.upload(b_x_f32, &f32s_bytes(&x_f32)).expect("上传 x");
    let b_y_i8 = dev.create_buffer(m * 4).expect("y");
    let b_p_i8 = params_buf(&dev, m as u32, k as u32);

    let i8_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_i8");

    let run_trit = |n: usize| {
        bench(15, || {
            for _ in 0..n {
                dev.dispatch(
                    trit_pipe,
                    &[b_wpos, b_wneg, b_xpos, b_xneg, b_y_trit, b_p_trit],
                    groups,
                )
                .expect("派发 trit");
            }
            dev.sync().expect("同步");
        })
    };
    let run_i8 = |n: usize| {
        bench(15, || {
            for _ in 0..n {
                dev.dispatch(i8_pipe, &[b_w_i8, b_x_f32, b_y_i8, b_p_i8], groups)
                    .expect("派发 int8");
            }
            dev.sync().expect("同步");
        })
    };

    println!(
        "\nGEMV M={m} K={k}｜trit 权重 {:.1} MB（2 bit/参数），int8 权重 {:.1} MB（8 bit/参数）",
        tw as f64 * 8.0 / 1e6,
        iw as f64 * 4.0 / 1e6
    );
    println!("\n  N  |  trit µs/次 | int8 µs/次 | 加速比 | trit 相对自身单次");
    println!(" ----|------------|------------|--------|-------------------");

    let mut base_trit = 0.0f64;
    for (idx, &n) in [1usize, 4, 16, 32, 64].iter().enumerate() {
        let t_trit = run_trit(n) * 1e6 / n as f64;
        let t_i8 = run_i8(n) * 1e6 / n as f64;
        if idx == 0 {
            base_trit = t_trit;
        }
        println!(
            " {:>3} | {:>10.2} | {:>10.2} | {:>5.2}× | {:>5.2}×",
            n,
            t_trit,
            t_i8,
            t_i8 / t_trit,
            base_trit / t_trit
        );
    }

    println!("\n  理论（按 185 GB/s 上界）：trit {:.1} µs/次，int8 {:.1} µs/次",
        4.2e6 / 185e9 * 1e6, 16.8e6 / 185e9 * 1e6);
}
