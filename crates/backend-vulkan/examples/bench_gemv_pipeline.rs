//! 批处理对真实 GEMV 的影响：单次提交 vs 连续累积后一次提交。
//!
//! `bench_overhead` 显示最小负载下「dispatch + sync」固定开销约 50~60 µs，而
//! GEMV（M=K=4096，权重 4.2 MB）理论计算只要约 23 µs——固定开销占大头。
//!
//! 但命令是累积提交的（P1 批处理）：连续 N 次 dispatch 只付一次提交开销。
//! 本 bench 量化这个摊薄效应，回答「该优化单次提交，还是该改 API 形态」。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");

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

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let (m, k) = (4096usize, 4096usize);
    let words = m * k / 32;

    // 三值权重：pos/neg 双位平面（与 bench_gemv 的双数组路径一致）
    let wpos = vec![0x5555_5555u32; words];
    let wneg = vec![0u32; words];
    let xw = k / 32;
    let xpos = vec![0x5555_5555u32; xw];
    let xneg = vec![0u32; xw];

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &u32s_bytes(data)).expect("上传");
        b
    };
    let b_wpos = mk(&wpos);
    let b_wneg = mk(&wneg);
    let b_xpos = mk(&xpos);
    let b_xneg = mk(&xneg);
    let b_y = dev.create_buffer(m * 4).expect("y");
    let b_p = params_buf(&dev, m as u32, k as u32);

    let pipe = dev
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
    let groups = [(m as u32).div_ceil(256), 1, 1];

    // 基线：单次 dispatch + sync
    let t1 = bench(30, || {
        dev.dispatch(pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y, b_p], groups)
            .expect("派发");
        dev.sync().expect("同步");
    });

    println!("\nGEMV M={m} K={k}（权重 {:.1} MB，三值双位平面）", words as f64 * 8.0 / 1e6);
    println!("  单次 dispatch + sync：{:>8.2} µs", t1 * 1e6);

    // 批量：N 次 dispatch 累积，最后提交一次
    println!("\n  批量（命令累积，一次提交）");
    println!("   N  |   总时间   | 摊薄每次 | 相对单次");
    for &n in &[4usize, 16, 32, 64] {
        let t = bench(15, || {
            for _ in 0..n {
                dev.dispatch(pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y, b_p], groups)
                    .expect("派发");
            }
            dev.sync().expect("同步");
        });
        let per = t * 1e6 / n as f64;
        println!(
            "  {:>3} | {:>8.1} µs | {:>7.2} µs | {:>5.2}×",
            n,
            t * 1e6,
            per,
            t1 * 1e6 / per
        );
    }

    println!(
        "\n  理论计算时间（4.2 MB / 185 GB/s 上界）：约 {:.1} µs",
        4.2e6 / 185e9 * 1e6
    );
}
