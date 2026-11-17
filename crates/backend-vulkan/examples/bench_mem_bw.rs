//! 显存带宽上限：扫数据量，确认「超出 L2 之后」的纯读带宽能到多少。
//!
//! 背景：decode QK^T 的 trit 侧只测到 230 GB/s，而 bench_trit_bw 在 L2 内
//! （16.8 MB）能到 900 GB/s。差别不是「优化与否」，而是**被什么带宽限制**：
//!   - L2 内 → 受 L2 带宽限制（约 900 GB/s）
//!   - 超出 L2 → 受显存带宽限制（RTX 4060 Ti 规格 288 GB/s）
//!
//! 本 bench 扫多个数据量，画「数据量 → 带宽」曲线，找出真实的显存带宽上限。
//! 如果 134 MB 时也在 230~280 GB/s，那 QK^T 就已到顶，warp 协作没有空间。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SUM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/sum_trit.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, n: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&n.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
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
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());
    println!("（RTX 4060 Ti 规格带宽：288 GB/s，L2 约 32 MB）");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SUM_TRIT_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 sum_trit");

    // 扫元素规模：8M / 16M / 32M / 64M / 134M
    let scales = [
        8_388_608usize,  // trit 2 MB
        16_777_216,      // 4 MB
        33_554_432,      // 8 MB
        67_108_864,      // 17 MB（仍在 L2 内）
        134_217_728,     // 34 MB（刚超出 L2，与 QK^T 同量级）
        268_435_456,     // 67 MB（明确超出）
    ];

    println!("\n  元素数 | trit 权重 | 单次带宽 | 批处理带宽 | 相对 288 GB/s");
    println!("  -------|-----------|----------|------------|---------------");

    for &elements in &scales {
        let trit_words = elements / 32;
        let trit_bytes = trit_words * 4 * 2;

        let pos = vec![0x5555_5555u32; trit_words];
        let neg = vec![0xAAAA_AAAAu32; trit_words];
        let b_pos = dev.create_buffer(trit_words * 4).expect("pos");
        let b_neg = dev.create_buffer(trit_words * 4).expect("neg");
        dev.upload(b_pos, &u32s_bytes(&pos)).expect("上传 pos");
        dev.upload(b_neg, &u32s_bytes(&neg)).expect("上传 neg");
        let b_out = dev.create_buffer(trit_words * 4).expect("out");
        let b_p = params_buf(&dev, trit_words as u32);

        let g = [(trit_words as u32).div_ceil(256), 1, 1];

        let t1 = bench(10, || {
            dev.dispatch(pipe, &[b_pos, b_neg, b_out, b_p], g)
                .expect("派发");
            dev.sync().expect("同步");
        });
        let n = 16usize;
        let tn = bench(8, || {
            for _ in 0..n {
                dev.dispatch(pipe, &[b_pos, b_neg, b_out, b_p], g)
                    .expect("派发");
            }
            dev.sync().expect("同步");
        }) / n as f64;

        let bw1 = trit_bytes as f64 / t1 / 1e9;
        let bwn = trit_bytes as f64 / tn / 1e9;

        println!(
            "  {:>7} | {:>6.1} MB | {:>5.0} GB/s | {:>7.0} GB/s | {:>5.1}%",
            elements,
            trit_bytes as f64 / 1e6,
            bw1,
            bwn,
            bwn / 288.0 * 100.0
        );

        // 释放，避免下一轮叠加占用
        let _ = (b_pos, b_neg, b_out, b_p);
    }

    println!("\n  解读：L2 内（<32 MB）能跑高带宽；超出后会被显存带宽压住。");
    println!("  若 134 MB 时仍在 230~280 GB/s，说明 decode QK^T（230 GB/s）已经到顶。");
}
