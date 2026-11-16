//! 带宽证明：相同参数量下，三进制（2 bit/参数）vs int8（8 bit/参数）的读取时间。
//!
//! 两个 kernel 都只做「读 + 归约」，避免算力差异干扰。若纯 memory-bound，
//! 时间比应接近数据量比（4:1）。
//!
//! 存储布局：
//!   int8  每 word 装 4 个 int8   → N/4 word  → N/4 字节… 即 8 bit/参数
//!   trit  每 word 覆盖 32 个 trit → N/32 word × 2（pos+neg）→ N/16 字节… 即 2 bit/参数

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SUM_I8_SPV: &[u8] = include_bytes!("../../../kernels/sum_i8.spv");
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
    let buf = dev.create_buffer(16).expect("分配 params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

/// 预热一次，然后取 iters 次里的最小值。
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

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // 参数量：64 MiB 个参数
    let params = 64usize * 1024 * 1024;
    let i8_words = params / 4;
    let trit_words = params / 32;
    let i8_bytes = i8_words * 4;
    let trit_bytes = trit_words * 4 * 2; // pos + neg

    // ---------------- int8（8 bit/参数）----------------
    let i8_data = vec![0x01010101u32; i8_words];
    let raw_i8: Vec<u8> = i8_data.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_i8 = dev.create_buffer(i8_bytes).expect("分配 int8 权重");
    dev.upload(b_i8, &raw_i8).expect("上传 int8");
    let b_i8_out = dev.create_buffer(i8_words * 4).expect("分配 out");
    let b_i8_p = params_buf(&dev, i8_words as u32);
    let i8_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SUM_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 sum_i8");
    let groups_i8 = [(i8_words as u32).div_ceil(256), 1, 1];
    let t_i8 = bench(10, || {
        dev.dispatch(i8_pipe, &[b_i8, b_i8_out, b_i8_p], groups_i8)
            .expect("派发 int8");
        dev.sync().expect("同步");
    });

    // ---------------- trit（2 bit/参数）----------------
    let pos = vec![0x55555555u32; trit_words];
    let neg = vec![0xAAAAAAAAu32; trit_words];
    let raw_pos: Vec<u8> = pos.iter().flat_map(|x| x.to_le_bytes()).collect();
    let raw_neg: Vec<u8> = neg.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_pos = dev.create_buffer(trit_words * 4).expect("分配 pos");
    let b_neg = dev.create_buffer(trit_words * 4).expect("分配 neg");
    dev.upload(b_pos, &raw_pos).expect("上传 pos");
    dev.upload(b_neg, &raw_neg).expect("上传 neg");
    let b_trit_out = dev.create_buffer(trit_words * 4).expect("分配 out");
    let b_trit_p = params_buf(&dev, trit_words as u32);
    let trit_pipe = dev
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
    let groups_trit = [(trit_words as u32).div_ceil(256), 1, 1];
    let t_trit = bench(10, || {
        dev.dispatch(
            trit_pipe,
            &[b_pos, b_neg, b_trit_out, b_trit_p],
            groups_trit,
        )
        .expect("派发 trit");
        dev.sync().expect("同步");
    });

    // 批处理口径：摊掉约 60 µs 的提交开销后的真实带宽
    let bn = 32usize;
    let t_trit_batch = bench(10, || {
        for _ in 0..bn {
            dev.dispatch(
                trit_pipe,
                &[b_pos, b_neg, b_trit_out, b_trit_p],
                groups_trit,
            )
            .expect("派发 trit");
        }
        dev.sync().expect("同步");
    }) / bn as f64;

    // ---------------- 报告 ----------------
    let bw_i8 = i8_bytes as f64 / t_i8 / 1e9;
    let bw_trit = trit_bytes as f64 / t_trit / 1e9;

    println!("\n参数量 {} 万", params / 10_000);
    println!(
        "  int8（8 bit/参数）：{:>6.1} MB｜{:>7.3} ms｜{:>6.1} GB/s",
        i8_bytes as f64 / 1e6,
        t_i8 * 1e3,
        bw_i8
    );
    println!(
        "  trit（2 bit/参数）：{:>6.1} MB｜{:>7.3} ms｜{:>6.1} GB/s",
        trit_bytes as f64 / 1e6,
        t_trit * 1e3,
        bw_trit
    );
    println!(
        "  trit 批处理口径（N={bn}）：{:>7.3} ms｜{:>6.1} GB/s",
        t_trit_batch * 1e3,
        trit_bytes as f64 / t_trit_batch / 1e9
    );
    println!(
        "\n  数据量比 {:.2}×｜时间比 {:.2}×",
        i8_bytes as f64 / trit_bytes as f64,
        t_i8 / t_trit
    );
    println!("  若纯 memory-bound，时间比应接近数据量比（4×）。");
}
