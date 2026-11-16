//! fp16 回读验收：正确性（对照 f32 原值）+ 带宽（vs 全量 f32 回读）。
//!
//! `download_f16` 在 GPU 内用 `pack2x16float` 把 2 个 f32 压成 1 个 u32，
//! 回读量减半，CPU 侧再解包回 f32。不依赖 `VK_KHR_16bit_storage`。

use gpulib_core::{Device, download_f32, upload_f32};
use gpulib_vulkan::VulkanDevice;
use std::hint::black_box;
use std::time::Instant;

/// fp16 有 10 位尾数 → 相对误差上界 2^-11 ≈ 4.88e-4；次正规数最小步长 2^-24 ≈ 5.96e-8。
fn f16_tolerance(expected: f32) -> f32 {
    expected.abs() * 4.9e-4 + 6.0e-8
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // ---- 段 1：正确性（覆盖零、次正规、正规、fp16 上界附近、负数）----
    let src: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.5,
        0.1,
        0.2,
        3.141_592_7,
        -2.718_281_8,
        1e-5,
        -1e-5,
        6e-8, // fp16 次正规区间（最小正规 6.10e-5，最小次正规 5.96e-8）
        -6e-8,
        0.000_123_45,
        1024.0,
        65_504.0, // fp16 最大正规数
        -65_504.0,
        123.456,
        -0.000_976_562_5,
    ];
    let b = dev.create_buffer(src.len() * 4).expect("分配");
    upload_f32(&dev, b, &src).expect("上传");
    dev.sync().expect("同步");

    let got = dev.download_f16(b).expect("fp16 回读");
    assert_eq!(got.len(), src.len(), "回读元素数不一致");
    let mut worst = 0.0f32;
    for (i, (&want, &have)) in src.iter().zip(got.iter()).enumerate() {
        let err = (want - have).abs();
        assert!(
            err <= f16_tolerance(want),
            "第 {i} 个元素超差：want {want}，got {have}，err {err} > {}",
            f16_tolerance(want)
        );
        // 用「误差 / 容差」衡量最坏情况，1.0 表示刚好临界。
        worst = worst.max(err / f16_tolerance(want));
    }
    println!(
        "段 1（{} 个元素，含次正规/上界）：ε = {:.3}（1.0 = 临界）",
        src.len(),
        worst
    );

    // 奇数长度：最后一个 word 的 .y 必须补 0，不能多吐元素。
    let odd: Vec<f32> = vec![1.0, 2.0, 3.0];
    let ob = dev.create_buffer(odd.len() * 4).expect("分配");
    upload_f32(&dev, ob, &odd).expect("上传");
    let odd_got = dev.download_f16(ob).expect("奇长度回读");
    assert_eq!(
        odd_got.len(),
        3,
        "奇数长度回读元素数错误：{}",
        odd_got.len()
    );
    assert!(
        (odd_got[2] - 3.0).abs() < 1e-3,
        "奇数长度末元素错误：{}",
        odd_got[2]
    );
    println!(
        "段 1b（奇数长度 3 元素）：回读 {} 个，末元素 {:.3}",
        odd_got.len(),
        odd_got[2]
    );
    let _ = dev.destroy_buffer(ob);

    // fp16 上溢：70000 超出 fp16 最大值，应变成 Inf（这是 fp16 的固有限制，
    // 调用方需要知道自己数据范围；int8 路径则靠 scale 覆盖全量程）。
    let big = vec![70_000.0f32];
    let bb = dev.create_buffer(4).expect("分配");
    upload_f32(&dev, bb, &big).expect("上传");
    let big_got = dev.download_f16(bb).expect("溢出回读");
    println!(
        "段 1c（70000 超出 fp16 量程）：{:+e}（Inf 属预期）",
        big_got[0]
    );
    let _ = dev.destroy_buffer(bb);
    let _ = dev.destroy_buffer(b);

    // ---- 段 2：带宽（不同规模，f32 全量 vs fp16 减半）----
    let iters = 5usize;
    println!("段 2（回读耗时，{iters} 次取平均）：");
    for &mb in &[4usize, 16, 64] {
        let n = mb * 1_000_000 / 4;
        let data = vec![1.5f32; n];
        let buf = dev.create_buffer(n * 4).expect("分配");
        upload_f32(&dev, buf, &data).expect("上传");
        dev.sync().expect("同步");

        let start = Instant::now();
        for _ in 0..iters {
            black_box(download_f32(&dev, buf).expect("回读 f32"));
        }
        let t32 = start.elapsed().as_secs_f64() / iters as f64;

        let start = Instant::now();
        for _ in 0..iters {
            black_box(dev.download_f16(buf).expect("回读 f16"));
        }
        let t16 = start.elapsed().as_secs_f64() / iters as f64;

        let f32_bytes = (n * 4) as f64;
        let f16_bytes = (n.div_ceil(2) * 4) as f64;
        println!(
            "  {:>3} MB：f32 {:>6.2} ms（{:>5.1} GB/s）｜f16 {:>6.2} ms（{:>5.1} GB/s）｜传输 {:.1} → {:.1} MB，耗时 {:.1}%",
            mb,
            t32 * 1e3,
            f32_bytes / t32 / 1e9,
            t16 * 1e3,
            f16_bytes / t16 / 1e9,
            f32_bytes / 1e6,
            f16_bytes / 1e6,
            (1.0 - t16 / t32) * 100.0
        );
        let _ = dev.destroy_buffer(buf);
    }

    println!("fp16 回读验收通过：精度在 fp16 容差内，回读量减半");
}
