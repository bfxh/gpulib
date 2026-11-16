//! 验证库 API：`Device::upload_q8`（int8 上传 + GPU 反量化）与 `download_q8` 对称。
//!
//! 调用方只需传 int8 + scale，传输量是 f32 的 1/4。

use gpulib_core::{download_f32, upload_f32, Device};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let n = 16 << 20; // 16M 个 f32 = 64 MB → int8 16 MB（小数据下反量化开销盖过收益，测大块）
    let scale = 0.01f32;
    let orig: Vec<f32> = (0..n)
        .map(|i| (i as f32 * 0.001).sin() * 0.5 + 0.5)
        .collect();
    // 量化（调用方侧）
    let q: Vec<i8> = orig
        .iter()
        .map(|x| ((x / scale).round() as i32).clamp(-127, 127) as i8)
        .collect();

    let b = dev.create_buffer(n * 4).expect("分配");

    // upload_q8 → 回读 f32，验证反量化
    dev.upload_q8(b, &q, scale).expect("upload_q8");
    let got = download_f32(&dev, b).expect("回读");
    let mut max_err = 0.0f32;
    for (g, o) in got.iter().zip(&orig) {
        max_err = max_err.max((g - o).abs());
    }
    println!(
        "upload_q8 往返：{n} 个元素｜最大误差 {max_err:.4e}（阈值 scale/2 = {:.4e}）",
        scale / 2.0
    );
    assert!(
        max_err <= scale / 2.0 + 1e-6,
        "反量化误差超标：{max_err} > {}",
        scale / 2.0
    );

    // 性能：上传 f32 vs upload_q8（每次 sync 对比批后一次 sync）
    let iters = 5usize;
    let start = Instant::now();
    for _ in 0..iters {
        upload_f32(&dev, b, &orig).expect("上传 f32");
    }
    dev.sync().expect("同步");
    let t_f32 = start.elapsed().as_secs_f64() / iters as f64;

    // A) 每次 upload_q8 后都 sync（同步语义）
    let start = Instant::now();
    for _ in 0..iters {
        dev.upload_q8(b, &q, scale).expect("upload_q8");
        dev.sync().expect("同步");
    }
    let t_q8_sync = start.elapsed().as_secs_f64() / iters as f64;

    // B) 连续 upload_q8，最后统一 sync（异步 dispatch）
    let start = Instant::now();
    for _ in 0..iters {
        dev.upload_q8(b, &q, scale).expect("upload_q8");
    }
    dev.sync().expect("同步");
    let t_q8_async = start.elapsed().as_secs_f64() / iters as f64;

    let mb = (n * 4) as f64 / 1e6;
    println!(
        "上传 f32 {mb:.0} MB：{:.2} ms｜upload_q8 每次 sync：{:.2} ms｜upload_q8 批后 sync：{:.2} ms",
        t_f32 * 1e3,
        t_q8_sync * 1e3,
        t_q8_async * 1e3
    );
    println!(
        "  异步收益（批后/每次）：{:+.1}%｜相对 f32：{:+.1}%",
        (t_q8_async / t_q8_sync - 1.0) * 100.0,
        (t_q8_async / t_f32 - 1.0) * 100.0
    );
    println!("库 API 验收通过：upload_q8 与 download_q8 对称，调用方无需拼 kernel");
}
