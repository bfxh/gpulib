//! 验证库 API：`Device::download_q8`——内置量化，只回读 1/4 数据。
//!
//! 相比手动拼 quantize kernel 的 example，这里调用方只需一句 `download_q8`。

use gpulib_core::{upload_f32, Device};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let n = 1 << 20; // 1M 个 f32 = 4 MB → int8 1 MB
    let scale = 0.01f32;
    let inp: Vec<f32> = (0..n)
        .map(|i| (i as f32 * 0.001).sin() * 0.5 + 0.5)
        .collect();
    let b = dev.create_buffer(n * 4).expect("分配");
    upload_f32(&dev, b, &inp).expect("上传");

    // 一行 API
    let q = dev.download_q8(b, scale).expect("download_q8");
    assert_eq!(q.len(), n, "元素数应保持一致");
    let mut max_err = 0.0f32;
    for (orig, qv) in inp.iter().zip(&q) {
        max_err = max_err.max((*qv as f32 * scale - orig).abs());
    }
    println!(
        "download_q8：{n} 个元素｜最大误差 {max_err:.4e}（阈值 scale/2 = {:.4e}）",
        scale / 2.0
    );
    assert!(
        max_err <= scale / 2.0 + 1e-6,
        "量化误差超标：{max_err} > {}",
        scale / 2.0
    );

    let iters = 5usize;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = dev.download_q8(b, scale).expect("download_q8");
    }
    println!(
        "download_q8：{:.2} ms/次（4 MB f32 输入，只回读 1 MB int8）",
        start.elapsed().as_secs_f64() / iters as f64 * 1e3
    );
    println!("库 API 验收通过：download_q8 把回读量压到 1/4，调用方无需拼 kernel");
}
