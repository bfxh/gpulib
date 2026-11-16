//! 验证异步 dispatch：连续 N 个 kernel 一次提交，vs 每个 kernel 后都提交。
//!
//! 异步的收益 = 「省掉的 fence 次数 × 单次 fence 开销」，所以用小 kernel（fence 主导）
//! 才能量出来；对大 kernel，fence 会被计算时间淹没。

use gpulib_core::{upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let n = 1 << 20; // 1M 元素，单次 dispatch 只有几十微秒
    let a = vec![1.0f32; n];
    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bo = dev.create_buffer(n * 4).expect("分配 out");
    upload_f32(&dev, ba, &a).expect("上传 a");
    upload_f32(&dev, bb, &a).expect("上传 b");
    dev.sync().expect("同步");

    let kernel = Kernel {
        source: KernelSource::SpirV(
            SPV.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    let n_kernels = 10usize;
    let iters = 5usize;

    // A) 每个 kernel 后都 sync（同步语义）
    let start = Instant::now();
    for _ in 0..iters {
        for _ in 0..n_kernels {
            dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
            dev.sync().expect("同步");
        }
    }
    let t_sync = start.elapsed().as_secs_f64() / iters as f64;

    // B) 连续 dispatch，批后一次 sync（异步）
    let start = Instant::now();
    for _ in 0..iters {
        for _ in 0..n_kernels {
            dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
        }
        dev.sync().expect("同步");
    }
    let t_async = start.elapsed().as_secs_f64() / iters as f64;

    println!(
        "{n_kernels} 个 kernel/批：每次 sync {:.2} ms｜批后 sync {:.2} ms｜收益 {:.1}%",
        t_sync * 1e3,
        t_async * 1e3,
        (1.0 - t_async / t_sync) * 100.0
    );
    println!(
        "  单次 sync 均摊：{:.3} ms｜单次 dispatch 均摊：{:.3} ms",
        t_sync / n_kernels as f64 * 1e3,
        t_async / n_kernels as f64 * 1e3
    );
}
