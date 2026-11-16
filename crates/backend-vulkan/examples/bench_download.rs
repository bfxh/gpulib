//! 单独测 download 的开销：buffer 已就绪，重复回读 N 次。
//! 目的是把 35 ms/次 的异常开销从 dispatch 里剥离出来。

use gpulib_core::{download_f32, upload_many_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let words: Vec<u32> = SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let kernel = Kernel {
        source: KernelSource::SpirV(words),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译");

    let n = 1_000_000usize;
    let a = vec![1.0f32; n];
    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bo = dev.create_buffer(n * 4).expect("分配 out");
    upload_many_f32(&dev, &[(ba, a.as_slice()), (bb, a.as_slice())]).expect("上传");
    let groups = [(n as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let iters = 20usize;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = download_f32(&dev, bo).expect("回读");
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "download（4 MB，{} 次）：{:.2} ms/次｜{:.1} GB/s",
        iters,
        secs / iters as f64 * 1e3,
        (iters * n * 4) as f64 / secs / 1e9
    );

    let start = Instant::now();
    for _ in 0..iters {
        let _ = dev.sync().expect("同步");
    }
    println!("纯 sync：{:.3} ms/次", start.elapsed().as_secs_f64() / iters as f64 * 1e3);
}
