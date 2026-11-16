//! P0 性能基线：vector add 的有效带宽（GB/s）与单次 dispatch 延迟。
//!
//! 有效字节数按「读 a + 读 b + 写 out」= 12 字节/元素计。
//! P0 的 dispatch 是同步的（内部 fence 等待），因此这里测的是端到端延迟。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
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
    let pipe = dev.compile(&kernel).expect("编译内核");

    for &n in &[1_000_000usize, 4_000_000, 16_000_000] {
        let ba = dev.create_buffer(n * 4).expect("分配 a");
        let bb = dev.create_buffer(n * 4).expect("分配 b");
        let bo = dev.create_buffer(n * 4).expect("分配 out");
        let groups = [(n as u32).div_ceil(256), 1, 1];

        for _ in 0..3 {
            dev.dispatch(pipe, &[ba, bb, bo], groups).expect("预热");
        }
        dev.sync().expect("同步");

        let iters = 20usize;
        let start = Instant::now();
        for _ in 0..iters {
            dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
        }
        dev.sync().expect("同步");
        let secs = start.elapsed().as_secs_f64();

        let bytes = (n as f64) * 12.0 * (iters as f64);
        let gbps = bytes / secs / 1e9;
        println!(
            "n={:>9}｜{} 次｜{:.4} s｜{:.1} GB/s｜单次 {:.3} ms",
            n,
            iters,
            secs,
            gbps,
            secs / iters as f64 * 1e3
        );
    }
}
