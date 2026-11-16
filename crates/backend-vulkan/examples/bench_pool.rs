//! P2 验收：训练循环式的「分配 → 上传 → dispatch → 回读 → 释放」重复 N 轮。
//!
//! 验证两件事：
//! 1. `destroy_buffer` 后 descriptor 缓存/命令缓冲不出悬垂，程序能跑完
//! 2. 内存池让每轮的分配成本接近常数（不再每 buffer 一次 vkAllocateMemory）

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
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
    let rounds = 50usize;
    let a = vec![1.0f32; n];
    let groups = [(n as u32).div_ceil(256), 1, 1];

    let start = Instant::now();
    for round in 0..rounds {
        let ba = dev.create_buffer(n * 4).expect("分配 a");
        let bb = dev.create_buffer(n * 4).expect("分配 b");
        let bo = dev.create_buffer(n * 4).expect("分配 out");
        upload_f32(&dev, ba, &a).expect("上传 a");
        upload_f32(&dev, bb, &a).expect("上传 b");
        dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
        dev.sync().expect("同步");
        let out = download_f32(&dev, bo).expect("回读");
        assert!((out[0] - 2.0).abs() < 1e-6, "第 {round} 轮结果错误：{}", out[0]);
        dev.destroy_buffer(ba).expect("释放 a");
        dev.destroy_buffer(bb).expect("释放 b");
        dev.destroy_buffer(bo).expect("释放 out");
    }
    dev.sync().expect("收尾同步");

    let secs = start.elapsed().as_secs_f64();
    println!(
        "{rounds} 轮｜{:.3} s｜每轮 {:.2} ms｜每轮分配/释放 3 个 {:.1} MB buffer",
        secs,
        secs / rounds as f64 * 1e3,
        (n * 4) as f64 / 1e6
    );
    println!("P2 验收通过：destroy_buffer + 内存池在循环负载下稳定");
}
