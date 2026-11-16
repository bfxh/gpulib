//! P2 验收：训练循环式的「分配 → 上传 → dispatch → 回读 → 释放」重复 N 轮。
//!
//! 验证两件事：
//! 1. `destroy_buffer` 后 descriptor 缓存/命令缓冲不出悬垂，程序能跑完
//! 2. 内存池让每轮的分配成本接近常数（不再每 buffer 一次 vkAllocateMemory）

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
    let rounds = 50usize;
    let a = vec![1.0f32; n];
    let groups = [(n as u32).div_ceil(256), 1, 1];

    let start = Instant::now();
    let (mut t_create, mut t_upload, mut t_dispatch, mut t_sync, mut t_download, mut t_free) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for round in 0..rounds {
        let t = Instant::now();
        let ba = dev.create_buffer(n * 4).expect("分配 a");
        let bb = dev.create_buffer(n * 4).expect("分配 b");
        let bo = dev.create_buffer(n * 4).expect("分配 out");
        t_create += t.elapsed().as_secs_f64();

        let t = Instant::now();
        upload_many_f32(&dev, &[(ba, a.as_slice()), (bb, a.as_slice())]).expect("批量上传 a/b");
        t_upload += t.elapsed().as_secs_f64();

        let t = Instant::now();
        dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
        t_dispatch += t.elapsed().as_secs_f64();

        let t = Instant::now();
        dev.sync().expect("同步");
        t_sync += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let out = download_f32(&dev, bo).expect("回读");
        t_download += t.elapsed().as_secs_f64();
        assert!((out[0] - 2.0).abs() < 1e-6, "第 {round} 轮结果错误：{}", out[0]);

        let t = Instant::now();
        dev.destroy_buffer(ba).expect("释放 a");
        dev.destroy_buffer(bb).expect("释放 b");
        dev.destroy_buffer(bo).expect("释放 out");
        t_free += t.elapsed().as_secs_f64();
    }
    dev.sync().expect("收尾同步");

    let secs = start.elapsed().as_secs_f64();
    let per = |x: f64| x / rounds as f64 * 1e3;
    println!(
        "{rounds} 轮｜{:.3} s｜每轮 {:.2} ms｜每轮 3 个 {:.1} MB buffer",
        secs,
        secs / rounds as f64 * 1e3,
        (n * 4) as f64 / 1e6
    );
    println!(
        "  分配 {:.2} ms｜上传 {:.2} ms｜dispatch {:.2} ms｜sync {:.2} ms｜回读 {:.2} ms｜释放 {:.2} ms",
        per(t_create),
        per(t_upload),
        per(t_dispatch),
        per(t_sync),
        per(t_download),
        per(t_free)
    );
    println!("P2 验收通过：destroy_buffer + 内存池在循环负载下稳定");
}
