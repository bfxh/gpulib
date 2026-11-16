//! P2 验收：内存池 free list —— 长时间循环下块数与显存**不增长**。
//!
//! `bench_pool` 只证明「循环能跑完」；这一版直接盯显存：
//! 反复分配/释放，块数（= `vkAllocateMemory` 次数）与总显存必须恒定。
//! 没有 free list 时每轮都会新建块，块数随轮次线性增长——这正是 P2 原限制。

use gpulib_core::{upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::{PoolStats, VulkanDevice};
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

    // ---- 段 1：稳态同形状（训练循环的典型形态）----
    let n = 1 << 20; // 4 MB
    let groups = [(n as u32).div_ceil(256), 1, 1];
    let data = vec![1.0f32; n];
    let rounds = 200usize;

    let mut after_warmup: Option<PoolStats> = None;
    let start = Instant::now();
    for round in 0..rounds {
        let ba = dev.create_buffer(n * 4).expect("分配 a");
        let bb = dev.create_buffer(n * 4).expect("分配 b");
        let bo = dev.create_buffer(n * 4).expect("分配 out");
        upload_f32(&dev, ba, &data).expect("上传 a");
        upload_f32(&dev, bb, &data).expect("上传 b");
        dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
        dev.sync().expect("同步");
        dev.destroy_buffer(ba).expect("释放 a");
        dev.destroy_buffer(bb).expect("释放 b");
        dev.destroy_buffer(bo).expect("释放 out");

        if round == 9 {
            after_warmup = Some(dev.pool_stats());
        }
        if round % 50 == 49 {
            let s = dev.pool_stats();
            println!(
                "  轮 {:>3}：块 {}｜总显存 {:.1} MB｜在用 {:.1} MB｜空闲区间 {}",
                round + 1,
                s.chunks,
                s.total_bytes as f64 / 1e6,
                s.live_bytes as f64 / 1e6,
                s.free_ranges
            );
        }
    }
    let per_round = start.elapsed().as_secs_f64() / rounds as f64 * 1e3;
    let end = dev.pool_stats();
    let warm = after_warmup.expect("预热统计");
    println!(
        "段 1（稳态 {rounds} 轮，每轮 3×4 MB）：{per_round:.2} ms/轮｜预热后块 {} → 结束 {}｜总显存 {:.1} → {:.1} MB",
        warm.chunks,
        end.chunks,
        warm.total_bytes as f64 / 1e6,
        end.total_bytes as f64 / 1e6
    );
    assert_eq!(
        end.chunks, warm.chunks,
        "稳态循环下块数增长：{} → {}",
        warm.chunks, end.chunks
    );
    assert_eq!(end.total_bytes, warm.total_bytes, "稳态循环下显存增长");
    assert_eq!(end.live_buffers, 0, "有 buffer 未被释放");

    // ---- 段 2：形状抖动（首次适配能否复用不同大小的空闲区间）----
    let mut peak = 0usize;
    for round in 0..60usize {
        let mb = 1 + (round * 7 % 8); // 1..8 MB，模拟不同 batch 形状
        let len = mb * 1_000_000;
        let b = dev.create_buffer(len).expect("分配");
        peak = peak.max(dev.pool_stats().chunks);
        dev.destroy_buffer(b).expect("释放");
    }
    let jitter = dev.pool_stats();
    println!(
        "段 2（形状抖动 60 轮，1..8 MB 轮换）：峰值块 {peak}｜结束块 {}｜空闲区间 {}｜总显存 {:.1} MB",
        jitter.chunks,
        jitter.free_ranges,
        jitter.total_bytes as f64 / 1e6
    );
    // 抖动负载允许块数小幅上涨（首次适配会切碎大区间），但必须是常数级而非线性增长。
    assert!(
        jitter.chunks <= warm.chunks + 8,
        "抖动负载下块数失控：{} > {}",
        jitter.chunks,
        warm.chunks + 8
    );
    assert_eq!(jitter.live_buffers, 0, "抖动负载后有 buffer 泄漏");

    // ---- 段 3：大块分配必须能吃到回收来的空间（否则 free list 形同虚设）----
    let big = 32 * 1_000_000; // 32 MB
    let before = dev.pool_stats();
    let b1 = dev.create_buffer(big).expect("分配大块");
    dev.destroy_buffer(b1).expect("释放大块");
    let b2 = dev.create_buffer(big).expect("再次分配大块");
    let after = dev.pool_stats();
    dev.destroy_buffer(b2).expect("释放");
    println!(
        "段 3（32 MB 分配→释放→再分配）：块 {} → {}｜总显存 {:.1} → {:.1} MB",
        before.chunks,
        after.chunks,
        before.total_bytes as f64 / 1e6,
        after.total_bytes as f64 / 1e6
    );
    assert_eq!(
        after.chunks, before.chunks,
        "大块回收后没能复用，块数 {} → {}",
        before.chunks, after.chunks
    );

    println!("P2 验收通过：free list 在稳态/抖动/大块复用下都不增长");
}
