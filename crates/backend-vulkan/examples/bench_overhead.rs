//! 提交路径的固定开销分解。
//!
//! 背景：GEMV（M=K=4096，权重 4.2 MB）理论约 23 µs，实测约 97 µs。差的七十多
//! 微秒既不是带宽也不是 ALU，怀疑是「dispatch + sync」的固定开销。
//!
//! 用最小工作负载（1 个 workgroup、1 个 word）把计算量压到接近 0，剩下的就是
//! 提交路径本身：
//!   A. 单次 dispatch + sync      → 完整固定开销
//!   B. 16 次 dispatch + 1 次 sync → 摊薄后可见「每次录制的边际成本」
//! 两者相减即可把 submit/wait 与 command buffer 录制分开。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SUM_I8_SPV: &[u8] = include_bytes!("../../../kernels/sum_i8.spv");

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
    let buf = dev.create_buffer(16).expect("params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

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

    // 最小负载：1 个 word，1 个 workgroup
    let b_w = dev.create_buffer(4).expect("w");
    dev.upload(b_w, &1u32.to_le_bytes()).expect("上传 w");
    let b_out = dev.create_buffer(4).expect("out");
    let b_p = params_buf(&dev, 1);

    let pipe = dev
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

    let one = || {
        dev.dispatch(pipe, &[b_w, b_out, b_p], [1, 1, 1])
            .expect("派发");
        dev.sync().expect("同步");
    };

    // A：单次 dispatch + sync
    let t1 = bench(300, one);

    // B：N 次 dispatch 后一次 sync（命令累积在同一个 command buffer）
    let mut results = Vec::new();
    for &n in &[4usize, 16, 64] {
        let t = bench(200, || {
            for _ in 0..n {
                dev.dispatch(pipe, &[b_w, b_out, b_p], [1, 1, 1])
                    .expect("派发");
            }
            dev.sync().expect("同步");
        });
        results.push((n, t));
    }

    println!("\n最小负载（1 workgroup、1 word，GPU 执行约 1 µs）");
    println!("  单次 dispatch + sync      ：{:>10.2} µs", t1 * 1e6);
    for &(n, t) in &results {
        println!(
            "  {:>2} 次 dispatch + 1 次 sync：{:>10.2} µs｜每次摊薄 {:>6.2} µs",
            n,
            t * 1e6,
            t * 1e6 / n as f64
        );
    }

    // 边际成本：多录制一次 dispatch 的开销（去掉固定的 submit/wait）
    let (n_max, t_max) = *results.last().expect("至少一组");
    let marginal = (t_max - t1) / (n_max - 1) as f64;
    println!("\n分解：");
    println!("  固定开销（submit + fence 等待）：约 {:>8.2} µs", t1 * 1e6);
    println!("  每次录制的边际成本          ：约 {:>8.2} µs", marginal * 1e6);
    println!(
        "  固定开销占比                ：约 {:>8.1} %",
        t1 / (t1 + marginal * n_max as f64) * 100.0
    );
}
