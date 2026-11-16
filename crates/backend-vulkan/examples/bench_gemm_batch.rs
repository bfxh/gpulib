//! prefill 场景对比：GEMM 在 batch=1/2/4/8 下，trit vs int8。
//!
//! 与 GEMV 的区别：**权重被 batch 个激活复用**。这是 tiling 才有意义的前提，
//! 也是 LLM prefill（算力密集）与 decode（带宽密集）的分界。
//!
//! 指标用「每 batch 元素的时间」——batch 增大时总时间会涨，但摊到每个输出上的
//! 成本应该下降。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_I8_SPV: &[u8] = include_bytes!("../../../kernels/gemm_i8_batch.spv");
const GEMM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, m: u32, k: u32, batch: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&m.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&batch.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    let buf = dev.create_buffer(16).expect("分配 params");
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

    let (m, k) = (4096usize, 4096usize);
    let i8_words = m * k / 4;
    let i8_bytes = i8_words * 4;
    let trit_words = m * k / 16;
    let trit_bytes = trit_words * 4;

    // ---------- 权重（batch 无关，只建一次）----------
    let i8_w = vec![0x0101_0101u32; i8_words];
    let raw_i8: Vec<u8> = i8_w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_w_i8 = dev.create_buffer(i8_bytes).expect("分配 int8 权重");
    dev.upload(b_w_i8, &raw_i8).expect("上传 int8 权重");

    let trit_w = vec![0xAAAA_AAAAu32; trit_words];
    let raw_trit: Vec<u8> = trit_w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_w_trit = dev.create_buffer(trit_bytes).expect("分配 trit 权重");
    dev.upload(b_w_trit, &raw_trit).expect("上传 trit 权重");

    let i8_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemm_i8_batch");
    let trit_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_TRIT_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemm_trit_batch");

    let groups = [(m as u32).div_ceil(256), 1, 1];

    println!("\nGEMM M={m} K={k}（权重 {} MB / {} MB）", i8_bytes / 1_000_000, trit_bytes / 1_000_000);
    println!("  batch | int8 时间 | trit 时间 | 时间比 | int8 每输出 | trit 每输出");

    for &batch in &[1usize, 8, 16, 32, 64] {
        // ---------- int8 ----------
        let x_i8 = vec![1.0f32; batch * k];
        let raw_xi: Vec<u8> = x_i8.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_x_i8 = dev.create_buffer(batch * k * 4).expect("分配 x");
        dev.upload(b_x_i8, &raw_xi).expect("上传 x");
        let b_y_i8 = dev.create_buffer(m * batch * 4).expect("分配 y");
        let b_p_i8 = params_buf(&dev, m as u32, k as u32, batch as u32);
        let t_i8 = bench(5, || {
            dev.dispatch(i8_pipe, &[b_w_i8, b_x_i8, b_y_i8, b_p_i8], groups)
                .expect("派发 int8");
            dev.sync().expect("同步");
        });

        // ---------- trit ----------
        let x_trit = vec![0xAAAA_AAAAu32; batch * k / 16];
        let raw_xt: Vec<u8> = x_trit.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b_x_trit = dev.create_buffer(batch * k / 16 * 4).expect("分配 x");
        dev.upload(b_x_trit, &raw_xt).expect("上传 x");
        let b_y_trit = dev.create_buffer(m * batch * 4).expect("分配 y");
        let b_p_trit = params_buf(&dev, m as u32, k as u32, batch as u32);
        let t_trit = bench(5, || {
            dev.dispatch(trit_pipe, &[b_w_trit, b_x_trit, b_y_trit, b_p_trit], groups)
                .expect("派发 trit");
            dev.sync().expect("同步");
        });

        // 每输出（M*batch 个元素）分摊的时间
        let outs = (m * batch) as f64;
        println!(
            "  {:>5} | {:>7.3} ms | {:>7.3} ms | {:>5.2}× | {:>8.1} ns | {:>8.1} ns",
            batch,
            t_i8 * 1e3,
            t_trit * 1e3,
            t_i8 / t_trit,
            t_i8 / outs * 1e9,
            t_trit / outs * 1e9
        );
    }

    println!("\n  权重数据量比 4.00×；时间比 > 4 说明 trit 在 ALU 上也有优势。");
}
