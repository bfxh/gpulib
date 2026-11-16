//! GEMM：单行版 vs 线程粗化版（R=4 行/线程，batch 分块 B=16）。
//!
//! 单行版每线程要发 128×(1+64)=8320 条 OpLoad（1.02 load/MAC）；
//! 粗化版把 x 的读取摊到 4 行上，降到约 0.31 load/MAC。
//!
//! 注意 dispatch 组数不同：粗化版每线程算 R 行，组数要除以 256×R。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_FULL_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const GEMM_TILED_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_tiled.spv");

const R: usize = 4; // 必须与 kernel 里的 R 一致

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
    let buf = dev.create_buffer(16).expect("params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

fn bench<F: Fn()>(iters: usize, f: F) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let (m, k) = (4096usize, 4096usize);
    let words = k / 16;
    let trit_words = m * words;

    // 先做一次正确性校验：同一份随机数据，两个 kernel 结果必须一致
    let mut seed = 0xC0DE_1234_5678_9ABCu64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let w: Vec<u32> = (0..trit_words).map(|_| next()).collect();
    let b_w = dev.create_buffer(trit_words * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&w)).expect("上传 w");

    let bindings = || {
        let mut b = vec![BindingKind::Storage; 3];
        b.push(BindingKind::Uniform);
        b
    };

    let pipe_full = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_FULL_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译单行版");

    let pipe_tiled = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_TILED_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译粗化版");

    // ---- 正确性 ----
    {
        let batch = 64usize;
        let x: Vec<u32> = (0..batch * words).map(|_| next()).collect();
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y1 = dev.create_buffer(m * batch * 4).expect("y1");
        let b_y2 = dev.create_buffer(m * batch * 4).expect("y2");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);

        let g_full = [(m as u32).div_ceil(256), 1, 1];
        let g_tiled = [(m as u32).div_ceil(256 * R as u32), 1, 1];

        dev.dispatch(pipe_full, &[b_w, b_x, b_y1, b_p], g_full)
            .expect("派发单行");
        dev.dispatch(pipe_tiled, &[b_w, b_x, b_y2, b_p], g_tiled)
            .expect("派发粗化");
        dev.sync().expect("同步");

        let y1: Vec<i32> = dev
            .download(b_y1)
            .expect("回读1")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let y2: Vec<i32> = dev
            .download(b_y2)
            .expect("回读2")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let bad = y1.iter().zip(&y2).filter(|(a, b)| a != b).count();
        println!("\n正确性：{} 个输出，不一致 {bad} 个", y1.len());
        assert_eq!(bad, 0, "粗化版结果与单行版不一致");
    }

    // ---- 性能 ----
    println!("\nGEMM M={m} K={k}｜权重 {:.1} MB｜R={R}", trit_words as f64 * 4.0 / 1e6);
    println!("\n  batch | 单行版    | 粗化版    | 提升   | 单行 GMAC/s | 粗化 GMAC/s");
    println!("  ------|-----------|-----------|--------|-------------|------------");

    for &batch in &[16usize, 32, 64] {
        let x = vec![0xAAAA_AAAAu32; batch * words];
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y = dev.create_buffer(m * batch * 4).expect("y");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);

        let g_full = [(m as u32).div_ceil(256), 1, 1];
        let g_tiled = [(m as u32).div_ceil(256 * R as u32), 1, 1];

        let t_full = bench(10, || {
            dev.dispatch(pipe_full, &[b_w, b_x, b_y, b_p], g_full)
                .expect("派发");
            dev.sync().expect("同步");
        });
        let t_tiled = bench(10, || {
            dev.dispatch(pipe_tiled, &[b_w, b_x, b_y, b_p], g_tiled)
                .expect("派发");
            dev.sync().expect("同步");
        });

        let macs = (m * k * batch) as f64;
        println!(
            "  {:>5} | {:>6.3} ms | {:>6.3} ms | {:>5.2}× | {:>11.0} | {:>12.0}",
            batch,
            t_full * 1e3,
            t_tiled * 1e3,
            t_full / t_tiled,
            macs / t_full / 1e9,
            macs / t_tiled / 1e9
        );
    }

    println!("\n  参照：不读激活的上限约 1658 GMAC/s（bench_gemm_diag）");
}
