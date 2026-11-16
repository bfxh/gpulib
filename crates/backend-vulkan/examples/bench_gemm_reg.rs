//! GEMM：单行版 vs 寄存器级阻塞版（R=4 行 × B=4 batch，16 个标量累加器）。
//!
//! 关键假设：`acc[r*B+b]` 这种动态索引会降级到 local memory（gemm_trit_tiled
//! 实测慢 4 倍）。改用 16 个独立标量后，下标全为编译期常量，应能驻留寄存器。
//!
//! 约束：M 与 batch 都必须是 4 的倍数（kernel 内已断言）。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_FULL_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const GEMM_REG_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_reg.spv");

const ROWS_PER_THREAD: usize = 4; // 必须与 kernel 里的 m0 = gid.x * 4 一致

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

    let mut seed = 0x5EED_0BAD_F00D_1234u64;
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

    let pipe_reg = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_REG_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译寄存器版");

    let g_full = [(m as u32).div_ceil(256), 1, 1];
    let g_reg = [(m as u32).div_ceil(256 * ROWS_PER_THREAD as u32), 1, 1];

    // ---- 正确性：随机数据，两版结果必须一致 ----
    {
        let batch = 16usize;
        let x: Vec<u32> = (0..batch * words).map(|_| next()).collect();
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y1 = dev.create_buffer(m * batch * 4).expect("y1");
        let b_y2 = dev.create_buffer(m * batch * 4).expect("y2");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);

        dev.dispatch(pipe_full, &[b_w, b_x, b_y1, b_p], g_full)
            .expect("派发单行");
        dev.dispatch(pipe_reg, &[b_w, b_x, b_y2, b_p], g_reg)
            .expect("派发寄存器版");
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
        assert_eq!(bad, 0, "寄存器版结果与单行版不一致");
    }

    // ---- 性能 ----
    println!(
        "\nGEMM M={m} K={k}｜权重 {:.1} MB｜R={ROWS_PER_THREAD} 行/线程",
        trit_words as f64 * 4.0 / 1e6
    );
    println!("\n  batch | 单行版    | 寄存器版  | 提升   | 单行 GMAC/s | 寄存器 GMAC/s");
    println!("  ------|-----------|-----------|--------|-------------|--------------");

    for &batch in &[16usize, 32, 64] {
        let x = vec![0xAAAA_AAAAu32; batch * words];
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y = dev.create_buffer(m * batch * 4).expect("y");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);

        let t_full = bench(10, || {
            dev.dispatch(pipe_full, &[b_w, b_x, b_y, b_p], g_full)
                .expect("派发");
            dev.sync().expect("同步");
        });
        let t_reg = bench(10, || {
            dev.dispatch(pipe_reg, &[b_w, b_x, b_y, b_p], g_reg)
                .expect("派发");
            dev.sync().expect("同步");
        });

        let macs = (m * k * batch) as f64;
        println!(
            "  {:>5} | {:>6.3} ms | {:>6.3} ms | {:>5.2}× | {:>11.0} | {:>13.0}",
            batch,
            t_full * 1e3,
            t_reg * 1e3,
            t_full / t_reg,
            macs / t_full / 1e9,
            macs / t_reg / 1e9
        );
    }

    println!("\n  参照：不读激活的上限约 1658 GMAC/s");
}
