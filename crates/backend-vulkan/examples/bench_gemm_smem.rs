//! GEMM：完整版 vs 激活走 shared memory 版。
//!
//! 诊断（bench_gemm_diag）显示 43~52% 的时间花在读激活上，而 x 对整个
//! workgroup 是同一份数据。本 bench 验证「协作搬一次、之后读 shared」能拿回多少。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_FULL_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const GEMM_SMEM_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_smem.spv");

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

    let w = vec![0xAAAA_AAAAu32; trit_words];
    let b_w = dev.create_buffer(trit_words * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&w)).expect("上传 w");

    let bindings = || vec![BindingKind::Storage; 3].into_iter().chain([BindingKind::Uniform]).collect::<Vec<_>>();

    let pipe_full = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_FULL_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译完整版");

    let pipe_smem = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_SMEM_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译 smem 版");

    let groups = [(m as u32).div_ceil(256), 1, 1];

    println!("\nGEMM M={m} K={k}｜权重 {:.1} MB", trit_words as f64 * 4.0 / 1e6);
    println!("\n  batch | 完整      | shared  | 提升   | 完整 GMAC/s | shared GMAC/s");
    println!("  ------|-----------|---------|--------|-------------|--------------");

    for &batch in &[16usize, 32, 64] {
        let x = vec![0xAAAA_AAAAu32; batch * words];
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y = dev.create_buffer(m * batch * 4).expect("y");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);

        let t_full = bench(10, || {
            dev.dispatch(pipe_full, &[b_w, b_x, b_y, b_p], groups)
                .expect("派发");
            dev.sync().expect("同步");
        });
        let t_smem = bench(10, || {
            dev.dispatch(pipe_smem, &[b_w, b_x, b_y, b_p], groups)
                .expect("派发");
            dev.sync().expect("同步");
        });

        let macs = (m * k * batch) as f64;
        println!(
            "  {:>5} | {:>6.3} ms | {:>5.3} ms | {:>5.2}× | {:>11.0} | {:>12.0}",
            batch,
            t_full * 1e3,
            t_smem * 1e3,
            t_full / t_smem,
            macs / t_full / 1e9,
            macs / t_smem / 1e9
        );
    }

    println!("\n  参照：不读激活的上限约 1658 GMAC/s（bench_gemm_diag）");
}
