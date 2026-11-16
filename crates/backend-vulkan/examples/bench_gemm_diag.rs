//! GEMM 瓶颈定位：完整版 vs「不读激活」版。
//!
//! 两个 kernel 的指令流几乎相同（同样 4 次 popc、同样 batch 循环），唯一差别
//! 是 `xp` 来自内存还是常量。
//!
//!   - 若 nox 明显更快 → 瓶颈在访存/延迟
//!   - 若几乎一样快   → 瓶颈在 ALU，且已经到顶，那「2× 空间」就不存在

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const GEMM_NOX_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_nox.spv");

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
    let trit_words = m * k / 16;
    let trit_bytes = trit_words * 4;

    // 权重：全 +1（与 bench_gemm_batch 一致）
    let w = vec![0xAAAA_AAAAu32; trit_words];
    let b_w = dev.create_buffer(trit_bytes).expect("w");
    dev.upload(b_w, &u32s_bytes(&w)).expect("上传 w");

    let bindings = || {
        vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ]
    };

    let pipe_full = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_TRIT_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译完整版");

    let pipe_nox = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_NOX_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译 nox 版");

    let groups = [(m as u32).div_ceil(256), 1, 1];

    println!("\nGEMM M={m} K={k}｜权重 {:.1} MB", trit_bytes as f64 / 1e6);
    println!("\n  batch | 完整(读激活) | 不读激活 | 差值");
    println!("  ------|--------------|----------|------");

    for &batch in &[16usize, 32, 64] {
        let x = vec![0xAAAA_AAAAu32; batch * k / 16];
        let b_x = dev.create_buffer(batch * k / 16 * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y = dev.create_buffer(m * batch * 4).expect("y");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);

        let t_full = bench(10, || {
            dev.dispatch(pipe_full, &[b_w, b_x, b_y, b_p], groups)
                .expect("派发");
            dev.sync().expect("同步");
        });
        let t_nox = bench(10, || {
            dev.dispatch(pipe_nox, &[b_w, b_x, b_y, b_p], groups)
                .expect("派发");
            dev.sync().expect("同步");
        });

        let macs = (m * k * batch) as f64;
        println!(
            "  {:>5} | {:>9.3} ms | {:>6.3} ms | {:>5.1}%   ({:.0} vs {:.0} GMAC/s)",
            batch,
            t_full * 1e3,
            t_nox * 1e3,
            (t_full - t_nox) / t_full * 100.0,
            macs / t_full / 1e9,
            macs / t_nox / 1e9
        );
    }

    println!("\n  解读：差值大 → 访存受限；差值小 → ALU 受限（已到顶）");
}
