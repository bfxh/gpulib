//! 批处理口径下对比四种权重布局的有效带宽。
//!
//! 背景：摊掉提交开销后，三值 GEMV（M=K=4096，权重 4.2 MB）仍需约 32 µs，
//! 有效带宽 4.2 MB / 32 µs ≈ 131 GB/s。而 `sum_trit` 的纯顺序读上界是
//! 192.6 GB/s——只用到 68%。差距来自访存模式：GEMV 每线程读一整行（1 KB），
//! 相邻线程地址跨 1 KB。
//!
//! 之前 swizzle / tiling 两个「负结果」是在单次同步口径下测的，那个口径里
//! 约 60 µs 的固定开销占了大头，可能把布局差异淹没了。这里统一用批处理口径
//! （N 次累积、一次提交）重测。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_TRIT_IW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_iw.spv");
const GEMV_TRIT_SW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_sw.spv");
const GEMV_TRIT_TILE_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_tile.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, m: u32, k: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&m.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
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

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let (m, k) = (4096usize, 4096usize);
    let words_32 = m * k / 32; // 双数组：每 word 32 trit
    let words_16 = m * k / 16; // 交错：每 word 16 trit
    let words_k = k / 16;

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &u32s_bytes(data)).expect("上传");
        b
    };

    // 双数组：pos 满、neg 空（等价全 +1）
    let b_wpos = mk(&vec![0x5555_5555u32; words_32]);
    let b_wneg = mk(&vec![0u32; words_32]);
    let b_xpos = mk(&vec![0x5555_5555u32; k / 32]);
    let b_xneg = mk(&vec![0u32; k / 32]);

    // 交错：偶数位 pos（0xAAAA_AAAA 的置位位置以 kernel 的掩码为准）
    let b_wiw = mk(&vec![0xAAAA_AAAAu32; words_16]);
    let b_xiw = mk(&vec![0xAAAA_AAAAu32; k / 16]);

    // swizzle：32 行一组转置
    let mut wsw = vec![0u32; words_16];
    for mm in 0..m {
        let mg = mm / 32;
        let ml = mm % 32;
        for wi in 0..words_k {
            wsw[(mg * words_k + wi) * 32 + ml] = 0xAAAA_AAAAu32;
        }
    }
    let b_wsw = mk(&wsw);

    let groups = [(m as u32).div_ceil(256), 1, 1];

    let mk_pipe = |spv: &[u8], n_storage: usize| {
        let mut bindings = vec![BindingKind::Storage; n_storage];
        bindings.push(BindingKind::Uniform);
        dev.compile(&Kernel {
            source: KernelSource::SpirV(spv_words(spv)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings,
        })
        .expect("编译")
    };

    let p_dual = mk_pipe(GEMV_TRIT_SPV, 5);
    let p_iw = mk_pipe(GEMV_TRIT_IW_SPV, 3);
    let p_sw = mk_pipe(GEMV_TRIT_SW_SPV, 3);
    let p_tile = mk_pipe(GEMV_TRIT_TILE_SPV, 3);

    let b_y1 = dev.create_buffer(m * 4).expect("y");
    let b_y2 = dev.create_buffer(m * 4).expect("y");
    let b_y3 = dev.create_buffer(m * 4).expect("y");
    let b_y4 = dev.create_buffer(m * 4).expect("y");
    let b_p1 = params_buf(&dev, m as u32, k as u32);
    let b_p2 = params_buf(&dev, m as u32, k as u32);
    let b_p3 = params_buf(&dev, m as u32, k as u32);
    let b_p4 = params_buf(&dev, m as u32, k as u32);

    let n = 32usize; // 批处理深度
    let weight_mb = (words_16 * 4) as f64 / 1e6;

    let run = |pipe, bufs: &[Buffer]| {
        bench(12, || {
            for _ in 0..n {
                dev.dispatch(pipe, bufs, groups).expect("派发");
            }
            dev.sync().expect("同步");
        }) * 1e6
            / n as f64
    };

    let t_dual = run(p_dual, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y1, b_p1]);
    let t_iw = run(p_iw, &[b_wiw, b_xiw, b_y2, b_p2]);
    let t_sw = run(p_sw, &[b_wsw, b_xiw, b_y3, b_p3]);
    let t_tile = run(p_tile, &[b_wiw, b_xiw, b_y4, b_p4]);

    let bw = |t: f64| weight_mb / (t / 1e6) / 1e3; // GB/s

    println!(
        "\n批处理 N={n}｜M={m} K={k}｜权重 {weight_mb:.1} MB（2 bit/参数）"
    );
    println!("\n  布局          µs/次    有效带宽    相对双数组   相对上界(192.6)");
    println!("  ------------- -------- ---------- ------------ ----------------");
    for (name, t) in [
        ("双数组", t_dual),
        ("交错", t_iw),
        ("swizzle", t_sw),
        ("tiling", t_tile),
    ] {
        println!(
            "  {:<13} {:>8.2} {:>8.1} GB/s {:>10.2}× {:>14.1}%",
            name,
            t,
            bw(t),
            t_dual / t,
            bw(t) / 192.6 * 100.0
        );
    }
    println!(
        "\n  理论上界：4.2 MB / 192.6 GB/s = {:.1} µs",
        weight_mb / 192.6 * 1e3
    );
}
