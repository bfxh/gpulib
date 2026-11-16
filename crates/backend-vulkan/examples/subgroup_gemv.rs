//! warp 协作三值 GEMV：正确性校验 + 批处理口径基准。
//!
//! kernel 由 `gpulib-spv-gen` 生成——那里用 naga IR 直接构造 SPIR-V，绕过
//! WGSL 前端对 `enable subgroups` 的限制（`subgroupAdd` 需要它）。
//!
//! 本文件只负责：造数据、跑、校验、计时。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_spv_gen::{build_trit_gemv_warp, dispatch_groups, GemvMode};
use gpulib_vulkan::VulkanDevice;

const M: usize = 4096;
const K: usize = 4096;
const WORDS: usize = K / 32;

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let words = build_trit_gemv_warp(M, K, GemvMode::Full);
    println!("✓ 生成 warp 协作 GEMV 的 SPIR-V：{} 字", words.len());

    // ---- 随机三值数据 ----
    let mut seed = 0xDEAD_BEEF_CAFE_1234u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let w: Vec<i8> = (0..M * K)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let x: Vec<i8> = (0..K)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();

    let mut wpos = vec![0u32; M * WORDS];
    let mut wneg = vec![0u32; M * WORDS];
    for i in 0..M * K {
        let bit = 1u32 << (i % 32);
        match w[i] {
            1 => wpos[i / 32] |= bit,
            -1 => wneg[i / 32] |= bit,
            _ => {}
        }
    }
    let mut xpos = vec![0u32; WORDS];
    let mut xneg = vec![0u32; WORDS];
    for i in 0..K {
        let bit = 1u32 << (i % 32);
        match x[i] {
            1 => xpos[i / 32] |= bit,
            -1 => xneg[i / 32] |= bit,
            _ => {}
        }
    }

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(b, &raw).expect("上传");
        b
    };
    let b_wpos = mk(&wpos);
    let b_wneg = mk(&wneg);
    let b_xpos = mk(&xpos);
    let b_xneg = mk(&xneg);
    let b_y = dev.create_buffer(M * 4).expect("y");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(words),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
            ],
        })
        .expect("编译 warp 协作 kernel");

    let groups = [dispatch_groups(M), 1, 1];
    dev.dispatch(pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
        .expect("派发");
    dev.sync().expect("同步");

    // ---- 校验 ----
    let raw = dev.download(b_y).expect("回读");
    let got: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut bad = 0usize;
    for r in 0..M {
        let mut s = 0i32;
        for c in 0..K {
            s += (w[r * K + c] as i32) * (x[c] as i32);
        }
        if got[r] != s {
            bad += 1;
        }
    }
    println!(
        "正确性：{M} 行，{bad} 行不匹配（{}）",
        if bad == 0 { "OK" } else { "FAIL" }
    );
    assert_eq!(bad, 0, "warp 协作 GEMV 结果与标量参考不一致");

    // ---- 基准 ----
    let n = 32usize;
    let bench = |iters: usize, f: &dyn Fn()| -> f64 {
        f();
        let mut best = f64::INFINITY;
        for _ in 0..iters {
            let t = std::time::Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64());
        }
        best
    };
    let t = bench(15, &|| {
        for _ in 0..n {
            dev.dispatch(pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) * 1e6
        / n as f64;

    let weight_mb = (M * WORDS * 4 * 2) as f64 / 1e6;
    println!(
        "\n批处理 N={n}：{:.2} µs/次｜有效带宽 {:.1} GB/s（权重 {:.1} MB）",
        t,
        weight_mb / (t / 1e6) / 1e3,
        weight_mb
    );
    println!("  对比：现有双数组 33.67 µs / 124.6 GB/s｜真实纯读上界 902.2 GB/s");
    println!("  理论（按 902.2 GB/s）：{:.1} µs", weight_mb / 902.2 * 1e3);

    // ---- 诊断：只读不乘（2 popc/word），分辨访存与 ALU ----
    let ro_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(build_trit_gemv_warp(M, K, GemvMode::ReadOnly)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
            ],
        })
        .expect("编译 readonly kernel");
    let t_ro = bench(15, &|| {
        for _ in 0..n {
            dev.dispatch(ro_pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) * 1e6
        / n as f64;

    println!(
        "\n  只读不乘（2 popc/word）：{:.2} µs/次｜{:.1} GB/s",
        t_ro,
        weight_mb / (t_ro / 1e6) / 1e3
    );
    println!(
        "  => 4-popc 的 ALU 成本：{:.2} µs（占 {:.1}%）",
        t - t_ro,
        (t - t_ro) / t * 100.0
    );
}
