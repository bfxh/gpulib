//! 自动选优：让编译器自己挑 workgroup size。
//!
//! 这是改写管线的第一个「自动优化 pass」——不再是「你给我指令我改」，而是
//! 「遍历候选 → 实测 → 记住最优」。用到的两样东西正是前面攒下来的：
//! `spv-gen` 生成 kernel、`rewrite` 在 IR 层改 workgroup size。
//!
//! 约束：warp 协作 kernel 每 lane 处理一行，总线程数 = M，所以
//!   groups = ceil(M / W)，且 W 必须是 32 的倍数（每 warp 一行）。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_spv_gen::rewrite::{read_spirv, set_workgroup_size, write_spirv};
use gpulib_spv_gen::{build_trit_gemv_warp, GemvMode};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const M: usize = 4096;
const K: usize = 4096;
const WORDS: usize = K / 32;

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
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

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // ---- 数据 ----
    let mut seed = 0x0A17_53C9_2E4B_6D8Fu64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut wpos = vec![0u32; M * WORDS];
    let mut wneg = vec![0u32; M * WORDS];
    for i in 0..M * K {
        let bit = 1u32 << (i % 32);
        match next() % 3 {
            1 => wpos[i / 32] |= bit,
            2 => wneg[i / 32] |= bit,
            _ => {}
        }
    }
    let mut xpos = vec![0u32; WORDS];
    let mut xneg = vec![0u32; WORDS];
    for i in 0..K {
        let bit = 1u32 << (i % 32);
        match next() % 3 {
            1 => xpos[i / 32] |= bit,
            2 => xneg[i / 32] |= bit,
            _ => {}
        }
    }

    let mk = |data: &[u32]| -> Buffer {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &to_bytes(data)).expect("上传");
        b
    };
    let b_wpos = mk(&wpos);
    let b_wneg = mk(&wneg);
    let b_xpos = mk(&xpos);
    let b_xneg = mk(&xneg);
    let b_y = dev.create_buffer(M * 4).expect("y");
    let bufs = [b_wpos, b_wneg, b_xpos, b_xneg, b_y];

    let bindings = || {
        vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
        ]
    };

    // ---- 基准 SPIR-V（workgroup 256）----
    let base_spv = build_trit_gemv_warp(M, K, GemvMode::Full);
    let base_bytes = to_bytes(&base_spv);

    // ---- 候选 workgroup size ----
    let candidates = [32u32, 64, 128, 256, 512, 1024];
    let n = 32usize; // 批处理深度，摊掉提交开销

    println!("\nM={M} K={K}｜批处理 N={n}｜候选 workgroup size: {candidates:?}");
    println!("\n  W     groups |    µs/次 | 相对最优");
    println!("  ------ ------ | -------- | --------");

    let mut results: Vec<(u32, u32, f64)> = Vec::new();
    let mut reference: Option<Vec<i32>> = None;

    for &w in &candidates {
        // 用改写管线改 workgroup size
        let mut module = read_spirv(&base_bytes);
        set_workgroup_size(&mut module, [w, 1, 1]);
        let spv = write_spirv(&module);

        let pipe = match dev.compile(&Kernel {
            source: KernelSource::SpirV(spv),
            entry: "main".to_string(),
            workgroup: [w, 1, 1],
            bindings: bindings(),
        }) {
            Ok(p) => p,
            Err(e) => {
                println!("  {w:>5} {:>6} | 编译失败：{e}", "-");
                continue;
            }
        };

        // 每行需要 32 个 lane 协作，所以总线程数 = M * 32
        let groups = [((M as u32) * 32).div_ceil(w), 1, 1];

        // 跑一次，校验结果（所有 W 必须一致）
        dev.dispatch(pipe, &bufs, groups).expect("派发");
        dev.sync().expect("同步");
        let y: Vec<i32> = dev
            .download(b_y)
            .expect("回读")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        match &reference {
            None => reference = Some(y),
            Some(r) => {
                let bad = r.iter().zip(&y).filter(|(a, b)| a != b).count();
                assert_eq!(bad, 0, "W={w} 的结果与基准不一致（{bad} 行）");
            }
        }

        let t = bench(12, || {
            for _ in 0..n {
                dev.dispatch(pipe, &bufs, groups).expect("派发");
            }
            dev.sync().expect("同步");
        }) * 1e6
            / n as f64;

        results.push((w, groups[0], t));
    }

    let best = results
        .iter()
        .fold(f64::INFINITY, |acc, (_, _, t)| acc.min(*t));
    for &(w, g, t) in &results {
        println!(
            "  {w:>5} {g:>6} | {t:>8.2} | {:>7.2}×{}",
            t / best,
            if (t - best).abs() < 1e-9 { "  ← 最优" } else { "" }
        );
    }

    let (bw, bg, bt) = results
        .iter()
        .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
        .copied()
        .expect("至少一个候选");
    let (_, _, t256) = results
        .iter()
        .find(|(w, _, _)| *w == 256)
        .copied()
        .unwrap_or((256, 0, bt));
    println!(
        "\n  自动选优：W={bw}（groups={bg}），{bt:.2} µs/次"
    );
    println!(
        "  相对默认 W=256：{t256:.2} µs → {bt:.2} µs（{:.2}×）",
        t256 / bt
    );
}
