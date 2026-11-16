//! 三值 GEMV：通用位串行（4 popc/word）vs ternary 专用（2 popc/word）。
//!
//! 专用路径的前提是「激活二值」（x ∈ {-1,+1}，xn = ~xp），代入后消项：
//!   Σ = 2*(popc(wp&xp) - popc(wn&xp)) + |wn| - |wp|
//!
//! 本 bench 用同一组随机三值权重 + 二值激活，同时跑两个 kernel，
//! 先校验输出与 CPU 参考一致，再比时间。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_TRIT_BIN_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_bin.spv");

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

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // 固定种子 LCG，保证可复现
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };

    for (m, k) in [(4096usize, 4096usize), (256usize, 4096usize)] {
        let params = m * k;

        // 随机三值权重（-1/0/+1 各 1/3）与二值激活（±1）
        let w: Vec<i8> = (0..params)
            .map(|_| match next() % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let x: Vec<i8> = (0..k)
            .map(|_| if next() & 1 == 0 { -1 } else { 1 })
            .collect();

        // 打包：wpos/wneg 双平面，xbin 单平面
        let words = params / 32;
        let mut wpos = vec![0u32; words];
        let mut wneg = vec![0u32; words];
        for i in 0..params {
            match w[i] {
                1 => wpos[i / 32] |= 1u32 << (i % 32),
                -1 => wneg[i / 32] |= 1u32 << (i % 32),
                _ => {}
            }
        }
        let xwords = k / 32;
        let mut xbin = vec![0u32; xwords];
        for i in 0..k {
            if x[i] == 1 {
                xbin[i / 32] |= 1u32 << (i % 32);
            }
        }
        let xneg: Vec<u32> = xbin.iter().map(|v| !v).collect();

        // 每行的 |wp| / |wn|（专用路径的常量项）
        let mut wposcnt = vec![0u32; m];
        let mut wnegcnt = vec![0u32; m];
        for r in 0..m {
            let (mut a, mut b) = (0u32, 0u32);
            for c in 0..k {
                match w[r * k + c] {
                    1 => a += 1,
                    -1 => b += 1,
                    _ => {}
                }
            }
            wposcnt[r] = a;
            wnegcnt[r] = b;
        }

        // CPU 参考
        let mut refy = vec![0i32; m];
        for r in 0..m {
            let mut s = 0i32;
            for c in 0..k {
                s += (w[r * k + c] as i32) * (x[c] as i32);
            }
            refy[r] = s;
        }

        // ---- 通用位串行（4 popc）----
        let b_wpos = dev.create_buffer(words * 4).expect("wpos");
        let b_wneg = dev.create_buffer(words * 4).expect("wneg");
        dev.upload(b_wpos, &u32s_bytes(&wpos)).expect("上传 wpos");
        dev.upload(b_wneg, &u32s_bytes(&wneg)).expect("上传 wneg");
        let b_xpos = dev.create_buffer(xwords * 4).expect("xpos");
        let b_xneg = dev.create_buffer(xwords * 4).expect("xneg");
        dev.upload(b_xpos, &u32s_bytes(&xbin)).expect("上传 xpos");
        dev.upload(b_xneg, &u32s_bytes(&xneg)).expect("上传 xneg");
        let b_y_gen = dev.create_buffer(m * 4).expect("y");
        let b_p_gen = params_buf(&dev, m as u32, k as u32);

        let gen_pipe = dev
            .compile(&Kernel {
                source: KernelSource::SpirV(spv_words(GEMV_TRIT_SPV)),
                entry: "main".to_string(),
                workgroup: [256, 1, 1],
                bindings: vec![
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Uniform,
                ],
            })
            .expect("编译 gemv_trit");
        let groups = [(m as u32).div_ceil(256), 1, 1];
        let t_gen = bench(20, || {
            dev.dispatch(
                gen_pipe,
                &[b_wpos, b_wneg, b_xpos, b_xneg, b_y_gen, b_p_gen],
                groups,
            )
            .expect("派发通用版");
            dev.sync().expect("同步");
        });

        // ---- ternary 专用（2 popc）----
        let b_xbin = dev.create_buffer(xwords * 4).expect("xbin");
        dev.upload(b_xbin, &u32s_bytes(&xbin)).expect("上传 xbin");
        let b_wpc = dev.create_buffer(m * 4).expect("wposcnt");
        let b_wnc = dev.create_buffer(m * 4).expect("wnegcnt");
        dev.upload(b_wpc, &u32s_bytes(&wposcnt)).expect("上传 wposcnt");
        dev.upload(b_wnc, &u32s_bytes(&wnegcnt)).expect("上传 wnegcnt");
        let b_y_bin = dev.create_buffer(m * 4).expect("y");
        let b_p_bin = params_buf(&dev, m as u32, k as u32);

        let bin_pipe = dev
            .compile(&Kernel {
                source: KernelSource::SpirV(spv_words(GEMV_TRIT_BIN_SPV)),
                entry: "main".to_string(),
                workgroup: [256, 1, 1],
                bindings: vec![
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Storage,
                    BindingKind::Uniform,
                ],
            })
            .expect("编译 gemv_trit_bin");
        let t_bin = bench(20, || {
            dev.dispatch(
                bin_pipe,
                &[b_wpos, b_wneg, b_xbin, b_wpc, b_wnc, b_y_bin, b_p_bin],
                groups,
            )
            .expect("派发专用版");
            dev.sync().expect("同步");
        });

        // ---- 校验 ----
        let get_y = |buf: Buffer| -> Vec<i32> {
            let raw = dev.download(buf).expect("下载 y");
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let y_gen = get_y(b_y_gen);
        let y_bin = get_y(b_y_bin);
        let ok_gen = y_gen == refy;
        let ok_bin = y_bin == refy;
        let mism = refy
            .iter()
            .zip(&y_bin)
            .filter(|(a, b)| a != b)
            .count();

        let wm = words * 4 * 2;
        println!("\nGEMV M={m} K={k}");
        println!(
            "  通用位串行（4 popc，权重 {:.1} MB）：{:>7.3} ms",
            wm as f64 / 1e6,
            t_gen * 1e3
        );
        println!(
            "  ternary 专用（2 popc，权重 {:.1} MB）：{:>7.3} ms",
            wm as f64 / 1e6,
            t_bin * 1e3
        );
        println!(
            "  加速比 {:.3}×｜正确性：通用 {}｜专用 {}（不匹配 {} 个）",
            t_gen / t_bin,
            if ok_gen { "OK" } else { "FAIL" },
            if ok_bin { "OK" } else { "FAIL" },
            mism
        );

        // ---- 批处理口径：摊掉固定提交开销后再看 ALU 差异 ----
        // 单次 dispatch+sync 每次要吃约 60 µs 提交开销（见 bench_overhead），
        // 会把 ALU 上的改进稀释掉。这里连续提交 N 次、只同步一次。
        println!("  批处理口径（命令累积、一次提交）");
        println!("    N  | 通用 µs/次 | 专用 µs/次 | 加速比");
        for &n in &[1usize, 16, 64] {
            let tg = bench(10, || {
                for _ in 0..n {
                    dev.dispatch(
                        gen_pipe,
                        &[b_wpos, b_wneg, b_xpos, b_xneg, b_y_gen, b_p_gen],
                        groups,
                    )
                    .expect("派发通用版");
                }
                dev.sync().expect("同步");
            }) * 1e6
                / n as f64;
            let tb = bench(10, || {
                for _ in 0..n {
                    dev.dispatch(
                        bin_pipe,
                        &[b_wpos, b_wneg, b_xbin, b_wpc, b_wnc, b_y_bin, b_p_bin],
                        groups,
                    )
                    .expect("派发专用版");
                }
                dev.sync().expect("同步");
            }) * 1e6
                / n as f64;
            println!(
                "  {:>3} | {:>10.2} | {:>10.2} | {:>5.3}×",
                n,
                tg,
                tb,
                tg / tb
            );
        }
    }
}
