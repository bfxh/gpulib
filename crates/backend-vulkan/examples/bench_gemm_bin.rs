//! prefill 场景：通用位串行（4 popc）vs ternary 专用（2 popc）。
//!
//! 小形状用随机三值权重 + 二值激活做正确性校验，大形状测速度。
//! 两个 kernel 共用同一份交错布局数据（1 word = 16 trit，偶 pos / 奇 neg）。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const GEMM_TRIT_BIN_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_bin_batch.spv");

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

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// 交错打包权重，并统计每行 |wp| / |wn|
fn pack_w(w: &[i8], m: usize, k: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let words_k = k / 16;
    let mut ww = vec![0u32; m * words_k];
    let mut pc = vec![0u32; m];
    let mut nc = vec![0u32; m];
    for r in 0..m {
        for c in 0..k {
            let idx = r * words_k + c / 16;
            // kernel 约定：POS_MASK = 0xAAAA_AAAA 提取 bit 2i+1，故 pos 放奇数位
            let pos_bit = 1u32 << ((c % 16) * 2 + 1);
            match w[r * k + c] {
                1 => {
                    ww[idx] |= pos_bit;
                    pc[r] += 1;
                }
                -1 => {
                    ww[idx] |= pos_bit >> 1;
                    nc[r] += 1;
                }
                _ => {}
            }
        }
    }
    (ww, pc, nc)
}

fn pack_x(x: &[i8], batch: usize, k: usize) -> Vec<u32> {
    let words_k = k / 16;
    let mut xw = vec![0u32; batch * words_k];
    for b in 0..batch {
        for c in 0..k {
            let idx = b * words_k + c / 16;
            let pos_bit = 1u32 << ((c % 16) * 2 + 1);
            match x[b * k + c] {
                1 => xw[idx] |= pos_bit,
                -1 => xw[idx] |= pos_bit >> 1,
                _ => {}
            }
        }
    }
    xw
}

struct Setup {
    ww: Vec<u32>,
    pc: Vec<u32>,
    nc: Vec<u32>,
    xw: Vec<u32>,
    reference: Option<Vec<i32>>,
}

fn make_setup(m: usize, k: usize, batch: usize, random: bool, seed0: u64) -> Setup {
    let mut seed = seed0;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };

    let w: Vec<i8> = if random {
        (0..m * k)
            .map(|_| match next() % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect()
    } else {
        vec![1i8; m * k] // 全 +1：解析解使校验代价为零
    };
    let x: Vec<i8> = if random {
        (0..batch * k)
            .map(|_| if next() & 1 == 0 { -1 } else { 1 })
            .collect()
    } else {
        vec![1i8; batch * k]
    };

    let (ww, pc, nc) = pack_w(&w, m, k);
    let xw = pack_x(&x, batch, k);

    let reference = if random {
        let mut r = vec![0i32; m * batch];
        for row in 0..m {
            for b in 0..batch {
                let mut s = 0i32;
                for c in 0..k {
                    s += (w[row * k + c] as i32) * (x[b * k + c] as i32);
                }
                r[row * batch + b] = s;
            }
        }
        Some(r)
    } else {
        None
    };

    Setup {
        ww,
        pc,
        nc,
        xw,
        reference,
    }
}

fn get_i32(dev: &VulkanDevice, buf: Buffer) -> Vec<i32> {
    dev.download(buf)
        .expect("下载 y")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let gen_pipe = dev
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
    let bin_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_TRIT_BIN_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
                BindingKind::Storage,
                BindingKind::Storage,
            ],
        })
        .expect("编译 gemm_trit_bin_batch");

    // ---------------- 正确性校验（随机数据，小形状）----------------
    {
        let (m, k, batch) = (256usize, 4096usize, 4usize);
        let s = make_setup(m, k, batch, true, 0xDEAD_BEEF_1234_5678);
        let words_k = k / 16;

        let b_w = dev.create_buffer(s.ww.len() * 4).expect("w");
        dev.upload(b_w, &u32s_bytes(&s.ww)).expect("上传 w");
        let b_x = dev.create_buffer(s.xw.len() * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&s.xw)).expect("上传 x");
        let b_pc = dev.create_buffer(m * 4).expect("pc");
        let b_nc = dev.create_buffer(m * 4).expect("nc");
        dev.upload(b_pc, &u32s_bytes(&s.pc)).expect("上传 pc");
        dev.upload(b_nc, &u32s_bytes(&s.nc)).expect("上传 nc");
        let b_yg = dev.create_buffer(m * batch * 4).expect("yg");
        let b_yb = dev.create_buffer(m * batch * 4).expect("yb");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);
        let groups = [(m as u32).div_ceil(256), 1, 1];

        dev.dispatch(gen_pipe, &[b_w, b_x, b_yg, b_p], groups)
            .expect("派发通用");
        dev.dispatch(bin_pipe, &[b_w, b_x, b_yb, b_p, b_pc, b_nc], groups)
            .expect("派发专用");
        dev.sync().expect("同步");

        let yg = get_i32(&dev, b_yg);
        let yb = get_i32(&dev, b_yb);
        let r = s.reference.as_ref().expect("参考值");

        let bad_g = yg.iter().zip(r).filter(|(a, b)| a != b).count();
        let bad_b = yb.iter().zip(r).filter(|(a, b)| a != b).count();
        println!(
            "\n正确性校验 M={m} K={k} batch={batch}（随机三值权重 + 二值激活，{} 个输出）",
            r.len()
        );
        println!(
            "  通用位串行：{}｜ternary 专用：{}",
            if bad_g == 0 { "OK".to_string() } else { format!("FAIL {bad_g} 个") },
            if bad_b == 0 { "OK".to_string() } else { format!("FAIL {bad_b} 个") }
        );
        let _ = words_k;
    }

    // ---------------- 性能（构造数据，全 +1）----------------
    let (m, k) = (4096usize, 4096usize);
    let setup = make_setup(m, k, 64, false, 0);

    let b_w = dev.create_buffer(setup.ww.len() * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&setup.ww)).expect("上传 w");
    let b_pc = dev.create_buffer(m * 4).expect("pc");
    let b_nc = dev.create_buffer(m * 4).expect("nc");
    dev.upload(b_pc, &u32s_bytes(&setup.pc)).expect("上传 pc");
    dev.upload(b_nc, &u32s_bytes(&setup.nc)).expect("上传 nc");

    println!("\nGEMM M={m} K={k}（权重 {:.1} MB，交错布局）", setup.ww.len() * 4 / 1_000_000);
    println!("  batch | 通用 4popc | 专用 2popc | 加速比");

    for &batch in &[1usize, 8, 32, 64] {
        let s = make_setup(m, k, batch, false, 0);
        let b_x = dev.create_buffer(s.xw.len() * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&s.xw)).expect("上传 x");
        let b_yg = dev.create_buffer(m * batch * 4).expect("yg");
        let b_yb = dev.create_buffer(m * batch * 4).expect("yb");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32);
        let groups = [(m as u32).div_ceil(256), 1, 1];

        let tg = bench(20, || {
            dev.dispatch(gen_pipe, &[b_w, b_x, b_yg, b_p], groups)
                .expect("派发通用");
            dev.sync().expect("同步");
        });
        let tb = bench(20, || {
            dev.dispatch(bin_pipe, &[b_w, b_x, b_yb, b_p, b_pc, b_nc], groups)
                .expect("派发专用");
            dev.sync().expect("同步");
        });

        // 全 +1 时解析解：每个输出 = K
        let yb = get_i32(&dev, b_yb);
        let solved = yb.iter().all(|&v| v == k as i32);

        println!(
            "  {:>5} | {:>8.3} ms | {:>8.3} ms | {:>5.2}× {}",
            batch,
            tg * 1e3,
            tb * 1e3,
            tg / tb,
            if solved { "" } else { "（结果异常）" }
        );
    }
}
