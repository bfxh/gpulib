//! 交错布局（pos/neg 打包进同一 word）的正确性回归测试。
//!
//! 回归背景：交错布局里 `POS_MASK = 0xAAAA_AAAA`（bit 2i+1）与
//! `NEG_MASK = 0x5555_5555`（bit 2i）不相交，若直接写
//!
//! ```wgsl
//! acc += popc(wp & xp) + popc(wn & xn) - popc(wp & xn) - popc(wn & xp);
//! ```
//!
//! 则 `wp & xn`、`wn & xp` 恒为 0，两个负项永久失效。正确写法必须先把 neg
//! 位平面移位对齐到 pos 位：
//!
//! ```wgsl
//! - popc(wp & (xn << 1u)) - popc(wn & (xp >> 1u))
//! ```
//!
//! 该错误在「权重全 +1、激活全 +1」时不会暴露（wn/xn 为 0），所以基准测试
//! 曾长期给出错误但看起来正常的结果。本测试用「全 +1 权重 × 全 -1 激活」
//! 这一最小反例固定住它。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_TRIT_IW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_iw.spv");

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

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn get_i32(dev: &VulkanDevice, buf: Buffer) -> Vec<i32> {
    dev.download(buf)
        .expect("下载 y")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dev_or_skip() -> Option<VulkanDevice> {
    VulkanDevice::new().ok()
}

#[test]
fn interleaved_all_pos_times_all_neg() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    // w 全 +1 → 交错 0xAAAA_AAAA（pos 位 = bit 2i+1）
    // x 全 -1 → 交错 0x5555_5555（neg 位 = bit 2i）
    // 期望 Σ = 32 × (+1)(-1) = -32
    let (m, k) = (1usize, 32usize);
    let words = k / 16;
    let b_w = dev.create_buffer(words * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&vec![0xAAAA_AAAAu32; words]))
        .expect("上传 w");
    let b_x = dev.create_buffer(words * 4).expect("x");
    dev.upload(b_x, &u32s_bytes(&vec![0x5555_5555u32; words]))
        .expect("上传 x");
    let b_y = dev.create_buffer(m * 4).expect("y");
    let b_p = params_buf(&dev, m as u32, k as u32);

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_IW_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_trit_iw");
    dev.dispatch(pipe, &[b_w, b_x, b_y, b_p], [1, 1, 1])
        .expect("派发");
    dev.sync().expect("同步");

    let got = get_i32(&dev, b_y)[0];
    assert_eq!(got, -32, "交错布局负项失效（得到 {got}，应为 -32）");
}

#[test]
fn interleaved_matches_dual_array() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    // 同一份随机三值数据，两种布局必须给出相同结果
    let (m, k) = (16usize, 128usize);
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let w: Vec<i8> = (0..m * k)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let x: Vec<i8> = (0..k)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();

    // 双数组布局：每 word 32 个 trit
    let dw = k / 32;
    let mut wpos = vec![0u32; m * dw];
    let mut wneg = vec![0u32; m * dw];
    let mut xpos = vec![0u32; dw];
    let mut xneg = vec![0u32; dw];
    for r in 0..m {
        for c in 0..k {
            let bit = 1u32 << (c % 32);
            match w[r * k + c] {
                1 => wpos[r * dw + c / 32] |= bit,
                -1 => wneg[r * dw + c / 32] |= bit,
                _ => {}
            }
        }
    }
    for c in 0..k {
        let bit = 1u32 << (c % 32);
        match x[c] {
            1 => xpos[c / 32] |= bit,
            -1 => xneg[c / 32] |= bit,
            _ => {}
        }
    }

    // 交错布局：每 word 16 个 trit，pos = bit 2i+1，neg = bit 2i
    let iw = k / 16;
    let mut wiw = vec![0u32; m * iw];
    let mut xiw = vec![0u32; iw];
    for r in 0..m {
        for c in 0..k {
            let pos_bit = 1u32 << ((c % 16) * 2 + 1);
            match w[r * k + c] {
                1 => wiw[r * iw + c / 16] |= pos_bit,
                -1 => wiw[r * iw + c / 16] |= pos_bit >> 1,
                _ => {}
            }
        }
    }
    for c in 0..k {
        let pos_bit = 1u32 << ((c % 16) * 2 + 1);
        match x[c] {
            1 => xiw[c / 16] |= pos_bit,
            -1 => xiw[c / 16] |= pos_bit >> 1,
            _ => {}
        }
    }

    let dual_pipe = dev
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
    let iw_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_IW_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_trit_iw");

    let mk = |len: usize, data: &[u32]| {
        let b = dev.create_buffer(len * 4).expect("buf");
        dev.upload(b, &u32s_bytes(data)).expect("上传");
        b
    };

    let groups = [(m as u32).div_ceil(256), 1, 1];
    let b_y1 = dev.create_buffer(m * 4).expect("y1");
    let b_y2 = dev.create_buffer(m * 4).expect("y2");
    let b_p1 = params_buf(&dev, m as u32, k as u32);
    let b_p2 = params_buf(&dev, m as u32, k as u32);

    dev.dispatch(
        dual_pipe,
        &[
            mk(m * dw, &wpos),
            mk(m * dw, &wneg),
            mk(dw, &xpos),
            mk(dw, &xneg),
            b_y1,
            b_p1,
        ],
        groups,
    )
    .expect("派发双数组");
    dev.dispatch(
        iw_pipe,
        &[mk(m * iw, &wiw), mk(iw, &xiw), b_y2, b_p2],
        groups,
    )
    .expect("派发交错");
    dev.sync().expect("同步");

    let y_dual = get_i32(&dev, b_y1);
    let y_iw = get_i32(&dev, b_y2);

    // 同时与 CPU 标量参考对照
    let mut reference = vec![0i32; m];
    for r in 0..m {
        let mut s = 0i32;
        for c in 0..k {
            s += (w[r * k + c] as i32) * (x[c] as i32);
        }
        reference[r] = s;
    }

    assert_eq!(y_dual, reference, "双数组布局结果与标量参考不一致");
    assert_eq!(y_iw, reference, "交错布局结果与标量参考不一致");
}
