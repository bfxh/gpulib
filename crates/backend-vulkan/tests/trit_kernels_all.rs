//! 覆盖全部三值 kernel 变体的正确性测试。
//!
//! 背景：这些 kernel 的基准长期用构造位模式（`0xAAAA_AAAA` 等）当输入且从不
//! 回读比对，一旦某条公式写错也不会暴露（交错布局的负项恒为 0 就是这样藏了
//! 很久）。本文件用随机三值数据 + CPU 标量参考，把每个变体都验一遍。
//!
//! 覆盖：gemv_trit（双数组）、gemv_trit_iw（交错）、gemv_trit_sw（swizzle）、
//! gemv_trit_tile（共享内存 tiling）、gemm_trit_batch（prefill batch）。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_TRIT_IW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_iw.spv");
const GEMV_TRIT_SW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_sw.spv");
const GEMV_TRIT_TILE_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_tile.spv");
const GEMM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");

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

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn get_i32(dev: &VulkanDevice, buf: Buffer) -> Vec<i32> {
    dev.download(buf)
        .expect("下载")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dev_or_skip() -> Option<VulkanDevice> {
    VulkanDevice::new().ok()
}

/// 交错格式单 word 编码：pos = bit 2i+1，neg = bit 2i
fn enc_trit(v: i8, pos_bit: u32) -> u32 {
    match v {
        1 => pos_bit,
        -1 => pos_bit >> 1,
        _ => 0,
    }
}

struct Fixture {
    w: Vec<i8>,
    x: Vec<i8>,
    m: usize,
    k: usize,
    batch: usize,
}

fn make(m: usize, k: usize, batch: usize, seed0: u64) -> Fixture {
    let mut seed = seed0;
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
    let x: Vec<i8> = (0..batch * k)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    Fixture { w, x, m, k, batch }
}

impl Fixture {
    /// 双数组布局（每 word 32 trit）
    fn dual(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let dw = self.k / 32;
        let mut wpos = vec![0u32; self.m * dw];
        let mut wneg = vec![0u32; self.m * dw];
        let mut xpos = vec![0u32; self.batch * dw];
        let mut xneg = vec![0u32; self.batch * dw];
        for r in 0..self.m {
            for c in 0..self.k {
                let bit = 1u32 << (c % 32);
                match self.w[r * self.k + c] {
                    1 => wpos[r * dw + c / 32] |= bit,
                    -1 => wneg[r * dw + c / 32] |= bit,
                    _ => {}
                }
            }
        }
        for b in 0..self.batch {
            for c in 0..self.k {
                let bit = 1u32 << (c % 32);
                match self.x[b * self.k + c] {
                    1 => xpos[b * dw + c / 32] |= bit,
                    -1 => xneg[b * dw + c / 32] |= bit,
                    _ => {}
                }
            }
        }
        (wpos, wneg, xpos, xneg)
    }

    /// 普通交错布局：w[m*words + wi]
    fn interleaved(&self) -> (Vec<u32>, Vec<u32>) {
        let words = self.k / 16;
        let mut w = vec![0u32; self.m * words];
        let mut x = vec![0u32; self.batch * words];
        for r in 0..self.m {
            for c in 0..self.k {
                let pb = 1u32 << ((c % 16) * 2 + 1);
                w[r * words + c / 16] |= enc_trit(self.w[r * self.k + c], pb);
            }
        }
        for b in 0..self.batch {
            for c in 0..self.k {
                let pb = 1u32 << ((c % 16) * 2 + 1);
                x[b * words + c / 16] |= enc_trit(self.x[b * self.k + c], pb);
            }
        }
        (w, x)
    }

    /// swizzle 布局：w[((m/32)*words + wi)*32 + (m%32)]
    fn swizzled(&self) -> Vec<u32> {
        let words = self.k / 16;
        let (plain, _) = self.interleaved();
        let mut sw = vec![0u32; self.m * words];
        for mm in 0..self.m {
            let mg = mm / 32;
            let ml = mm % 32;
            for wi in 0..words {
                sw[(mg * words + wi) * 32 + ml] = plain[mm * words + wi];
            }
        }
        sw
    }

    fn reference(&self) -> Vec<i32> {
        let mut r = vec![0i32; self.m * self.batch];
        for row in 0..self.m {
            for b in 0..self.batch {
                let mut s = 0i32;
                for c in 0..self.k {
                    s += (self.w[row * self.k + c] as i32) * (self.x[b * self.k + c] as i32);
                }
                r[row * self.batch + b] = s;
            }
        }
        r
    }
}

fn compile(dev: &VulkanDevice, spv: &[u8], n_storage: usize) -> gpulib_core::PipelineId {
    let mut bindings = vec![BindingKind::Storage; n_storage];
    bindings.push(BindingKind::Uniform);
    dev.compile(&Kernel {
        source: KernelSource::SpirV(spv_words(spv)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings,
    })
    .expect("编译 kernel")
}

#[test]
fn all_gemv_variants_match_scalar_reference() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    // M=64 覆盖 swizzle 的 32 行组边界（两组），K=128 → 8 words
    let f = make(64, 128, 1, 0xC0FF_EE12_3456_789Au64);
    let reference = f.reference();
    let groups = [(f.m as u32).div_ceil(256), 1, 1];

    let (wpos, wneg, xpos, xneg) = f.dual();
    let (wiw, xiw) = f.interleaved();
    let wsw = f.swizzled();

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &u32s_bytes(data)).expect("上传");
        b
    };

    let p_dual = compile(&dev, GEMV_TRIT_SPV, 5);
    let p_iw = compile(&dev, GEMV_TRIT_IW_SPV, 3);
    let p_sw = compile(&dev, GEMV_TRIT_SW_SPV, 3);
    let p_tile = compile(&dev, GEMV_TRIT_TILE_SPV, 3);

    let mut results: Vec<(&str, Vec<i32>)> = Vec::new();

    // 双数组
    {
        let y = mk(&vec![0u32; f.m]);
        let p = params_buf(&dev, f.m as u32, f.k as u32, 1);
        dev.dispatch(
            p_dual,
            &[mk(&wpos), mk(&wneg), mk(&xpos), mk(&xneg), y, p],
            groups,
        )
        .expect("派发双数组");
        dev.sync().expect("同步");
        results.push(("gemv_trit（双数组）", get_i32(&dev, y)));
    }

    // 交错
    {
        let y = mk(&vec![0u32; f.m]);
        let p = params_buf(&dev, f.m as u32, f.k as u32, 1);
        dev.dispatch(p_iw, &[mk(&wiw), mk(&xiw), y, p], groups)
            .expect("派发交错");
        dev.sync().expect("同步");
        results.push(("gemv_trit_iw（交错）", get_i32(&dev, y)));
    }

    // swizzle
    {
        let y = mk(&vec![0u32; f.m]);
        let p = params_buf(&dev, f.m as u32, f.k as u32, 1);
        dev.dispatch(p_sw, &[mk(&wsw), mk(&xiw), y, p], groups)
            .expect("派发 swizzle");
        dev.sync().expect("同步");
        results.push(("gemv_trit_sw（swizzle）", get_i32(&dev, y)));
    }

    // tiling（用普通交错布局）
    {
        let y = mk(&vec![0u32; f.m]);
        let p = params_buf(&dev, f.m as u32, f.k as u32, 1);
        dev.dispatch(p_tile, &[mk(&wiw), mk(&xiw), y, p], groups)
            .expect("派发 tiling");
        dev.sync().expect("同步");
        results.push(("gemv_trit_tile（tiling）", get_i32(&dev, y)));
    }

    let mut failures = Vec::new();
    for (name, got) in &results {
        let bad = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
        println!("{name}: {} 个输出，{bad} 个不匹配", got.len());
        if bad > 0 {
            failures.push(format!("{name}：{bad} 个不匹配"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("；"));
}

#[test]
fn gemm_batch_matches_scalar_reference() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    let f = make(64, 128, 4, 0x0BAD_F00D_DEAD_BEEFu64);
    let reference = f.reference();
    let (wiw, xiw) = f.interleaved();
    let groups = [(f.m as u32).div_ceil(256), 1, 1];

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &u32s_bytes(data)).expect("上传");
        b
    };

    let pipe = compile(&dev, GEMM_TRIT_SPV, 3);
    let y = mk(&vec![0u32; f.m * f.batch]);
    let p = params_buf(&dev, f.m as u32, f.k as u32, f.batch as u32);

    dev.dispatch(pipe, &[mk(&wiw), mk(&xiw), y, p], groups)
        .expect("派发 gemm");
    dev.sync().expect("同步");

    let got = get_i32(&dev, y);
    let bad = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
    println!("gemm_trit_batch: {} 个输出，{bad} 个不匹配", got.len());
    assert_eq!(bad, 0, "gemm_trit_batch 与标量参考不一致：{bad} 个");
}
