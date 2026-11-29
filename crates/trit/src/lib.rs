//! 三值张量的最小原型。
//!
//! 目标不是完整编译器，而是先把“三值”从手写 kernel 提升成一个一等类型：
//! `TritTensor` 负责位平面打包，`dot_cpu` 是参考，`dot_gpu` 复用现有
//! `kernels/trit_dot.spv`；`gemv` / `gemm` 已有 CUDA PTX lowering。
//!
//! `fusion` 模块是最小元素级融合 IR：`Add/Sub/Mul/Relu` 表达式树 →
//! 一个 CUDA PTX kernel（可选 q8 输出），并支持可选 CSE。它也能先 lowering
//! 成通用 SIMT IR，再走 `ir::Kernel::to_ptx()`，不再自己拼 PTX。
//! `ir` 模块是更底层的通用 SIMT IR：显式 block/thread 映射、循环、
//! 全局/共享 load/store、整数/浮点表达式，可生成任意 pointwise/reduction
//! kernel，不再为每个 op 手写 PTX。
//! `programs` 用 `ir` 组装具体程序：shared-tile 三值 GEMM、warp-per-row
//! 三值 GEMV（均有 i32 / f32 epilogue 版本），以及 naive / shared-tile /
//! vec4 / vec4 pair 的 2x conv。
//! `conv` 模块把 2x 上采样 3×3 conv + bias/affine/ReLU 的 epilogue 放进同一份 PTX：naive 版
//! 一线程一输出，tiled 版用 16×16 tile + shared memory 复用输入，vec4 版一个
//! block 处理 4 个 oc、每线程 4 个连续像素。`gemv` 模块把三值矩阵乘向量
//! lowering 成 warp-per-row 的 PTX（含 i32 / f32 epilogue），`gemm` 用 16×16
//! block、线程一输出，并提供按 32-word 分块的 shared tile 版和 f32
//! `scale/bias/ReLU` epilogue（global/shared 两条路径）；点积都走四次 `popc`。
//! 性能版仍需进一步向量化 / 多输出 / 更深融合，不是完整 Trit 编译器。

pub mod conv;
pub mod fusion;
pub mod gemm;
pub mod gemv;
pub mod ir;
pub mod programs;

use gpulib_core::{BindingKind, Buffer, Device, Error, Kernel, KernelSource, Result};

/// 三值向量：每个元素 `-1 / 0 / +1`，按每 32 个 trit 一个 `u32` 的双位平面存储。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TritTensor {
    pub pos: Vec<u32>,
    pub neg: Vec<u32>,
    pub len: usize,
}

impl TritTensor {
    /// 从 `-1/0/+1` 切片打包。越界值返回 `Invalid`。
    pub fn from_trits(trits: &[i8]) -> Result<Self> {
        if let Some((i, v)) = trits
            .iter()
            .enumerate()
            .find(|(_, v)| !(-1..=1).contains(*v))
        {
            return Err(Error::Invalid(format!(
                "第 {i} 个 trit 是 {v}，只允许 -1/0/+1"
            )));
        }
        let words = trits.len().div_ceil(32);
        let mut pos = vec![0u32; words];
        let mut neg = vec![0u32; words];
        for (k, &t) in trits.iter().enumerate() {
            let bit = 1u32 << (k % 32);
            if t > 0 {
                pos[k / 32] |= bit;
            } else if t < 0 {
                neg[k / 32] |= bit;
            }
        }
        Ok(Self {
            pos,
            neg,
            len: trits.len(),
        })
    }

    pub fn words(&self) -> usize {
        self.pos.len()
    }

    /// 解包回 `-1/0/+1`，用于调试和参考。
    pub fn to_trits(&self) -> Vec<i8> {
        let mut out = Vec::with_capacity(self.len);
        for k in 0..self.len {
            let bit = 1u32 << (k % 32);
            let p = self.pos[k / 32] & bit != 0;
            let n = self.neg[k / 32] & bit != 0;
            out.push(match (p, n) {
                (true, false) => 1,
                (false, true) => -1,
                _ => 0,
            });
        }
        out
    }

    fn check_same_len(&self, other: &Self) -> Result<()> {
        if self.len != other.len {
            return Err(Error::Invalid(format!(
                "长度不一致：{} vs {}",
                self.len, other.len
            )));
        }
        Ok(())
    }

    /// CPU 参考：每个 word 两次 popcount（same / cross），再求和。
    pub fn dot_cpu(&self, other: &Self) -> Result<i64> {
        self.check_same_len(other)?;
        let mut total = 0i64;
        for i in 0..self.words() {
            let same = (self.pos[i] & other.pos[i]).count_ones()
                + (self.neg[i] & other.neg[i]).count_ones();
            let cross = (self.pos[i] & other.neg[i]).count_ones()
                + (self.neg[i] & other.pos[i]).count_ones();
            total += same as i64 - cross as i64;
        }
        Ok(total)
    }
}

const TRIT_DOT_SPV: &[u8] = include_bytes!("../../../kernels/trit_dot.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn upload_u32<D: Device + ?Sized>(dev: &D, v: &[u32]) -> Result<Buffer> {
    let b = dev.create_buffer(v.len() * 4)?;
    dev.upload(b, &u32_bytes(v))?;
    Ok(b)
}

/// GPU 路径：复用 `kernels/trit_dot.spv`，每线程处理一个 `u32`，最后在 CPU 求和。
///
/// 这是原型：先证明 `TritTensor` 的打包/参考/GPU 三方能对上，后续再把
// 归约、GEMV、GEMM 做成真正的 IR lowering。
pub fn dot_gpu<D: Device + ?Sized>(dev: &D, a: &TritTensor, b: &TritTensor) -> Result<i64> {
    a.check_same_len(b)?;
    let words = a.words();
    if words == 0 {
        return Ok(0);
    }

    let ba_pos = upload_u32(dev, &a.pos)?;
    let ba_neg = upload_u32(dev, &a.neg)?;
    let bb_pos = upload_u32(dev, &b.pos)?;
    let bb_neg = upload_u32(dev, &b.neg)?;
    let out = dev.create_buffer(words * 4)?;

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(TRIT_DOT_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 5],
    };
    let pipe = dev.compile(&kernel)?;
    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba_pos, ba_neg, bb_pos, bb_neg, out], groups)?;
    dev.sync()?;

    let raw = dev.download(out)?;
    let total = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
        .sum();

    for buf in [ba_pos, ba_neg, bb_pos, bb_neg, out] {
        let _ = dev.destroy_buffer(buf);
    }
    Ok(total)
}
