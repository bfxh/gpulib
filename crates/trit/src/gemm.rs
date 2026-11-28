//! 三值 GEMM 的 CUDA PTX 原型。
//!
//! `Y[m][n] = Σ_k W[m][k] * X[k][n]`，W 和 X 都是 `-1/0/+1`，按 32 个 trit
//! 一个 word 的 pos/neg 双位平面打包：
//!
//! - W 行主序：`wpos[row * words + wi]`
//! - X 列主序：`xpos[col * words + wi]`（等价于 `X^T` 的每一列连续）
//! - Y 行主序，`i32`
//!
//! 一个 block 覆盖 16×16 个输出，`tid.x` 是列、`tid.y` 是行；每个线程独立
//! 算一个输出，循环 words，点积仍然是四次 `popc`。不做 shared memory tile，
//! 也不做 warp 归约；W 的同一行会被 16 个列线程从 L1/L2 复用，X 的同一列
//! 会被 16 个行线程复用。
//!
//! 这是 GEMM 的第一条可验证路径，不是高性能实现；后续再叠 shared tile、
//! 多输出/线程和 f32 epilogue。

use gpulib_core::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TritGemmSpec {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl TritGemmSpec {
    pub const TILE: u32 = 16;

    pub fn words(&self) -> usize {
        self.k / 32
    }

    pub fn params(&self) -> [u32; 3] {
        [self.m as u32, self.n as u32, self.words() as u32]
    }

    pub fn groups(&self) -> [u32; 3] {
        [
            (self.n as u32).div_ceil(Self::TILE),
            (self.m as u32).div_ceil(Self::TILE),
            1,
        ]
    }

    pub fn validate(&self) -> Result<()> {
        if self.m == 0 || self.n == 0 {
            return Err(Error::Invalid("GEMM m/n 必须大于 0".into()));
        }
        if self.k == 0 || self.k % 32 != 0 {
            return Err(Error::Invalid(format!(
                "GEMM k 必须是 32 的正倍数：{}",
                self.k
            )));
        }
        if self.m > u32::MAX as usize || self.n > u32::MAX as usize {
            return Err(Error::Invalid("GEMM m/n 超出 u32".into()));
        }
        Ok(())
    }

    /// binding 顺序：`wpos, wneg, xpos, xneg, params, y`。
    pub fn lower_ptx(&self, entry: &str) -> Result<String> {
        self.validate()?;
        if !valid_ident(entry) {
            return Err(Error::Invalid(format!(
                "PTX entry 名非法：{entry}（只允许字母/数字/下划线）"
            )));
        }

        Ok(format!(
            r#".version 8.0
.target sm_80
.address_size 64

.visible .entry {entry}(
    .param .u64 wpos,
    .param .u64 wneg,
    .param .u64 xpos,
    .param .u64 xneg,
    .param .u64 params,
    .param .u64 y
)
{{
    .reg .u32 %r<18>;
    .reg .u64 %rd<12>;
    .reg .pred %p<5>;
    .reg .s32 %s<8>;

    ld.param.u64 %rd1, [wpos];
    ld.param.u64 %rd2, [wneg];
    ld.param.u64 %rd3, [xpos];
    ld.param.u64 %rd4, [xneg];
    ld.param.u64 %rd5, [params];
    ld.param.u64 %rd6, [y];

    ld.global.u32 %r1, [%rd5];
    ld.global.u32 %r2, [%rd5+4];
    ld.global.u32 %r3, [%rd5+8];

    mov.u32 %r4, %ctaid.x;
    shl.b32 %r5, %r4, 4;
    mov.u32 %r6, %tid.x;
    add.u32 %r7, %r5, %r6;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r9, %r8, 4;
    mov.u32 %r10, %tid.y;
    add.u32 %r11, %r9, %r10;

    setp.ge.u32 %p1, %r7, %r2;
    setp.ge.u32 %p2, %r11, %r1;
    @%p1 bra L_done;
    @%p2 bra L_done;

    mul.wide.u32 %rd7, %r11, %r3;
    shl.b64 %rd7, %rd7, 2;
    mul.wide.u32 %rd8, %r7, %r3;
    shl.b64 %rd8, %rd8, 2;

    mov.s32 %s1, 0;
    mov.u32 %r12, 0;

L_loop:
    setp.ge.u32 %p4, %r12, %r3;
    @%p4 bra L_store;

    mul.wide.u32 %rd9, %r12, 4;

    add.u64 %rd10, %rd1, %rd7;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.u32 %r13, [%rd10];

    add.u64 %rd10, %rd2, %rd7;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.u32 %r14, [%rd10];

    add.u64 %rd10, %rd3, %rd8;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.u32 %r15, [%rd10];

    add.u64 %rd10, %rd4, %rd8;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.u32 %r16, [%rd10];

    and.b32 %r17, %r13, %r15;
    popc.b32 %s2, %r17;
    and.b32 %r17, %r14, %r16;
    popc.b32 %s3, %r17;
    and.b32 %r17, %r13, %r16;
    popc.b32 %s4, %r17;
    and.b32 %r17, %r14, %r15;
    popc.b32 %s5, %r17;

    add.s32 %s1, %s1, %s2;
    add.s32 %s1, %s1, %s3;
    sub.s32 %s1, %s1, %s4;
    sub.s32 %s1, %s1, %s5;

    add.u32 %r12, %r12, 1;
    bra L_loop;

L_store:
    mul.wide.u32 %rd9, %r11, %r2;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd9, %rd9, %rd11;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd6, %rd9;
    st.global.u32 [%rd10], %s1;

L_done:
    ret;
}}
"#
        ))
    }
}

fn valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_shape() {
        assert!(TritGemmSpec { m: 1, n: 1, k: 32 }.validate().is_ok());
        assert!(TritGemmSpec { m: 0, n: 1, k: 32 }.validate().is_err());
        assert!(TritGemmSpec { m: 1, n: 0, k: 32 }.validate().is_err());
        assert!(TritGemmSpec { m: 1, n: 1, k: 31 }.validate().is_err());
    }

    #[test]
    fn params_and_groups() {
        let spec = TritGemmSpec { m: 33, n: 27, k: 128 };
        assert_eq!(spec.words(), 4);
        assert_eq!(spec.params(), [33, 27, 4]);
        assert_eq!(spec.groups(), [2, 3, 1]);
    }
}
