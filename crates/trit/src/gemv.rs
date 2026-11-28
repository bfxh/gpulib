//! 三值 GEMV 的 CUDA PTX lowering。
//!
//! `y[m] = Σ_k W[m][k] * x[k]`，W 和 x 都是 `-1/0/+1`，用 pos/neg 双位平面
//! 每 32 个 trit 打包。点积退化成四次 `popc`：
//!
//! `popc(wp & xp) + popc(wn & xn) - popc(wp & xn) - popc(wn & xp)`
//!
//! 一个 warp 处理一行：lane 按 32 步长遍历 words，warp `shfl.down` 归约，
//! lane0 写 `i32`。`m` / `words` 放在 params buffer 中，kernel 不依赖编译期
//! shape；grid 由 `TritGemvSpec::groups` 给出。
//!
//! 这是第一个 Trit GEMV 原型，不包含 tiling、多行/block、f32 scale 或 bias；
//! 后续再把 `y = (acc * scale + bias)` 的 epilogue 合进来。

use gpulib_core::{Error, Result};

/// 三值 GEMV 的 shape 与 launch 参数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TritGemvSpec {
    pub m: usize,
    pub k: usize,
}

impl TritGemvSpec {
    pub const WARPS_PER_BLOCK: u32 = 8;

    pub fn words(&self) -> usize {
        self.k / 32
    }

    /// params buffer 的内容：`[m, words]`，两个 u32。
    pub fn params(&self) -> [u32; 2] {
        [self.m as u32, self.words() as u32]
    }

    pub fn groups(&self) -> [u32; 3] {
        [
            (self.m as u32).div_ceil(Self::WARPS_PER_BLOCK),
            1,
            1,
        ]
    }

    pub fn validate(&self) -> Result<()> {
        if self.m == 0 {
            return Err(Error::Invalid("GEMV m 必须大于 0".into()));
        }
        if self.k == 0 || self.k % 32 != 0 {
            return Err(Error::Invalid(format!(
                "GEMV k 必须是 32 的正倍数：{}",
                self.k
            )));
        }
        if self.m > u32::MAX as usize || self.k > u32::MAX as usize {
            return Err(Error::Invalid("GEMV m/k 超出 u32".into()));
        }
        Ok(())
    }

    /// 生成 `entry` 的 PTX。binding 顺序固定：
    /// `wpos, wneg, xpos, xneg, params, y`。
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
    .reg .pred %p<4>;
    .reg .s32 %s<8>;

    ld.param.u64 %rd1, [wpos];
    ld.param.u64 %rd2, [wneg];
    ld.param.u64 %rd3, [xpos];
    ld.param.u64 %rd4, [xneg];
    ld.param.u64 %rd5, [params];
    ld.param.u64 %rd6, [y];

    ld.global.u32 %r1, [%rd5];
    ld.global.u32 %r2, [%rd5+4];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 3;
    add.u32 %r8, %r7, %r4;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_done;

    mul.wide.u32 %rd7, %r8, %r2;
    shl.b64 %rd7, %rd7, 2;

    mov.s32 %s1, 0;
    mov.u32 %r9, %r5;

L_loop:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_reduce;

    mul.wide.u32 %rd8, %r9, 4;

    add.u64 %rd9, %rd1, %rd7;
    add.u64 %rd9, %rd9, %rd8;
    ld.global.u32 %r10, [%rd9];

    add.u64 %rd9, %rd2, %rd7;
    add.u64 %rd9, %rd9, %rd8;
    ld.global.u32 %r11, [%rd9];

    add.u64 %rd9, %rd3, %rd8;
    ld.global.u32 %r12, [%rd9];

    add.u64 %rd9, %rd4, %rd8;
    ld.global.u32 %r13, [%rd9];

    and.b32 %r14, %r10, %r12;
    popc.b32 %s2, %r14;
    and.b32 %r15, %r11, %r13;
    popc.b32 %s3, %r15;
    and.b32 %r16, %r10, %r13;
    popc.b32 %s4, %r16;
    and.b32 %r17, %r11, %r12;
    popc.b32 %s5, %r17;

    add.s32 %s1, %s1, %s2;
    add.s32 %s1, %s1, %s3;
    sub.s32 %s1, %s1, %s4;
    sub.s32 %s1, %s1, %s5;

    add.u32 %r9, %r9, 32;
    bra L_loop;

L_reduce:
    shfl.sync.down.b32 %s2, %s1, 16, 0x1f, 0xffffffff;
    add.s32 %s1, %s1, %s2;
    shfl.sync.down.b32 %s2, %s1, 8, 0x1f, 0xffffffff;
    add.s32 %s1, %s1, %s2;
    shfl.sync.down.b32 %s2, %s1, 4, 0x1f, 0xffffffff;
    add.s32 %s1, %s1, %s2;
    shfl.sync.down.b32 %s2, %s1, 2, 0x1f, 0xffffffff;
    add.s32 %s1, %s1, %s2;
    shfl.sync.down.b32 %s2, %s1, 1, 0x1f, 0xffffffff;
    add.s32 %s1, %s1, %s2;

    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra L_done;

    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd11, %rd6, %rd10;
    st.global.u32 [%rd11], %s1;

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
        assert!(TritGemvSpec { m: 1, k: 32 }.validate().is_ok());
        assert!(TritGemvSpec { m: 0, k: 32 }.validate().is_err());
        assert!(TritGemvSpec { m: 1, k: 31 }.validate().is_err());
        assert!(TritGemvSpec { m: 1, k: 0 }.validate().is_err());
    }

    #[test]
    fn params_and_groups() {
        let spec = TritGemvSpec { m: 67, k: 4096 };
        assert_eq!(spec.words(), 128);
        assert_eq!(spec.params(), [67, 128]);
        assert_eq!(spec.groups(), [9, 1, 1]);
    }
}
