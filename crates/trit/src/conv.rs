//! 2x 上采样 3×3 conv + scale/bias + affine + ReLU 的 PTX lowering。
//!
//! 这是**正确性原型**，不是性能内核：一个线程算一个输出像素，直接读全局内存，
//! 不做 tile / 共享内存 / 向量化。它证明“conv 的 epilogue 可以进同一个 PTX”，
//! 性能版仍需 tiled 内核。
//!
//! 权重布局与 `kernels/conv_tiled.wgsl` 一致：
//! - `wgt` 是 packed i8，每 4 个权重一个 u32；
//! - 每个输出通道 `words = cin * 9 / 4`，要求 `cin * 9` 能被 4 整除；
//! - `scale[oc]`、`bias[oc]`、`ga[oc]`、`gb[oc]` 各是 f32；
//! - 输出 `y = max((acc * scale + bias) * ga + gb, 0)`。

use gpulib_core::{Error, Result};
use std::fmt::Write;

/// 固定的 2x 上采样 3×3 conv 形状。
#[derive(Clone, Copy, Debug)]
pub struct Conv2xFusedSpec {
    pub cout: usize,
    pub cin: usize,
    /// 输出高度（偶数）。
    pub h: usize,
    /// 输出宽度（偶数）。
    pub w: usize,
}

impl Conv2xFusedSpec {
    pub fn words(&self) -> usize {
        self.cin * 9 / 4
    }

    fn validate(&self) -> Result<()> {
        if self.cout == 0 || self.cin == 0 || self.h == 0 || self.w == 0 {
            return Err(Error::Invalid("conv 形状不能为 0".into()));
        }
        if self.h % 2 != 0 || self.w % 2 != 0 {
            return Err(Error::Invalid(format!(
                "2x conv 的输出高宽必须是偶数：h={}, w={}",
                self.h, self.w
            )));
        }
        if self.cin % 4 != 0 {
            return Err(Error::Invalid(format!(
                "packed i8 权重要求 cin 是 4 的倍数：cin={}",
                self.cin
            )));
        }
        let total = self.cout * self.h * self.w;
        if total > u32::MAX as usize {
            return Err(Error::Invalid("conv 输出元素数超过 u32".into()));
        }
        Ok(())
    }

    /// 每个输出元素对应的输入坐标（与 `conv_tiled.wgsl` 的 2x 采样一致）。
    pub fn input_coord(&self, oy: usize, ox: usize, ky: usize, kx: usize) -> (isize, isize) {
        let iy = ((oy + ky + 1) / 2) as isize - 1;
        let ix = ((ox + kx + 1) / 2) as isize - 1;
        (iy, ix)
    }

    /// 生成 PTX。`entry` 是入口名；binding 顺序固定为
    /// `inp, wgt, scale, bias, ga, gb, out`，全部 storage。
    pub fn lower_ptx(&self, entry: &str) -> Result<String> {
        if !valid_ident(entry) {
            return Err(Error::Invalid(format!(
                "PTX entry 名非法：{entry}（只允许字母/数字/下划线）"
            )));
        }
        self.validate()?;

        let ih = self.h / 2;
        let iw = self.w / 2;
        let total = self.cout * self.h * self.w;
        let words = self.words();
        let mut body = String::new();

        for c in 0..self.cin {
            for ky in 0..3 {
                for kx in 0..3 {
                    let tap = ky * 3 + kx;
                    let k = c * 9 + tap;
                    let word = k / 4;
                    let shift = (k % 4) * 8;
                    let label = format!("SKIP_{k}");
                    writeln!(
                        body,
                        "    mov.s32 %s1, %r10;\n\
    add.s32 %s1, %s1, {row_add};\n\
    shr.s32 %s1, %s1, 1;\n\
    sub.s32 %s1, %s1, 1;\n\
    setp.lt.s32 %p1, %s1, 0;\n\
    @%p1 bra {label};\n\
    setp.ge.s32 %p1, %s1, {ih};\n\
    @%p1 bra {label};\n\
    mov.s32 %s2, %r8;\n\
    add.s32 %s2, %s2, {col_add};\n\
    shr.s32 %s2, %s2, 1;\n\
    sub.s32 %s2, %s2, 1;\n\
    setp.lt.s32 %p1, %s2, 0;\n\
    @%p1 bra {label};\n\
    setp.ge.s32 %p1, %s2, {iw};\n\
    @%p1 bra {label};\n\
    mul.lo.s32 %s3, %s1, {iw};\n\
    add.s32 %s3, %s3, %s2;\n\
    add.s32 %s3, %s3, {in_plane};\n\
    mov.u32 %rIdx, %s3;\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rd1, %rdOff;\n\
    ld.global.f32 %fVal, [%rdTmp];\n\
    mul.lo.s32 %s4, %r9, {words};\n\
    add.s32 %s4, %s4, {word};\n\
    mov.u32 %rIdx, %s4;\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rd2, %rdOff;\n\
    ld.global.u32 %rWord, [%rdTmp];\n\
    bfe.s32 %s5, %rWord, {shift}, 8;\n\
    cvt.rn.f32.s32 %fW, %s5;\n\
    fma.rn.f32 %fAcc, %fVal, %fW, %fAcc;\n\
{label}:\n",
                        row_add = ky + 1,
                        col_add = kx + 1,
                        ih = ih,
                        iw = iw,
                        in_plane = c * ih * iw,
                        words = words,
                        word = word,
                        shift = shift,
                        label = label,
                    )
                    .expect("写入 conv PTX body");
                }
            }
        }

        let ptx = format!(
            ".version 8.0\n\
.target sm_80\n\
.address_size 64\n\n\
.visible .entry {entry}(\n\
    .param .u64 inp,\n\
    .param .u64 wgt,\n\
    .param .u64 scale,\n\
    .param .u64 bias,\n\
    .param .u64 ga,\n\
    .param .u64 gb,\n\
    .param .u64 out\n\
)\n\
{{\n\
    .reg .pred %p1;\n\
    .reg .u32 %r5, %r6, %r7, %r8, %r9, %r10, %rIdx, %rWord;\n\
    .reg .s32 %s1, %s2, %s3, %s4, %s5;\n\
    .reg .u64 %rd1, %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rdOff, %rdTmp;\n\
    .reg .f32 %fAcc, %fVal, %fW, %fT, %fScale, %fBias, %fGa, %fGb;\n\n\
    ld.param.u64 %rd1, [inp];\n\
    ld.param.u64 %rd2, [wgt];\n\
    ld.param.u64 %rd3, [scale];\n\
    ld.param.u64 %rd4, [bias];\n\
    ld.param.u64 %rd5, [ga];\n\
    ld.param.u64 %rd6, [gb];\n\
    ld.param.u64 %rd7, [out];\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r5, %r5, %r6, %r7;\n\
    setp.ge.u32 %p1, %r5, {total};\n\
    @%p1 bra DONE;\n\
    mov.u32 %r6, {w};\n\
    div.u32 %r7, %r5, %r6;\n\
    rem.u32 %r8, %r5, %r6;\n\
    div.u32 %r9, %r7, {h};\n\
    rem.u32 %r10, %r7, {h};\n\
    mov.f32 %fAcc, 0f00000000;\n\n\
{body}\n\
    mul.wide.u32 %rdOff, %r9, 4;\n\
    add.u64 %rdTmp, %rd3, %rdOff;\n\
    ld.global.f32 %fScale, [%rdTmp];\n\
    add.u64 %rdTmp, %rd4, %rdOff;\n\
    ld.global.f32 %fBias, [%rdTmp];\n\
    add.u64 %rdTmp, %rd5, %rdOff;\n\
    ld.global.f32 %fGa, [%rdTmp];\n\
    add.u64 %rdTmp, %rd6, %rdOff;\n\
    ld.global.f32 %fGb, [%rdTmp];\n\
    mul.f32 %fT, %fAcc, %fScale;\n\
    add.f32 %fT, %fT, %fBias;\n\
    mul.f32 %fT, %fT, %fGa;\n\
    add.f32 %fT, %fT, %fGb;\n\
    max.f32 %fT, %fT, 0f00000000;\n\
    mul.wide.u32 %rdOff, %r5, 4;\n\
    add.u64 %rdTmp, %rd7, %rdOff;\n\
    st.global.f32 [%rdTmp], %fT;\n\n\
DONE:\n\
    ret;\n\
}}\n",
            entry = entry,
            total = total,
            w = self.w,
            h = self.h,
            body = body,
        );
        Ok(ptx)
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

    fn tiny() -> Conv2xFusedSpec {
        Conv2xFusedSpec {
            cout: 4,
            cin: 4,
            h: 8,
            w: 8,
        }
    }

    #[test]
    fn ptx_contains_bias_and_relu_epilogue() {
        let ptx = tiny().lower_ptx("conv_bias_relu").expect("lower conv");
        assert!(ptx.contains(".visible .entry conv_bias_relu"));
        assert!(ptx.contains("ld.global.f32 %fBias"));
        assert!(ptx.contains("max.f32 %fT, %fT, 0f00000000"));
    }

    #[test]
    fn odd_output_is_rejected() {
        let mut spec = tiny();
        spec.h = 7;
        let err = spec.lower_ptx("bad_conv").expect_err("奇数输出必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn cin_not_multiple_of_four_is_rejected() {
        let mut spec = tiny();
        spec.cin = 3;
        let err = spec.lower_ptx("bad_conv").expect_err("cin=3 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn input_coord_matches_2x_sampling() {
        let spec = tiny();
        assert_eq!(spec.input_coord(0, 0, 0, 0), (-1, -1));
        assert_eq!(spec.input_coord(0, 0, 1, 1), (0, 0));
        assert_eq!(spec.input_coord(2, 2, 0, 0), (0, 0));
    }
}
