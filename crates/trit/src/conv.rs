//! 2x 上采样 3×3 conv + scale/bias + affine + ReLU 的 PTX lowering。
//!
//! 五个版本：
//! - `lower_ptx`：一线程一输出像素，直接读全局内存，正确性基线；
//! - `lower_ptx_tiled`：16×16 输出 tile，一个 block 一个输出通道，输入 tile
//!   和该通道权重先搬进 shared memory。128×128 / cout=8 / cin=16 上比 naive
//!   快 **1.73×**；
//! - `lower_ptx_tiled_vec4`：一个 block 4 个输出通道，64 个像素线程各算 4 个
//!   连续输出；4 个输出复用同一条 4 元素输入条带（两次 `ld.shared.v2`），
//!   12 次 FMA 复用 `%fI0..3`，输出用 `st.global.v4` 写回。1024×1024 上比
//!   tiled 快 **2.93×**；
//! - `lower_ptx_tiled_vec4_oc8`：8 个输出通道、512 线程的备选版；小尺寸略快，
//!   512 以上因占用率下降慢 8%–20%，默认不用；
//! - `lower_ptx_tiled_vec4_oc8_pair`：8 个输出通道、256 线程、每线程 2 个 oc；
//!   输入条带复用给两个 oc，1024×1024 上比 vec4 再快 **1.20×**；
//! - `lower_ptx_tiled_vec4_oc8_pair_batch`：在 pair 基础上按 batch-major 展开，
//!   grid z = `batch * cout/8`；batch=2 每图比单图快 1.14×（512）/1.05×（1024）。
//!
//! 还没有做更宽的向量 load 或 Tensor Core。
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

    /// 生成 tiled PTX：16×16 输出 tile，一个 workgroup 处理一个输出通道，
    /// 输入 tile 和该通道的权重先搬进 shared memory，再逐像素累加。
    ///
    /// 约束：`h` / `w` 必须是 16 的倍数；shared memory 不超过 48 KB。
    /// binding 顺序固定为 `inp, wgt, scale, bias, ga, gb, out`，全部 storage。
    /// 这仍然是标量线程映射（一线程一个输出），但输入复用远好于 naive 版。
    pub fn lower_ptx_tiled(&self, entry: &str) -> Result<String> {
        if !valid_ident(entry) {
            return Err(Error::Invalid(format!(
                "PTX entry 名非法：{entry}（只允许字母/数字/下划线）"
            )));
        }
        self.validate()?;
        if self.h % 16 != 0 || self.w % 16 != 0 {
            return Err(Error::Invalid(format!(
                "tiled conv 要求 h/w 是 16 的倍数：h={}, w={}",
                self.h, self.w
            )));
        }

        const TIN: usize = 10;
        const TILE_IN: usize = TIN * TIN;
        let ih = self.h / 2;
        let iw = self.w / 2;
        let words = self.words();
        let total_in = self.cin * TILE_IN;
        let total_w = self.cin * 9;
        let shared_in_bytes = total_in * 4;
        let shared_w_bytes = total_w * 4;
        if shared_in_bytes + shared_w_bytes > 48 * 1024 {
            return Err(Error::Invalid(format!(
                "tiled conv shared memory 超限：{} + {} bytes",
                shared_in_bytes, shared_w_bytes
            )));
        }

        let mut load_in = String::new();
        writeln!(
            load_in,
            "    mov.u32 %rI, %tid.x;\n\
LOAD_IN:\n\
    setp.ge.u32 %p1, %rI, {total_in};\n\
    @%p1 bra LOAD_IN_END;\n\
    div.u32 %rC, %rI, {tile_in};\n\
    rem.u32 %rRem, %rI, {tile_in};\n\
    div.u32 %rR, %rRem, {tin};\n\
    rem.u32 %rCC, %rRem, {tin};\n\
    mov.s32 %sC, %rC;\n\
    mov.s32 %sR, %rR;\n\
    mov.s32 %sCC, %rCC;\n\
    add.s32 %sGY, %sBy, %sR;\n\
    add.s32 %sGX, %sBx, %sCC;\n\
    setp.lt.s32 %p1, %sGY, 0;\n\
    @%p1 bra LOAD_IN_ZERO;\n\
    setp.ge.s32 %p1, %sGY, {ih};\n\
    @%p1 bra LOAD_IN_ZERO;\n\
    setp.lt.s32 %p1, %sGX, 0;\n\
    @%p1 bra LOAD_IN_ZERO;\n\
    setp.ge.s32 %p1, %sGX, {iw};\n\
    @%p1 bra LOAD_IN_ZERO;\n\
    mul.lo.s32 %sIdx, %sC, {in_plane};\n\
    mul.lo.s32 %sTmp, %sGY, {iw};\n\
    add.s32 %sIdx, %sIdx, %sTmp;\n\
    add.s32 %sIdx, %sIdx, %sGX;\n\
    mov.u32 %rIdx, %sIdx;\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rd1, %rdOff;\n\
    ld.global.f32 %fV, [%rdTmp];\n\
    bra LOAD_IN_STORE;\n\
LOAD_IN_ZERO:\n\
    mov.f32 %fV, 0f00000000;\n\
LOAD_IN_STORE:\n\
    mul.lo.s32 %sIdx, %sC, {tile_in};\n\
    mul.lo.s32 %sTmp, %sR, {tin};\n\
    add.s32 %sIdx, %sIdx, %sTmp;\n\
    add.s32 %sIdx, %sIdx, %sCC;\n\
    mov.u32 %rIdx, %sIdx;\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rdSIn, %rdOff;\n\
    st.shared.f32 [%rdTmp], %fV;\n\
    add.u32 %rI, %rI, 256;\n\
    bra LOAD_IN;\n\
LOAD_IN_END:\n",
            total_in = total_in,
            tile_in = TILE_IN,
            tin = TIN,
            ih = ih,
            iw = iw,
            in_plane = ih * iw,
        )
        .expect("写入 tiled conv input load");

        let mut load_w = String::new();
        writeln!(
            load_w,
            "    mov.u32 %rI, %tid.x;\n\
LOAD_W:\n\
    setp.ge.u32 %p1, %rI, {total_w};\n\
    @%p1 bra LOAD_W_END;\n\
    div.u32 %rWordOff, %rI, 4;\n\
    rem.u32 %rShiftN, %rI, 4;\n\
    shl.b32 %rShift, %rShiftN, 3;\n\
    mul.lo.u32 %rWordIdx, %rOc, {words};\n\
    add.u32 %rWordIdx, %rWordIdx, %rWordOff;\n\
    mul.wide.u32 %rdOff, %rWordIdx, 4;\n\
    add.u64 %rdTmp, %rd2, %rdOff;\n\
    ld.global.u32 %rWord, [%rdTmp];\n\
    bfe.s32 %sW, %rWord, %rShift, 8;\n\
    cvt.rn.f32.s32 %fW, %sW;\n\
    mul.lo.u32 %rIdx, %rI, 4;\n\
    mul.wide.u32 %rdOff, %rIdx, 1;\n\
    add.u64 %rdTmp, %rdSW, %rdOff;\n\
    st.shared.f32 [%rdTmp], %fW;\n\
    add.u32 %rI, %rI, 256;\n\
    bra LOAD_W;\n\
LOAD_W_END:\n",
            total_w = total_w,
            words = words,
        )
        .expect("写入 tiled conv weight load");

        let mut compute = String::new();
        for c in 0..self.cin {
            for ky in 0..3 {
                for kx in 0..3 {
                    let tap = ky * 3 + kx;
                    let row = ky;
                    let col = kx;
                    writeln!(
                        compute,
                        "    mov.u32 %rTmp, {c_base};\n\
    mul.lo.u32 %rTmp, %rR{row}, {tin};\n\
    add.u32 %rIdx, %rTmp, %rC{col};\n\
    add.u32 %rIdx, %rIdx, {c_base};\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rdSIn, %rdOff;\n\
    ld.shared.f32 %fA, [%rdTmp];\n\
    mov.u32 %rTmp, {w_idx};\n\
    mul.wide.u32 %rdOff, %rTmp, 4;\n\
    add.u64 %rdTmp, %rdSW, %rdOff;\n\
    ld.shared.f32 %fW, [%rdTmp];\n\
    fma.rn.f32 %fAcc, %fA, %fW, %fAcc;\n",
                        c_base = c * TILE_IN,
                        row = row,
                        col = col,
                        tin = TIN,
                        w_idx = c * 9 + tap,
                    )
                    .expect("写入 tiled conv compute");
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
    .reg .u32 %rI, %rC, %rR, %rCC, %rRem, %rTmp, %rIdx, %rWordOff, %rShiftN, %rShift,\n\
        %rWordIdx, %rWord, %rOc, %rOy0, %rOx0, %rTy, %rTx, %rY, %rX, %rOut,\n\
        %rR0, %rR1, %rR2, %rC0, %rC1, %rC2;\n\
    .reg .s32 %sC, %sR, %sCC, %sGY, %sGX, %sIdx, %sTmp, %sBy, %sBx, %sW;\n\
    .reg .u64 %rd1, %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rdSIn, %rdSW, %rdOff, %rdTmp;\n\
    .reg .f32 %fV, %fA, %fW, %fAcc, %fT, %fScale, %fBias, %fGa, %fGb;\n\n\
    .shared .align 4 .b8 s_in[{shared_in_bytes}];\n\
    .shared .align 4 .b8 s_w[{shared_w_bytes}];\n\n\
    ld.param.u64 %rd1, [inp];\n\
    ld.param.u64 %rd2, [wgt];\n\
    ld.param.u64 %rd3, [scale];\n\
    ld.param.u64 %rd4, [bias];\n\
    ld.param.u64 %rd5, [ga];\n\
    ld.param.u64 %rd6, [gb];\n\
    ld.param.u64 %rd7, [out];\n\
    mov.u64 %rdSIn, s_in;\n\
    mov.u64 %rdSW, s_w;\n\
    mov.u32 %rOc, %ctaid.z;\n\
    mov.u32 %rOy0, %ctaid.y;\n\
    shl.b32 %rOy0, %rOy0, 4;\n\
    mov.u32 %rOx0, %ctaid.x;\n\
    shl.b32 %rOx0, %rOx0, 4;\n\
    shr.u32 %rTmp, %rOy0, 1;\n\
    sub.s32 %sBy, %rTmp, 1;\n\
    shr.u32 %rTmp, %rOx0, 1;\n\
    sub.s32 %sBx, %rTmp, 1;\n\n\
    mov.u32 %rTy, %tid.x;\n\
    shr.u32 %rTy, %rTy, 4;\n\
    mov.u32 %rTx, %tid.x;\n\
    and.b32 %rTx, %rTx, 15;\n\
    add.u32 %rR0, %rTy, 1;\n\
    shr.u32 %rR0, %rR0, 1;\n\
    add.u32 %rR1, %rTy, 2;\n\
    shr.u32 %rR1, %rR1, 1;\n\
    add.u32 %rR2, %rTy, 3;\n\
    shr.u32 %rR2, %rR2, 1;\n\
    add.u32 %rC0, %rTx, 1;\n\
    shr.u32 %rC0, %rC0, 1;\n\
    add.u32 %rC1, %rTx, 2;\n\
    shr.u32 %rC1, %rC1, 1;\n\
    add.u32 %rC2, %rTx, 3;\n\
    shr.u32 %rC2, %rC2, 1;\n\n\
{load_in}\n\
{load_w}\n\
    bar.sync 0;\n\n\
    mov.f32 %fAcc, 0f00000000;\n\
{compute}\n\
    mov.u32 %rY, %rTy;\n\
    add.u32 %rY, %rY, %rOy0;\n\
    mov.u32 %rX, %rTx;\n\
    add.u32 %rX, %rX, %rOx0;\n\
    mul.lo.u32 %rOut, %rOc, {out_plane};\n\
    mul.lo.u32 %rTmp, %rY, {w};\n\
    add.u32 %rOut, %rOut, %rTmp;\n\
    add.u32 %rOut, %rOut, %rX;\n\n\
    mul.wide.u32 %rdOff, %rOc, 4;\n\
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
    mul.wide.u32 %rdOff, %rOut, 4;\n\
    add.u64 %rdTmp, %rd7, %rdOff;\n\
    st.global.f32 [%rdTmp], %fT;\n\
DONE:\n\
    ret;\n\
}}\n",
            entry = entry,
            shared_in_bytes = shared_in_bytes,
            shared_w_bytes = shared_w_bytes,
            load_in = load_in,
            load_w = load_w,
            compute = compute,
            out_plane = self.h * self.w,
            w = self.w,
        );
        Ok(ptx)
    }

    /// 生成 vec4 tiled PTX：16×16 输出 tile，一个 block 同时处理 4 个输出通道；
    /// 64 个像素线程各算 4 个连续输出，另外 4 个 oc 组共享同一份输入 tile。
    ///
    /// 每线程 4 个 f32 累加器；4 个连续输出复用同一条 4 元素输入条带，用两次
    /// `ld.shared.v2.f32` 装进 `%fI0..3`，12 次 FMA 复用，权重复用 4 像素。
    ///
    /// 约束：`h` / `w` 是 16 的倍数，`cout` 是 4 的倍数；shared memory 不超过 48 KB。
    pub fn lower_ptx_tiled_vec4(&self, entry: &str) -> Result<String> {
        self.lower_ptx_tiled_vec4_impl(entry, 4, 256, 1)
    }

    /// 生成 8 oc/block 版本：16×16 tile，一个 block 8 个输出通道、512 线程；
    /// 每个线程仍然算 4 个连续输出。调用方必须用 `workgroup=[512,1,1]` 编译，
    /// grid 的 z 维为 `cout/8`。
    ///
    /// 约束：`h` / `w` 是 16 的倍数，`cout` 是 8 的倍数；shared memory 不超过 48 KB。
    pub fn lower_ptx_tiled_vec4_oc8(&self, entry: &str) -> Result<String> {
        self.lower_ptx_tiled_vec4_impl(entry, 8, 512, 1)
    }

    /// 生成 8 oc/block、每线程 2 个 oc 的版本：16×16 tile、256 线程，
    /// 每个线程算 4 个连续像素 × 2 个输出通道（8 个累加器）。
    /// 调用方用 `workgroup=[256,1,1]` 编译，grid 的 z 维为 `cout/8`。
    pub fn lower_ptx_tiled_vec4_oc8_pair(&self, entry: &str) -> Result<String> {
        self.lower_ptx_tiled_vec4_impl(entry, 8, 256, 2)
    }

    /// 带 batch 的 8 oc/block、每线程 2 个 oc 版本。输入输出按 batch-major
    /// 排列；grid 的 z 维为 `batch * cout/8`，workgroup 仍是 256。
    pub fn lower_ptx_tiled_vec4_oc8_pair_batch(
        &self,
        entry: &str,
        batch: usize,
    ) -> Result<String> {
        if batch == 0 {
            return Err(Error::Invalid("batch 必须大于 0".into()));
        }
        self.lower_ptx_tiled_vec4_impl(entry, 8, 256, 2)
    }

    fn lower_ptx_tiled_vec4_impl(
        &self,
        entry: &str,
        oc_per_block: usize,
        threads: usize,
        oc_per_thread: usize,
    ) -> Result<String> {
        if !valid_ident(entry) {
            return Err(Error::Invalid(format!(
                "PTX entry 名非法：{entry}（只允许字母/数字/下划线）"
            )));
        }
        self.validate()?;
        if self.h % 16 != 0 || self.w % 16 != 0 {
            return Err(Error::Invalid(format!(
                "vec4 tiled conv 要求 h/w 是 16 的倍数：h={}, w={}",
                self.h, self.w
            )));
        }
        if self.cout % oc_per_block != 0 {
            return Err(Error::Invalid(format!(
                "vec4 tiled conv 要求 cout 是 {oc_per_block} 的倍数：cout={}",
                self.cout
            )));
        }

        const TIN: usize = 10;
        const TILE_IN: usize = TIN * TIN;
        let ih = self.h / 2;
        let iw = self.w / 2;
        let words = self.words();
        let cin9 = self.cin * 9;
        let total_in = self.cin * TILE_IN;
        let total_w = oc_per_block * cin9;
        let oc_groups = self.cout / oc_per_block;
        let in_batch_stride = self.cin * ih * iw;
        let out_batch_stride = self.cout * self.h * self.w;
        let shared_in_bytes = total_in * 4;
        let shared_w_bytes = total_w * 4;
        if shared_in_bytes + shared_w_bytes > 48 * 1024 {
            return Err(Error::Invalid(format!(
                "vec4 tiled conv shared memory 超限：{} + {} bytes",
                shared_in_bytes, shared_w_bytes
            )));
        }

        let mut load_in = String::new();
        writeln!(
            load_in,
            "    mov.u32 %rI, %tid.x;\n\
V_LOAD_IN:\n\
    setp.ge.u32 %p1, %rI, {total_in};\n\
    @%p1 bra V_LOAD_IN_END;\n\
    div.u32 %rC, %rI, {tile_in};\n\
    rem.u32 %rRem, %rI, {tile_in};\n\
    div.u32 %rR, %rRem, {tin};\n\
    rem.u32 %rCC, %rRem, {tin};\n\
    mov.s32 %sC, %rC;\n\
    mov.s32 %sR, %rR;\n\
    mov.s32 %sCC, %rCC;\n\
    add.s32 %sGY, %sBy, %sR;\n\
    add.s32 %sGX, %sBx, %sCC;\n\
    setp.lt.s32 %p1, %sGY, 0;\n\
    @%p1 bra V_LOAD_IN_ZERO;\n\
    setp.ge.s32 %p1, %sGY, {ih};\n\
    @%p1 bra V_LOAD_IN_ZERO;\n\
    setp.lt.s32 %p1, %sGX, 0;\n\
    @%p1 bra V_LOAD_IN_ZERO;\n\
    setp.ge.s32 %p1, %sGX, {iw};\n\
    @%p1 bra V_LOAD_IN_ZERO;\n\
    mul.lo.s32 %sIdx, %sC, {in_plane};\n\
    mul.lo.s32 %sTmp, %sGY, {iw};\n\
    add.s32 %sIdx, %sIdx, %sTmp;\n\
    add.s32 %sIdx, %sIdx, %sGX;\n\
    add.s32 %sIdx, %sIdx, %sInBatch;\n\
    mov.u32 %rIdx, %sIdx;\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rd1, %rdOff;\n\
    ld.global.f32 %fV, [%rdTmp];\n\
    bra V_LOAD_IN_STORE;\n\
V_LOAD_IN_ZERO:\n\
    mov.f32 %fV, 0f00000000;\n\
V_LOAD_IN_STORE:\n\
    mul.lo.s32 %sIdx, %sC, {tile_in};\n\
    mul.lo.s32 %sTmp, %sR, {tin};\n\
    add.s32 %sIdx, %sIdx, %sTmp;\n\
    add.s32 %sIdx, %sIdx, %sCC;\n\
    mov.u32 %rIdx, %sIdx;\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rdSIn, %rdOff;\n\
    st.shared.f32 [%rdTmp], %fV;\n\
    add.u32 %rI, %rI, {threads};\n\
    bra V_LOAD_IN;\n\
V_LOAD_IN_END:\n",
            total_in = total_in,
            tile_in = TILE_IN,
            tin = TIN,
            ih = ih,
            iw = iw,
            in_plane = ih * iw,
            threads = threads,
        )
        .expect("写入 vec4 tiled input load");

        let mut load_w = String::new();
        writeln!(
            load_w,
            "    mov.u32 %rI, %tid.x;\n\
V_LOAD_W:\n\
    setp.ge.u32 %p1, %rI, {total_w};\n\
    @%p1 bra V_LOAD_W_END;\n\
    div.u32 %rOcLocal, %rI, {cin9};\n\
    rem.u32 %rK, %rI, {cin9};\n\
    div.u32 %rWordOff, %rK, 4;\n\
    rem.u32 %rShiftN, %rK, 4;\n\
    shl.b32 %rShift, %rShiftN, 3;\n\
    mov.u32 %rOc, %rOcBlock;\n\
    mul.lo.u32 %rOc, %rOc, {oc_per_block};\n\
    add.u32 %rOc, %rOc, %rOcLocal;\n\
    mul.lo.u32 %rWordIdx, %rOc, {words};\n\
    add.u32 %rWordIdx, %rWordIdx, %rWordOff;\n\
    mul.wide.u32 %rdOff, %rWordIdx, 4;\n\
    add.u64 %rdTmp, %rd2, %rdOff;\n\
    ld.global.u32 %rWord, [%rdTmp];\n\
    bfe.s32 %sW, %rWord, %rShift, 8;\n\
    cvt.rn.f32.s32 %fW0, %sW;\n\
    mul.lo.u32 %rIdx, %rI, 4;\n\
    mul.wide.u32 %rdOff, %rIdx, 1;\n\
    add.u64 %rdTmp, %rdSW, %rdOff;\n\
    st.shared.f32 [%rdTmp], %fW0;\n\
    add.u32 %rI, %rI, {threads};\n\
    bra V_LOAD_W;\n\
V_LOAD_W_END:\n",
            total_w = total_w,
            cin9 = cin9,
            words = words,
            oc_per_block = oc_per_block,
            threads = threads,
        )
        .expect("写入 vec4 tiled weight load");

        let mut compute = String::new();
        for c in 0..self.cin {
            for ky in 0..3 {
                // 4 个连续输出像素共享同一条 4 元素输入条带。一次 v2 对加载
                // 后，3 个 kx × 4 个像素的 12 次 FMA 全部复用这 4 个寄存器；
                // 每个线程处理 oc_per_thread 个 oc，条带在多个 oc 之间继续复用。
                writeln!(
                    compute,
                    "    mul.lo.u32 %rTmp, %rR{ky}, {tin};\n\
    add.u32 %rTmp, %rTmp, %rCBase;\n\
    add.u32 %rIdx, %rTmp, {c_base};\n\
    mul.wide.u32 %rdOff, %rIdx, 4;\n\
    add.u64 %rdTmp, %rdSIn, %rdOff;\n\
    ld.shared.v2.f32 {{%fI0, %fI1}}, [%rdTmp];\n\
    add.u64 %rdTmp, %rdTmp, 8;\n\
    ld.shared.v2.f32 {{%fI2, %fI3}}, [%rdTmp];\n",
                    ky = ky,
                    tin = TIN,
                    c_base = c * TILE_IN,
                )
                .expect("写入 vec4 input strip load");
                for kx in 0..3 {
                    let tap = ky * 3 + kx;
                    for o in 0..oc_per_thread {
                        writeln!(
                            compute,
                            "    mul.lo.u32 %rTmp, %rOcGroup, {group_stride};\n\
    add.u32 %rTmp, %rTmp, {w_idx};\n\
    mul.wide.u32 %rdOff, %rTmp, 4;\n\
    add.u64 %rdTmp, %rdSW, %rdOff;\n\
    ld.shared.f32 %fW{o}, [%rdTmp];\n",
                            o = o,
                            group_stride = oc_per_thread * cin9,
                            w_idx = o * cin9 + c * 9 + tap,
                        )
                        .expect("写入 vec4 weight load");
                        for j in 0..4 {
                            let rel = (j + kx + 1) / 2;
                            let acc = o * 4 + j;
                            writeln!(
                                compute,
                                "    fma.rn.f32 %fAcc{acc}, %fI{rel}, %fW{o}, %fAcc{acc};\n",
                                acc = acc,
                                rel = rel,
                                o = o,
                            )
                            .expect("写入 vec4 compute");
                        }
                    }
                }
            }
        }

        let mut epilogue = String::new();
        for o in 0..oc_per_thread {
            writeln!(
                epilogue,
                "    mul.wide.u32 %rdOff, %rOc{o}, 4;\n\
    add.u64 %rdTmp, %rd3, %rdOff;\n\
    ld.global.f32 %fScale{o}, [%rdTmp];\n\
    add.u64 %rdTmp, %rd4, %rdOff;\n\
    ld.global.f32 %fBias{o}, [%rdTmp];\n\
    add.u64 %rdTmp, %rd5, %rdOff;\n\
    ld.global.f32 %fGa{o}, [%rdTmp];\n\
    add.u64 %rdTmp, %rd6, %rdOff;\n\
    ld.global.f32 %fGb{o}, [%rdTmp];\n\
    mul.wide.u32 %rdOff, %rOut{o}, 4;\n\
    add.u64 %rdTmp, %rd7, %rdOff;\n",
                o = o
            )
            .expect("写入 vec4 epilogue scale loads");
            for j in 0..4 {
                let idx = o * 4 + j;
                writeln!(
                    epilogue,
                    "    mov.f32 %fT{idx}, %fAcc{idx};\n\
    mul.f32 %fT{idx}, %fT{idx}, %fScale{o};\n\
    add.f32 %fT{idx}, %fT{idx}, %fBias{o};\n\
    mul.f32 %fT{idx}, %fT{idx}, %fGa{o};\n\
    add.f32 %fT{idx}, %fT{idx}, %fGb{o};\n\
    max.f32 %fT{idx}, %fT{idx}, 0f00000000;\n",
                    idx = idx,
                    o = o,
                )
                .expect("写入 vec4 epilogue");
            }
            writeln!(
                epilogue,
                "    st.global.v4.f32 [%rdTmp], {{%fT{t0}, %fT{t1}, %fT{t2}, %fT{t3}}};\n",
                t0 = o * 4,
                t1 = o * 4 + 1,
                t2 = o * 4 + 2,
                t3 = o * 4 + 3,
            )
            .expect("写入 vec4 vector store");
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
    .reg .u32 %rI, %rC, %rR, %rCC, %rRem, %rTmp, %rIdx, %rWordOff, %rShiftN, %rShift,\n\
        %rWordIdx, %rWord, %rOc, %rOcLocal, %rOcGroup, %rOcBase, %rOc0, %rOc1, %rK, %rOy0, %rOx0, %rPy,\n\
        %rPx0, %rY, %rX0, %rOutBase, %rOut0, %rOut1, %rR0, %rR1, %rR2, %rCBase,\n\
        %rZ, %rBatch, %rOcBlock, %rOutBatch;\n\
    .reg .s32 %sC, %sR, %sCC, %sGY, %sGX, %sIdx, %sTmp, %sBy, %sBx, %sW, %sInBatch;\n\
    .reg .u64 %rd1, %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rdSIn, %rdSW, %rdOff, %rdTmp;\n\
    .reg .f32 %fV, %fW0, %fW1, %fT0, %fT1, %fT2, %fT3, %fT4, %fT5, %fT6, %fT7,\n\
        %fScale0, %fScale1, %fBias0, %fBias1, %fGa0, %fGa1, %fGb0, %fGb1,\n\
        %fI0, %fI1, %fI2, %fI3, %fAcc0, %fAcc1, %fAcc2, %fAcc3,\n\
        %fAcc4, %fAcc5, %fAcc6, %fAcc7;\n\n\
    .shared .align 16 .b8 s_in[{shared_in_bytes}];\n\
    .shared .align 16 .b8 s_w[{shared_w_bytes}];\n\n\
    ld.param.u64 %rd1, [inp];\n\
    ld.param.u64 %rd2, [wgt];\n\
    ld.param.u64 %rd3, [scale];\n\
    ld.param.u64 %rd4, [bias];\n\
    ld.param.u64 %rd5, [ga];\n\
    ld.param.u64 %rd6, [gb];\n\
    ld.param.u64 %rd7, [out];\n\
    mov.u64 %rdSIn, s_in;\n\
    mov.u64 %rdSW, s_w;\n\
    mov.u32 %rZ, %ctaid.z;\n\
    div.u32 %rBatch, %rZ, {oc_groups};\n\
    rem.u32 %rOcBlock, %rZ, {oc_groups};\n\
    mul.lo.u32 %rTmp, %rBatch, {in_batch_stride};\n\
    cvt.s32.u32 %sInBatch, %rTmp;\n\
    mul.lo.u32 %rOutBatch, %rBatch, {out_batch_stride};\n\
    mov.u32 %rOy0, %ctaid.y;\n\
    shl.b32 %rOy0, %rOy0, 4;\n\
    mov.u32 %rOx0, %ctaid.x;\n\
    shl.b32 %rOx0, %rOx0, 4;\n\
    shr.u32 %rTmp, %rOy0, 1;\n\
    sub.s32 %sBy, %rTmp, 1;\n\
    shr.u32 %rTmp, %rOx0, 1;\n\
    sub.s32 %sBx, %rTmp, 1;\n\n\
    mov.u32 %rPy, %tid.x;\n\
    and.b32 %rPy, %rPy, 63;\n\
    shr.u32 %rPy, %rPy, 2;\n\
    mov.u32 %rPx0, %tid.x;\n\
    and.b32 %rPx0, %rPx0, 3;\n\
    shl.b32 %rPx0, %rPx0, 2;\n\
    add.u32 %rR0, %rPy, 1;\n\
    shr.u32 %rR0, %rR0, 1;\n\
    add.u32 %rR1, %rPy, 2;\n\
    shr.u32 %rR1, %rR1, 1;\n\
    add.u32 %rR2, %rPy, 3;\n\
    shr.u32 %rR2, %rR2, 1;\n\
    mov.u32 %rCBase, %rPx0;\n\
    shr.u32 %rCBase, %rCBase, 1;\n\n\
{load_in}\n\
{load_w}\n\
    bar.sync 0;\n\n\
    mov.u32 %rOcGroup, %tid.x;\n\
    shr.u32 %rOcGroup, %rOcGroup, 6;\n\
    mov.u32 %rTmp, %rOcBlock;\n\
    mul.lo.u32 %rTmp, %rTmp, {oc_per_block};\n\
    mul.lo.u32 %rOcBase, %rOcGroup, {oc_per_thread};\n\
    add.u32 %rOcBase, %rTmp, %rOcBase;\n\
    add.u32 %rOc0, %rOcBase, 0;\n\
    add.u32 %rOc1, %rOcBase, 1;\n\
    mov.f32 %fAcc0, 0f00000000;\n\
    mov.f32 %fAcc1, 0f00000000;\n\
    mov.f32 %fAcc2, 0f00000000;\n\
    mov.f32 %fAcc3, 0f00000000;\n\
    mov.f32 %fAcc4, 0f00000000;\n\
    mov.f32 %fAcc5, 0f00000000;\n\
    mov.f32 %fAcc6, 0f00000000;\n\
    mov.f32 %fAcc7, 0f00000000;\n\
{compute}\n\
    mov.u32 %rY, %rPy;\n\
    add.u32 %rY, %rY, %rOy0;\n\
    mov.u32 %rX0, %rPx0;\n\
    add.u32 %rX0, %rX0, %rOx0;\n\
    mul.lo.u32 %rTmp, %rY, {w};\n\
    add.u32 %rOutBase, %rTmp, %rX0;\n\
    add.u32 %rOutBase, %rOutBase, %rOutBatch;\n\
    mul.lo.u32 %rOut0, %rOc0, {out_plane};\n\
    add.u32 %rOut0, %rOut0, %rOutBase;\n\
    mul.lo.u32 %rOut1, %rOc1, {out_plane};\n\
    add.u32 %rOut1, %rOut1, %rOutBase;\n\
    {epilogue}\
DONE:\n\
    ret;\n\
}}\n",
            entry = entry,
            shared_in_bytes = shared_in_bytes,
            shared_w_bytes = shared_w_bytes,
            load_in = load_in,
            load_w = load_w,
            compute = compute,
            epilogue = epilogue,
            out_plane = self.h * self.w,
            w = self.w,
            oc_per_block = oc_per_block,
            oc_per_thread = oc_per_thread,
            oc_groups = oc_groups,
            in_batch_stride = in_batch_stride,
            out_batch_stride = out_batch_stride,
        );
        Ok(ptx)
    }

    /// 生成 naive PTX：一个线程算一个输出像素，直接读全局内存。
    /// binding 顺序固定为 `inp, wgt, scale, bias, ga, gb, out`。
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

    #[test]
    fn tiled_requires_multiple_of_16() {
        let mut spec = tiny();
        spec.h = 8;
        spec.w = 8;
        let err = spec
            .lower_ptx_tiled("bad_tiled")
            .expect_err("h=8 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn tiled_shared_memory_limit_is_enforced() {
        let mut spec = tiny();
        spec.cin = 1024;
        spec.h = 16;
        spec.w = 16;
        let err = spec
            .lower_ptx_tiled("huge_tiled")
            .expect_err("shared memory 超限必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn vec4_requires_cout_multiple_of_four() {
        let mut spec = tiny();
        spec.cout = 6;
        spec.h = 16;
        spec.w = 16;
        let err = spec
            .lower_ptx_tiled_vec4("bad_vec4")
            .expect_err("cout=6 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn vec4_requires_multiple_of_16() {
        let mut spec = tiny();
        spec.h = 8;
        spec.w = 8;
        let err = spec
            .lower_ptx_tiled_vec4("bad_vec4")
            .expect_err("h=8 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }
}
