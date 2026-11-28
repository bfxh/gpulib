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

    /// f32 epilogue 版：在线程一输出的 global 版上，把 i32 累加结果转成
    /// `y = max(acc * scale[row] + bias[row], 0)`。binding 顺序为
    /// `wpos, wneg, xpos, xneg, params, scale, bias, y`，输出 buffer 是 f32。
    ///
    /// `scale` / `bias` 各是长度为 m 的 f32 数组；workgroup 和 grid 与
    /// `lower_ptx` 相同。
    pub fn lower_ptx_epilogue(&self, entry: &str) -> Result<String> {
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
    .param .u64 scale,
    .param .u64 bias,
    .param .u64 y
)
{{
    .reg .u32 %r<18>;
    .reg .u64 %rd<12>;
    .reg .pred %p<5>;
    .reg .s32 %s<8>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1, [wpos];
    ld.param.u64 %rd2, [wneg];
    ld.param.u64 %rd3, [xpos];
    ld.param.u64 %rd4, [xneg];
    ld.param.u64 %rd5, [params];
    ld.param.u64 %rd6, [scale];
    ld.param.u64 %rd7, [bias];
    ld.param.u64 %rd8, [y];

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

    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.f32 %f1, [%rd10];
    add.u64 %rd10, %rd7, %rd9;
    ld.global.f32 %f2, [%rd10];

    mov.u64 %rd11, %rd8;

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
    cvt.u64.u32 %rd10, %r7;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd11, %rd9;

    cvt.rn.f32.s32 %f3, %s1;
    mul.f32 %f4, %f3, %f1;
    add.f32 %f4, %f4, %f2;
    max.f32 %f4, %f4, 0f00000000;
    st.global.f32 [%rd10], %f4;

L_done:
    ret;
}}
"#
        ))
    }

    /// shared-memory tile 版：block 仍覆盖 16×16 输出，按 32 个 word（1024 trit）
    /// 分块。W 的 16 行和 X 的 16 列先协作搬进 shared，再在块内算，减少每线程
    /// 对 W/X 的全局读。shared 布局行跨度 33 word，避免 X 列线程落在同一 bank。
    ///
    /// 要求 `k % 1024 == 0`（每个 chunk 恰好 32 word）；entry 的 binding 顺序
    /// 与 `lower_ptx` 相同。workgroup `[16,16,1]`，grid 也相同。
    pub fn lower_ptx_shared(&self, entry: &str) -> Result<String> {
        self.validate()?;
        if self.k % 1024 != 0 {
            return Err(Error::Invalid(format!(
                "shared GEMM 要求 k 是 1024 的倍数：{}",
                self.k
            )));
        }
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
    .reg .u32 %r<32>;
    .reg .u64 %rd<25>;
    .reg .pred %p<8>;
    .reg .s32 %s<8>;
    .shared .align 16 .b8 s[8448];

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
    mov.u32 %r6, %ctaid.y;
    shl.b32 %r7, %r6, 4;
    mov.u32 %r8, %tid.x;
    mov.u32 %r9, %tid.y;

    add.u32 %r10, %r7, %r9;
    add.u32 %r11, %r5, %r8;
    shl.b32 %r12, %r9, 4;
    add.u32 %r13, %r12, %r8;

    shr.u32 %r14, %r3, 5;
    mov.u32 %r15, 0;
    mov.s32 %s1, 0;

L_chunk:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra L_store;
    mov.u32 %r16, 0;

L_load:
    shl.b32 %r17, %r16, 8;
    add.u32 %r18, %r13, %r17;
    shr.u32 %r19, %r18, 5;
    and.b32 %r20, %r18, 31;

    add.u32 %r21, %r7, %r19;
    add.u32 %r22, %r5, %r19;
    shl.b32 %r23, %r15, 5;
    add.u32 %r24, %r23, %r20;

    setp.lt.u32 %p2, %r21, %r1;
    setp.lt.u32 %p3, %r22, %r2;

    mov.u32 %r25, 0;
    mov.u32 %r26, 0;
    mov.u32 %r27, 0;
    mov.u32 %r28, 0;

    mul.wide.u32 %rd7, %r21, %r3;
    cvt.u64.u32 %rd8, %r24;
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd9, %rd1, %rd7;
    @%p2 ld.global.u32 %r25, [%rd9];
    add.u64 %rd9, %rd2, %rd7;
    @%p2 ld.global.u32 %r26, [%rd9];

    mul.wide.u32 %rd10, %r22, %r3;
    add.u64 %rd10, %rd10, %rd8;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd9, %rd3, %rd10;
    @%p3 ld.global.u32 %r27, [%rd9];
    add.u64 %rd9, %rd4, %rd10;
    @%p3 ld.global.u32 %r28, [%rd9];

    mul.lo.u32 %r29, %r19, 33;
    add.u32 %r29, %r29, %r20;
    mul.wide.u32 %rd11, %r29, 4;
    mov.u64 %rd12, s;
    add.u64 %rd13, %rd12, %rd11;
    st.shared.u32 [%rd13], %r25;
    add.u64 %rd13, %rd13, 2112;
    st.shared.u32 [%rd13], %r26;
    add.u64 %rd13, %rd13, 2112;
    st.shared.u32 [%rd13], %r27;
    add.u64 %rd13, %rd13, 2112;
    st.shared.u32 [%rd13], %r28;

    add.u32 %r16, %r16, 1;
    setp.lt.u32 %p4, %r16, 2;
    @%p4 bra L_load;

    bar.sync 0;

    mul.lo.u32 %r30, %r9, 33;
    mul.lo.u32 %r31, %r8, 33;
    mul.wide.u32 %rd14, %r30, 4;
    mul.wide.u32 %rd18, %r31, 4;
    add.u64 %rd16, %rd12, %rd14;
    add.u64 %rd17, %rd16, 2112;
    add.u64 %rd19, %rd12, %rd18;
    add.u64 %rd19, %rd19, 4224;
    add.u64 %rd20, %rd19, 2112;

    mov.u32 %r25, 0;

L_compute:
    setp.ge.u32 %p5, %r25, 32;
    @%p5 bra L_compute_end;
    mul.wide.u32 %rd21, %r25, 4;
    add.u64 %rd22, %rd16, %rd21;
    ld.shared.u32 %r26, [%rd22];
    add.u64 %rd22, %rd17, %rd21;
    ld.shared.u32 %r27, [%rd22];
    add.u64 %rd22, %rd19, %rd21;
    ld.shared.u32 %r28, [%rd22];
    add.u64 %rd22, %rd20, %rd21;
    ld.shared.u32 %r29, [%rd22];

    and.b32 %r17, %r26, %r28;
    popc.b32 %s2, %r17;
    and.b32 %r17, %r27, %r29;
    popc.b32 %s3, %r17;
    and.b32 %r17, %r26, %r29;
    popc.b32 %s4, %r17;
    and.b32 %r17, %r27, %r28;
    popc.b32 %s5, %r17;

    add.s32 %s1, %s1, %s2;
    add.s32 %s1, %s1, %s3;
    sub.s32 %s1, %s1, %s4;
    sub.s32 %s1, %s1, %s5;

    add.u32 %r25, %r25, 1;
    bra L_compute;

L_compute_end:
    bar.sync 0;
    add.u32 %r15, %r15, 1;
    bra L_chunk;

L_store:
    setp.ge.u32 %p6, %r10, %r1;
    setp.ge.u32 %p7, %r11, %r2;
    @%p6 bra L_done;
    @%p7 bra L_done;
    mul.wide.u32 %rd23, %r10, %r2;
    cvt.u64.u32 %rd24, %r11;
    add.u64 %rd23, %rd23, %rd24;
    shl.b64 %rd23, %rd23, 2;
    add.u64 %rd24, %rd6, %rd23;
    st.global.u32 [%rd24], %s1;

L_done:
    ret;
}}
"#
        ))
    }

    /// shared tile + f32 epilogue：与 `lower_ptx_shared` 相同的 K 分块和
    /// 16×16 block，但末尾输出 `max(acc * scale[row] + bias[row], 0)`。
    /// binding 顺序 `wpos, wneg, xpos, xneg, params, scale, bias, y`；
    /// 要求 `k % 1024 == 0`，输出 buffer 为 f32。
    pub fn lower_ptx_shared_epilogue(&self, entry: &str) -> Result<String> {
        self.validate()?;
        if self.k % 1024 != 0 {
            return Err(Error::Invalid(format!(
                "shared GEMM 要求 k 是 1024 的倍数：{}",
                self.k
            )));
        }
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
    .param .u64 scale,
    .param .u64 bias,
    .param .u64 y
)
{{
    .reg .u32 %r<32>;
    .reg .u64 %rd<29>;
    .reg .pred %p<8>;
    .reg .s32 %s<8>;
    .reg .f32 %f<5>;
    .shared .align 16 .b8 s[8448];

    ld.param.u64 %rd1, [wpos];
    ld.param.u64 %rd2, [wneg];
    ld.param.u64 %rd3, [xpos];
    ld.param.u64 %rd4, [xneg];
    ld.param.u64 %rd5, [params];
    ld.param.u64 %rd6, [scale];
    ld.param.u64 %rd7, [bias];
    ld.param.u64 %rd8, [y];

    mov.u64 %rd24, %rd6;
    mov.u64 %rd25, %rd7;
    mov.u64 %rd26, %rd8;

    ld.global.u32 %r1, [%rd5];
    ld.global.u32 %r2, [%rd5+4];
    ld.global.u32 %r3, [%rd5+8];

    mov.u32 %r4, %ctaid.x;
    shl.b32 %r5, %r4, 4;
    mov.u32 %r6, %ctaid.y;
    shl.b32 %r7, %r6, 4;
    mov.u32 %r8, %tid.x;
    mov.u32 %r9, %tid.y;

    add.u32 %r10, %r7, %r9;
    add.u32 %r11, %r5, %r8;
    shl.b32 %r12, %r9, 4;
    add.u32 %r13, %r12, %r8;

    shr.u32 %r14, %r3, 5;
    mov.u32 %r15, 0;
    mov.s32 %s1, 0;

L_chunk:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra L_store;
    mov.u32 %r16, 0;

L_load:
    shl.b32 %r17, %r16, 8;
    add.u32 %r18, %r13, %r17;
    shr.u32 %r19, %r18, 5;
    and.b32 %r20, %r18, 31;

    add.u32 %r21, %r7, %r19;
    add.u32 %r22, %r5, %r19;
    shl.b32 %r23, %r15, 5;
    add.u32 %r24, %r23, %r20;

    setp.lt.u32 %p2, %r21, %r1;
    setp.lt.u32 %p3, %r22, %r2;

    mov.u32 %r25, 0;
    mov.u32 %r26, 0;
    mov.u32 %r27, 0;
    mov.u32 %r28, 0;

    mul.wide.u32 %rd7, %r21, %r3;
    cvt.u64.u32 %rd8, %r24;
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd9, %rd1, %rd7;
    @%p2 ld.global.u32 %r25, [%rd9];
    add.u64 %rd9, %rd2, %rd7;
    @%p2 ld.global.u32 %r26, [%rd9];

    mul.wide.u32 %rd10, %r22, %r3;
    add.u64 %rd10, %rd10, %rd8;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd9, %rd3, %rd10;
    @%p3 ld.global.u32 %r27, [%rd9];
    add.u64 %rd9, %rd4, %rd10;
    @%p3 ld.global.u32 %r28, [%rd9];

    mul.lo.u32 %r29, %r19, 33;
    add.u32 %r29, %r29, %r20;
    mul.wide.u32 %rd11, %r29, 4;
    mov.u64 %rd12, s;
    add.u64 %rd13, %rd12, %rd11;
    st.shared.u32 [%rd13], %r25;
    add.u64 %rd13, %rd13, 2112;
    st.shared.u32 [%rd13], %r26;
    add.u64 %rd13, %rd13, 2112;
    st.shared.u32 [%rd13], %r27;
    add.u64 %rd13, %rd13, 2112;
    st.shared.u32 [%rd13], %r28;

    add.u32 %r16, %r16, 1;
    setp.lt.u32 %p4, %r16, 2;
    @%p4 bra L_load;

    bar.sync 0;

    mul.lo.u32 %r30, %r9, 33;
    mul.lo.u32 %r31, %r8, 33;
    mul.wide.u32 %rd14, %r30, 4;
    mul.wide.u32 %rd18, %r31, 4;
    add.u64 %rd16, %rd12, %rd14;
    add.u64 %rd17, %rd16, 2112;
    add.u64 %rd19, %rd12, %rd18;
    add.u64 %rd19, %rd19, 4224;
    add.u64 %rd20, %rd19, 2112;

    mov.u32 %r25, 0;

L_compute:
    setp.ge.u32 %p5, %r25, 32;
    @%p5 bra L_compute_end;
    mul.wide.u32 %rd21, %r25, 4;
    add.u64 %rd22, %rd16, %rd21;
    ld.shared.u32 %r26, [%rd22];
    add.u64 %rd22, %rd17, %rd21;
    ld.shared.u32 %r27, [%rd22];
    add.u64 %rd22, %rd19, %rd21;
    ld.shared.u32 %r28, [%rd22];
    add.u64 %rd22, %rd20, %rd21;
    ld.shared.u32 %r29, [%rd22];

    and.b32 %r17, %r26, %r28;
    popc.b32 %s2, %r17;
    and.b32 %r17, %r27, %r29;
    popc.b32 %s3, %r17;
    and.b32 %r17, %r26, %r29;
    popc.b32 %s4, %r17;
    and.b32 %r17, %r27, %r28;
    popc.b32 %s5, %r17;

    add.s32 %s1, %s1, %s2;
    add.s32 %s1, %s1, %s3;
    sub.s32 %s1, %s1, %s4;
    sub.s32 %s1, %s1, %s5;

    add.u32 %r25, %r25, 1;
    bra L_compute;

L_compute_end:
    bar.sync 0;
    add.u32 %r15, %r15, 1;
    bra L_chunk;

L_store:
    setp.ge.u32 %p6, %r10, %r1;
    setp.ge.u32 %p7, %r11, %r2;
    @%p6 bra L_done;
    @%p7 bra L_done;

    mul.wide.u32 %rd27, %r10, 4;
    add.u64 %rd28, %rd24, %rd27;
    ld.global.f32 %f1, [%rd28];
    add.u64 %rd28, %rd25, %rd27;
    ld.global.f32 %f2, [%rd28];

    mul.wide.u32 %rd27, %r10, %r2;
    cvt.u64.u32 %rd28, %r11;
    add.u64 %rd27, %rd27, %rd28;
    shl.b64 %rd27, %rd27, 2;
    add.u64 %rd28, %rd26, %rd27;

    cvt.rn.f32.s32 %f3, %s1;
    mul.f32 %f4, %f3, %f1;
    add.f32 %f4, %f4, %f2;
    max.f32 %f4, %f4, 0f00000000;
    st.global.f32 [%rd28], %f4;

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
        assert!(TritGemmSpec { m: 1, n: 1, k: 64 }
            .lower_ptx_shared("trit_gemm_shared")
            .is_err());
        assert!(TritGemmSpec { m: 1, n: 1, k: 1024 }
            .lower_ptx_shared("trit_gemm_shared")
            .is_ok());
    }

    #[test]
    fn params_and_groups() {
        let spec = TritGemmSpec { m: 33, n: 27, k: 128 };
        assert_eq!(spec.words(), 4);
        assert_eq!(spec.params(), [33, 27, 4]);
        assert_eq!(spec.groups(), [2, 3, 1]);
    }
}
