# Cooperative Matrix（张量核）能力与计划

> 探测日期：2026-11-17 · 设备：RTX 4060 Ti · 驱动 616.92 · `ash 0.38`（Vulkan 1.3.281）
> 探测命令：`cargo run --release -p gpulib-vulkan --example coopmat_probe`

## 为什么做这个

`conv_tiled` 大尺寸只有 **6777 GFLOPS = FP32 峰值 30.8%**，因为全程走 FP32 CUDA core。
Vulkan 通过 `VK_KHR_cooperative_matrix` 把 Tensor Core 暴露出来——官方提案说得很直接：

> Modern GPU HW can take advantage of cross-invocation communication channels or other
> hardware facilities to implement matrix multiplication operations more efficiently but
> there is currently no suitable standard SPIR-V/API mechanism to expose these features.

## 设备实际支持（探测结果）

驱动报告 `VK_KHR_cooperative_matrix` rev 2、`VK_NV_cooperative_matrix` rev 1、
`VK_NV_cooperative_matrix2` rev 1。枚举出 **15 种组合**：

| 类型组合 | 形状（M×N×K） | 数量 |
|---|---|---:|
| f16 × f16 → f16 | 16×16×16、16×8×16、16×8×8 | 3 |
| **f16 × f16 → f32** | 16×16×16、16×8×16、16×8×8 | 3 |
| **fp8_e4m3 × fp8_e4m3 → f16** | 16×16×32 | 1 |
| **fp8_e4m3 × fp8_e4m3 → f32** | 16×16×32 | 1 |
| **fp8_e5m2 × fp8_e5m2 → f16** | 16×16×32 | 1 |
| **fp8_e5m2 × fp8_e5m2 → f32** | 16×16×32 | 1 |
| **i8 × i8 → i32** | 16×16×32、16×8×32 | 2 |
| **u8 × u8 → u32** | 16×16×32、16×8×32 | 2 |
| NV 低精度（疑似 FP6/FP4，raw `1000141000`） | 16×16×16 | 1 |
| f32 × f32 | — | **0** |

形状分布：`16×8×8`(2)、`16×8×16`(2)、`16×8×32`(2)、`16×16×16`(3)、`16×16×32`(6)。
全部 `scope = subgroup`（warp 内协同，不是 workgroup 级）。

## 三条关键结论

1. **没有 f32×f32 路径**。`conv_tiled` 当前是 f32 输入，必须先把激活转成 f16/fp8/int8
   才能用张量核——这决定了改造方向是「量化 + 张量核」而不是「原样换指令」。
2. **i8/u8 的 K=32，是 f16（K=16）的两倍**。对已经走 int8 量化权重的路径（`conv_tiled`
   的 `unpack4x8snorm`），int8 cooperative matrix 比 fp16 更合适：既省带宽又省指令。
3. **FP8 也可用**（E4M3/E5M2，K=32），但 `ash 0.38` 没定义对应常量，需按 raw 值
   （`1000491002` / `1000491003`）传递；且 `VK_EXT_shader_float8` 的支持面比 fp16 窄，
   需要运行时查询后回退。

## 对 `conv_tiled` 的预期

| 路径 | 当前 | 张量核方案 |
|---|---|---|
| FP32 CUDA core | 6777 GFLOPS（峰值 30.8%） | — |
| f16 cooperative matrix | — | 理论可达 fp16 峰值较高比例（K=16，需 tile 到 16×16） |
| **int8 cooperative matrix** | — | K=32 + 与现有量化权重天然契合，预期收益最大 |

## 后续步骤

1. **能力探测**（本次完成）：`cooperative_matrix_properties()` + `coopmat_probe` 示例
2. 写 `matmul_cm` kernel：用 `OpCooperativeMatrixMulAdd`，对照 CPU 参考验证（复用现有 63 项测试框架）
3. 接进 `conv_tiled` 内层循环：把 im2col 视图映射成 f16/int8 矩阵乘
4. 回归 `conv_tiled_various_shapes` 与 `bench_conv`，确认读数提升

## API

```rust
let props = dev.cooperative_matrix_properties()?;  // Vec<CoopMatProps>，空 = 不支持
for p in &props {
    println!("{}", p.summary());  // 16x16x32 a=i8 b=i8 c=i32 r=i32 subgroup
}
```

`CoopMatProps` 字段：`m` / `n` / `k`、`a_type` / `b_type` / `c_type` / `result_type`
（已映射为 `f16` / `fp8_e4m3` / `i8` 等短名）、`saturating_accumulation`、`scope`。
