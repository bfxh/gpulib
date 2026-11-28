# 内存复用分析与三进制编译器路线

> 2026-11-17 · 对应 P3（cuVein 思路）· 目标：找出 gpulib 现阶段还能挖的复用点，
> 并把它作为「自研三进制编译器」的第一个可落地分析模块。

## 一、为什么要做这件事

cuVein（arXiv:2611.14741）的核心洞察是：优化 GPU 数据搬运，关键不是「哪条指令访问了什么」，
而是**谁和谁复用了同一份数据、复用发生在哪个执行范围**。它定义了 Topological Distance
（thread / warp / block / grid）并报告：

> optimizations guided by PCDepGraph eliminate up to 90.18% of memory instructions
> and yield up to 2.84x kernel speedup

gpulib 现在有 28 对 kernel，块级复用做得参差不齐——这正是可以系统化补齐的地方。

## 二、现状拆解（复用范围 × 各 kernel）

| kernel | thread 内复用 | warp 内复用 | block 内复用 | grid 级复用 |
|---|---|---|---|---|
| `conv_tiled` | 16 个 vec4 累加器 | 隐式（同一 warp 读同 tile） | **有**：10×10 输入 tile 搬入 7.5 KB workgroup 内存 | 无（各 workgroup 独立） |
| `fc` | 4 行共用一条 z | **无**（线程各读全局 z） | **无**（零 workgroup 内存） | 无 |
| `swd_sort` | 8 个元素/线程 | **无**（双调排序靠 `workgroupBarrier`） | 有：2×2048 f32 = 16 KB k/v | 无 |
| `swd_diff` | 8 个元素累加 | **无** | 弱：1 KB 归约缓冲 | 无 |
| `vector_add` | — | 无 | 无（纯流式，无需复用） | 无 |
| `int8_dot` / `bit_hamming` | — | 无 | 无（流式归约） | 无 |

**结论**：`conv_tiled` 是唯一做过块级复用的；`fc` 完全缺失；`swd_sort` 有块级但缺 warp 级。

## 三、优化清单（按「收益 / 成本」排序）

### 1. `swd_sort` 用 warp 内 shuffle 替代 workgroupBarrier（收益最大）

当前双调排序每轮 `cs()` 之后都 `workgroupBarrier()`——2048 元素、11 轮 × 11 步，
**约 121 次全 workgroup 同步**。而双调排序的 stride < 32 时，交换对完全落在同一 warp 内，
可以用 `subgroupShuffleXor` 完成，无需 barrier。

预期：barrier 次数从 ~121 降到 ~11（只有 stride ≥ 32 时才需要 workgroup 同步），
对排序密集负载是数量级改善。

**前提**：`VK_KHR_shader_subgroup_shuffle`（或基础 `subgroupBallot`/`subgroupShuffle`）。
naga 对 subgroup 的支持需要单独确认。

### 2. `fc` 的 z 搬进 workgroup（结构缺失，但当前收益有限）

`fc` 的算法是 `out[b][r] = Σ_k z[b][k] · trit(r,k) · scale[r] + bias[r]`。
z 的一行（`cols` 个 f32）被同一 workgroup 内所有处理该 batch 的线程重复读取。

**但有两个约束**：
- 当前一维 dispatch（`[(batch*per).div_ceil(128), 1, 1]`）让一个 workgroup 跨多个 batch，
  z 不再共享 → 必须先改成 `[per.div_ceil(128), batch, 1]`。
- `cols=96` 时 z 一行只有 384 字节，会全部命中 L1，shared 优化收益接近零；
  **只有 `cols` 大到超出 L1（约 128 KB / SM）时才值得**。

**结论**：结构上该补，但要在 `cols ≥ 4096` 的场景才测得出收益。优先级低于第 1 项。

### 3. `swd_diff` 的归约改用树形 reduce（**已实现**）

原实现：256 线程各算 8 个元素 → 写 `red[256]` → barrier → 线程 0 串行加 256 个。
现改为树形归约（8 步，每步一半线程并行），纯 workgroup 内存。

读数（rows=512, nproj=64，3 次采样）：

| 指标 | 优化前 | 优化后 |
|---|---|---|
| GPU 三段 kernel | 1.47~1.54 ms | **1.28~1.46 ms**（约 −10%） |
| loss 相对误差 | 3.634e-6 | **3.431e-6**（树形累积更准） |
| 排序值 / 索引 | DIFF = 0 | DIFF = 0 |

原本想用 `subgroupShuffleXor`（更彻底），但 naga 29 把 `enable subgroups;` 标为
`Unimplemented`（`enable_extension.rs:150`），`subgroupShuffleXor` 的映射只是 IR 层残留，
WGSL 前端不放行。所以走纯 workgroup 内存的树形归约。

### 4. `conv_tiled` 的 tile 尺寸调优（需实测）

当前 10×10 输入 tile（行宽补到 12），7.5 KB。可试 16×16 tile（16×18 f32 = 4.6 KB 每通道，
但需要更大 workgroup 内存）。**必须实测**，不能凭推理。

## 四、自研三进制编译器路线（回应「脱离 NVIDIA 但支持 NVIDIA」）

你提的目标是三件事叠在一起：**三进制原生**、**跨厂商**、**比 NVIDIA 更强**。
现有工具链下这三件事的冲突点和破解方式如下。

### 4.1 现状与瓶颈

| 环节 | 现在 | 瓶颈 |
|---|---|---|
| kernel 语言 | WGSL + naga | naga 的 experimental 特性（cooperative matrix）不完整，且只覆盖 16×16 一种形状 |
| 三进制表达 | 手工打包 pos/neg 位平面 | 每次写新 kernel 都要手写 popc 循环，没有类型系统支撑 |
| 跨厂商 | Vulkan compute（通用） | 可达但性能受限于「没有 Tensor Core 抽象」 |
| 性能上限 | conv 6777 GFLOPS（FP32 30.8%） | 没走张量核；而三进制理论上不需要浮点 |

### 4.2 三层设计

**L1 · 三进制核心 IR（厂商无关）**

```
trit 张量 = { pos: bitplane, neg: bitplane, scale: f32 }
运算：
  trit_dot(a, b) -> i32      // popc(a.pos & b.pos) - popc(a.pos & b.neg) - ...
  trit_gemm(A, B) -> acc     // 核心：批量 trit_dot，可映射到任何后端
  ternarize(x) -> trit       // 量化
```

关键点：**三进制的算术强度天生适合位运算**——`trit_gemm` 在 CUDA 上走 `dp4a`/`lop3`，
在 Vulkan 上走 `bitCount()`，在 Metal 上走 `popcount`。三者是同一个 IR 的三种降级，
不需要「模拟」Tensor Core。

**L2 · 复用分析中端（本次 P3 的产出）**

这是编译器真正该自动做的事，对应 cuVein 的 Topological Distance：

1. 静态分析每个 tile 的访问模式，标出 `thread/warp/block` 三种复用范围
2. 复用范围 = thread → 寄存器累积
3. 复用范围 = warp → `subgroupShuffle`（无需 barrier）
4. 复用范围 = block → workgroup 内存 + barrier
5. 复用范围 = grid → 只能靠缓存（或改算法）

**这一层是「比 NVIDIA 更强」的关键**：NVIDIA 的编译器（nvcc/ptxas）是针对自家 SM 手工调优的；
一个能做**精确复用范围标注**的跨厂商编译器，可以在 AMD/Intel/Apple 上做出「接近手调」的代码，
而这正是 cuVein 证明可达 2.84× 的那个方向。

**L3 · 多后端代码生成**

| 后端 | 三进制指令 | 状态 |
|---|---|---|
| Vulkan compute | `bitCount` + 位平面 | **现在可用**（gpulib 已验证 4 条数据路径） |
| CUDA | `dp4a` / `lop3` / `popc` | 需要新写后端，但参考 driftnet 的 `dp4a.rs` |
| Metal | `popcount` | 骨架已就位 |
| ROCm/HIP | `__popc` | 与 CUDA 同源 |

### 4.3 为什么三进制可能真的「更强」

浮点 Tensor Core 的瓶颈是**数据搬运**（HBM 带宽），不是算力。三进制的优势：

1. **1.58 bit/权重**（三值理论熵）vs fp16 的 16 bit → **带宽需求降 10×**
2. 乘法退化为位运算 → 不需要 Tensor Core，普通 ALU 就能跑满
3. `popc` 的吞吐在整数管线，与浮点管线**可以并行**（异构执行）

但要注意一条：**三进制的前提是精度可接受**。你的项目（trit-wspace / driftnet / qat）
已经在做这件事，所以这不是假设而是既定前提。

### 4.4 最小可行路径（建议顺序）

1. **把 P3 的复用分析做成工具**：输入 WGSL、输出「每个 load 的复用范围 + 建议」
2. **用它在 `swd_sort` 上验证**（第 1 项优化，收益最大、可量化）
3. **把三进制 IR 抽出来**：`trit_dot` / `trit_gemm` 作为一等公民，而非手写位平面
4. **先只做 Vulkan 后端**（现有 63 项测试就是回归网），CUDA 后端等 Vulkan 稳定后再加

## 五、参考论文

| 论文 | 可借鉴点 |
|---|---|
| cuVein / PCDepGraph（arXiv:2611.14741） | 复用范围标注（thread/warp/block/grid），本项目 P3 的直接依据 |
| MegaOps（arXiv:2611.16248） | tile 级依赖同步，不需要融合 kernel 也能去掉 barrier |
| SubGPU Pipelining（arXiv:2611.14904） | SM 分区流水的收益边界（依赖 CUDA Green Contexts，跨厂商无对应物） |
| Vulkan `VK_KHR_cooperative_matrix` 提案 | 张量核抽象；本机 15 种组合已探测，但 naga 只支持 16×16 |
| Fused-Softmax（arXiv:2611.09225） | 量化 attention 的融合模式，可作为三进制 IR 的算子模板 |
