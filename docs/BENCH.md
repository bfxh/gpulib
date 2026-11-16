# 性能基线

> 全部读数：RTX 4060 Ti（FP32 峰值约 22 TFLOPS，显存带宽 288 GB/s，PCIe 负载时 Gen4 x4）。

## 激活驻留（2026-11-17）——三层 conv 链 -33.7%

回读占完整流程 70.9% 是 BENCH 里最大的未解瓶颈。`download_f16`/`download_q8` 都是
「少传」，这一项是「不传」：中间激活直接留在显存交给下一层，整条链只有一次上传 + 一次回读。

三层 `conv_tiled`（2x 上采样融合，尺寸 64→128→256，cin=cout=64，batch=1）：

| 路径 | 耗时 | 传输量 |
|---|---:|---:|
| 全显存（中间不回读） | **10.15~12.17 ms** | **17.0 MB**（输入 + 输出） |
| 逐层 round-trip | 15.22~16.18 ms | 27.5 MB（多出中间层来回 10.5 MB） |

**省 24.8%~33.7% 耗时**（每次运行内部 5 次取最优，此处是三次运行之间的波动区间）、
**38.1% 传输**。层数越多、中间激活越大差距越大（上采样网络尤其）。
不需要 API 改动——`dispatch` 只累积命令，中间 buffer 直接作为下一层的输入 binding 即可；
`sync` 放在整条链之后，fence 也从 3 次压成 1 次。

**正确性**：两条路径输出 4194304 个 f32 **逐位相同**。同 kernel、同输入，唯一差别是
中间结果有没有绕一圈 CPU；f32 上传/回读无损，所以位相等是强判据。

## fp16 回读（2026-11-17）——64 MB 回读 37.96 → 14.56 ms（−61.6%）

`pack2x16float` 在 GPU 内把 2 个 f32 压成 1 个 u32（**不需要 `VK_KHR_16bit_storage`**），
回读量减半；CPU 侧手写解包（`f16_to_f32`——`core::f16` 至今仍是 unstable）。

| 规模 | f32 全量 | fp16 回读 | 耗时 |
|---|---:|---:|---:|
| 4 MB | 2.65~2.85 ms | 1.67~2.40 ms | −9%~−41%（规模小、调度噪声占比高，仅供参考） |
| 16 MB | 9.22 ms | 5.76 ms | −37.5% |
| 64 MB | 37.96 ms | **14.56 ms** | **−61.6%** |

**诊断链（第一版只做到 −21.9%）**

第一版复用 `download()`（PCIe copy → 多线程 memcpy 到 `Vec<u8>`）再逐元素解包，
64 MB 只从 37.96 降到 29.84 ms。拆开是两段成本：

| 环节 | 成本 | 能否省 |
|---|---:|---|
| CPU 解包 16M 元素 | ~10 ms | 不能（纯主机；实测 while 版与无循环乘法版同速：10.04 vs 10.15 ms） |
| 中转 memcpy 32 MB | ~10.7 ms | **能** |

于是把 `download` 里的「拷到 staging」抽成 `with_staging(闭包)`，`download_f16` 直接在
staging 上 4 线程解包——省掉中转 memcpy，64 MB 从 29.84 → **14.56 ms**。

**精度**：ε = 0.63（容差 `|x|·4.9e-4 + 6e-8`），覆盖 ±0、次正规、fp16 上界 65504；
超出量程（如 70000）变 `+Inf`——fp16 的固有限制，int8 路径可用 scale 覆盖全量程。

| 路径 | 回读量 | 精度 | 需要标定 |
|---|---|---|---|
| `download_f32` | 100% | 无损 | — |
| **`download_f16`** | **50%** | 相对误差 4.9e-4 | 否 |
| `download_q8` | 25% | 相对误差 ~1/127 | 需要 scale |

## 减少传输量：int8 量化（2026-11-17）——回读 -87%

回读仍占完整流程 70.9%（67 MB f32）。把输出量化到 int8，回读量压到 1/4。

**方案**：conv 的 f32 输出留在显存 → 量化 kernel（GPU 内）→ 只回读 int8。
中间结果不来回搬，传输量只算 int8。

**读数**（16777216 个元素 = 67.1 MB f32 / 16.8 MB int8）

| 项 | f32 | int8 | 减少 |
|---|---:|---:|---:|
| 回读 | 40.11 ms | **5.20 ms** | **87.0%** |
| 数据量 | 67.1 MB | 16.8 MB | 75% |

87% 高于纯数据量的 75%：int8 回读还避开了部分分页/TLB 开销。

**正确性**：反量化最大误差 5.0001e-3 ≤ scale/2 = 5.0000e-3（半个量化步长内）。
量化 kernel `kernels/quantize_q8.wgsl`：`q = clamp(round(x/scale), -127, 127)`，
4 个 int8 打包进一个 u32。

## upload_q8（负结果，2026-11-17）

`upload_q8` 与 `download_q8` 对称：int8 上传 + GPU 反量化，传输量 1/4。

| 数据量 | 直接上传 f32 | upload_q8 | 变化 |
|---|---:|---:|---:|
| 4 MB | 0.97 ms | 1.60 ms | **+64.8%** |
| 64 MB | 16.49 ms | 22.70 ms | **+37.6%** |

**负结果**：反量化 kernel 的 `dispatch + sync` 固定开销（约 6 ms）超过了传输节省。
数据量越大摊薄越慢，但即使 64 MB 仍跑不赢。

**保留 API 的理由**：与 `download_q8` 对称；未来可用异步 dispatch（不等 sync）把 kernel
开销藏进其他计算。当前实现是同步的，所以亏。

## 异步 dispatch（2026-11-17）

`dispatch` 只累积命令，`sync()` 才提交 + 等待。收益取决于「fence 在总时间里的占比」。

**多 kernel 场景（正结果）**——10 个 `vector_add`（每个仅几十微秒）一次提交：

| 路径 | 每批（10 kernel） | 单次均摊 |
|---|---:|---:|
| 每次 dispatch 后 sync | 1.20 ms | 0.120 ms |
| 批后一次 sync（异步） | **0.61 ms** | **0.061 ms** |

**收益 48.9%**：fence 主导的小 kernel 场景，异步把 10 次 fence 压成 1 次。

**upload_q8 场景（负结果）**——67 MB：

| 路径 | 耗时 |
|---|---:|
| 上传 f32 | 17.56 ms |
| upload_q8 每次 sync | 23.17 ms |
| upload_q8 批后 sync（异步） | **24.05 ms** |

异步反而慢 3.8%。原因：每次 `upload_q8` 的临时 buffer（int8 打包缓冲）在批处理时累积
（5 次约 80 MB），超过内存池块大小（64 MB），触发更多分配；同步版本每次立即 `destroy`，
能复用 free list。

**结论**：异步 dispatch 的收益 = 省掉的 fence 次数 × fence 开销。对 fence 主导的场景
（多个小 kernel）收益显著（**-48.9%**）；对 `upload_q8` 这种临时 buffer 累积的场景无效。
`upload_q8` 的负结果与 sync 次数无关，是「反量化 kernel + 临时 buffer」的固定成本。

正确性：往返最大误差 5.0001e-3 ≤ scale/2 ✓。

**端到端验证**（`examples/bench_conv_quant.rs`）

| 流程 | 耗时 |
|---|---:|
| A) conv → 回读 f32 67 MB | 48.78 ms |
| B) conv → 量化 → 回读 int8 16.8 MB | **15.94 ms** |

**端到端收益 67.3%**：计算时间不变（~11.85 ms），回读从 36.6 ms 降到 5.2 ms。

## 回读优化：多线程 memcpy（2026-11-17）

**诊断链**：回读 67 MB 需要 44~55 ms（1.2~1.5 GB/s）。拆开后是
「GPU→staging 的 PCIe copy（~11 ms）+ CPU memcpy（~22 ms）」**串行**，
其中 memcpy 单线程只有 ~3 GB/s（4 MB 需 1.33 ms）。

**试过但收益不足的两个方案（均记录为负结果）**

| 方案 | 读数 | 结论 |
|---|---|---|
| 持久映射（staging 只 map 一次） | 回读 44.43 → 46.73 ms | 无改善，map/unmap 不是瓶颈 |
| 分块流水线（双 cmd buffer + 双 fence，GPU copy 块 i+1 时 memcpy 块 i） | 回读 44.43 → 41.51 ms（−7%） | 收益不足且多 150 行复杂度，已回退 |

**最终方案**：多线程 memcpy（按 1 MB 粒度切给 4 条线程）

| 指标 | 单线程 | 多线程（4） | 变化 |
|---|---:|---:|---:|
| 纯回读 67 MB | 44.43~55.25 ms | **36.64 ms** | **−17.6%** |
| 完整流程（上传+计算+回读） | 61.57~85.73 ms | **51.67 ms** | **−16%** |
| 纯计算 | 11.67~12.13 ms | 11.85 ms | 不变 |

**正确性**：`vector_add` DIFF=0、`FC` DIFF=0、`CONV_TILED` DIFF=0（多线程写不重叠区间）。

**剩余判断**：回读仍占完整流程的 70.9%。要再往下压，需要减少传输量（fp16/int8 输出）
或让激活留在显存（避免 round-trip），而不是继续优化 memcpy。

## 与 wgpu 同 kernel 对照（2026-11-17）——gpulib 快 11.2%

同一份 `kernels/conv_tiled.wgsl`、同一规模（cin=cout=256、h=w=256、77.3 GFLOP/次）：

| 实现 | 每次 | GFLOPS | 相对 |
|---|---:|---:|---:|
| **gpulib（原生 Vulkan / ash）** | **11.41 ms** | **6777** | **1.00×** |
| wgpu 30（`examples/bench_conv_wgpu.rs`） | 12.69 ms | 6090 | 慢 11.2% |

差异来源：wgpu 需要 wgpu-core / wgpu-hal 的抽象层（资源跟踪、验证、间接派发），gpulib 直接
构造命令缓冲、自己管理 descriptor 与内存池。

**依赖对比**：gpulib 运行时 18 包（core + ash），wgpu 侧 `cargo tree` 106 包。
wgpu 只出现在 `[dev-dependencies]`（对照程序用），不进运行时。

## 真实负载：CONV_TILED 大尺寸（2026-11-17）

| 项 | 值 |
|---|---|
| 规模 | cin=256, cout=256, h=w=256, batch=1 |
| workgroups | 2048（每 128 线程） |
| 每次 FLOP | 77.3 GFLOP（2·cout·h·w·cin·9） |
| 实测 | **11.41 ms/次｜6777 GFLOPS（6.78 TFLOPS）** |
| 相对 FP32 峰值 | **30.8%** |

计算密度 77.3 GFLOP / 84 MB ≈ 920 FLOP/byte → 计算密集。
对「tiled + `unpack4x8snorm` 量化权重解包 + 16 个 vec4 累加器」的非 Tensor Core f32 卷积，
30.8% 属正常区间（cuDNN 的 f32 conv 通常 30~50%）。

**正确性**：`conv_tiled` DIFF = 0，最大误差 5.7e-6。

## 真实负载：FC 三值全连接（2026-11-17）

`kernels/fc.wgsl` 原样取自 driftnet。`examples/fc.rs` CPU 参考对照：
rows=64 cols=96 words=3 batch=2｜DIFF 0｜最大误差 1.9e-6。

踩坑：FC 权重按 batch 共享（`rb = r0 * p.words` 不含 batch 项），最初 CPU 参考按
`[batch][rows][words]` 索引，导致恰好一半（b=1）不一致。

## 真实负载：SWD 排序 + 差值（2026-11-17）

`kernels/swd_sort.wgsl` + `kernels/swd_diff.wgsl` 迁移自
`trit-grad/src/gpu/swd_sort_src.rs` 的两段内联 WGSL。`examples/swd.rs` CPU 参考对照：

| 项 | 值 |
|---|---|
| 规模 | rows=512, nproj=64, count=7（32768 元素，64 个 workgroup） |
| 排序值 / 原索引 | **DIFF = 0**（逐位） |
| dp 最大绝对误差 | 2.384e-7 |
| loss 最大相对误差 | 3.634e-6 |
| GPU 三段 kernel | 1.47 ms |

**算法**：每列一个 workgroup 的 key-value 双调排序（workgroup 内存 2×2048 f32），
sort 对 P/Q 各派发一次（可并行），diff 再按 P 的原索引写回行主序并归约 loss。

**迁移时修掉一个隐患**：原实现用
`k[i] = select(x[i * d.nproj + col], 1e30, i >= d.rows)` 兜底，但 WGSL 的 `select`
**会先求值两个分支**——`i >= rows` 时那是一次越界读，原项目靠 Vulkan 的
`robustBufferAccess` 才没炸。改成显式 `if` 后语义不变且不越界。

**测试数据必须唯一**：双调排序对相等键的相对顺序不作保证，所以示例用每列互不相同的值
（P 递增、Q 用与 2^15 互质的 37 做模乘打散），索引才可能逐位对照。

## P3（2026-11-17）：批量上传 + HOST_CACHED 修复 —— 循环负载 37.88 → 5.17 ms（7.3×）

**诊断过程（前两次归因都错了）**

| 轮次 | 假设 | 结果 |
|---|---|---|
| ① | 「6 次 fence 是主开销」 | 批量上传后总时间没变（38.19 → 38.14 ms），推翻 |
| ② | 「staging 落在 reBAR 显存」 | 排除 DEVICE_LOCAL 后仍 36.21 ms，推翻 |
| ③ | 分段计时 | 回读 35.15 ms（93%） |
| ④ | 拆 map/memcpy/unmap | **memcpy 33.51 ms**，map/unmap 都是 0.00 |
| ⑤ | 根因：staging 缺 `HOST_CACHED` | 修复后 memcpy → 1.33 ms |

**教训**：`HOST_VISIBLE | HOST_COHERENT` 不等于 CPU 读写都快；缺 `HOST_CACHED` 的是
write-combined 内存，读回慢一个数量级。wgpu 用 `MemoryHints` 挡的正是这类问题。

## P1.1 / P1 / P0.5 的历史读数

| 阶段 | 读数 |
|---|---|
| P1.1 workgroup 64→256 | 16 M 档 247.3 → **253.7 GB/s**（理论 88.1%） |
| P1 descriptor 复用 + 命令批处理 | 16 M 档 226.0 → 247.3 GB/s |
| P0.5 device-local + staging | 16 M 档 9.5 → 226.0 GB/s（**23.8×**） |

## 数据路径（全部验收）

| 路径 | kernel | 硬件指令 | 验收 |
|---|---|---|---|
| f32 | `vector_add` | FP32 | DIFF = 0，253.7 GB/s |
| 三值 → 二进制位运算 | `trit_dot` | `LOP3`+`POPC` | CPU 109 = GPU 109 |
| 纯二进制 1 bit/元素 | `bit_hamming` | `LOP3`+`POPC` | CPU 65450 = GPU 65450 |
| int8 定点 | `int8_dot` | `dp4a` | CPU 839303 = GPU 839303 |

## 内存池 free list（2026-11-17）——稳态 200 轮恒为 1 块

`destroy_buffer` 把空间归还到所属块的空闲列表并合并相邻区间（`pool_free`），
分配时先空闲列表 best-fit、再 bump、最后新建块。验收
（`examples/bench_pool_recycle.rs`）直接用 `pool_stats()` 盯 `vkAllocateMemory` 次数：

| 段 | 负载 | 块数 | 总显存 | 空闲区间 |
|---|---|---:|---:|---:|
| 1 | 稳态 200 轮，每轮 3×4 MB（分配→上传→dispatch→回读→释放） | **1 → 1** | 67.1 → 67.1 MB | 1（已合并） |
| 2 | 形状抖动 60 轮，1..8 MB 轮换 | **1**（峰值 1） | 67.1 MB | 1 |
| 3 | 32 MB 分配→释放→再分配 | **1 → 1** | 67.1 → 67.1 MB | — |

段 1 每轮 1.94 ms（含一次完整 dispatch + 回读），批次间显存零增长。

**结论**：P2 原「只 bump 不回收」的限制已解除——稳态训练循环下块数与总显存恒定。
碎片场景下的进一步优化见下一节。

## 内存池 best-fit（2026-11-17）——碎片场景下不再新建块

`pool_alloc` 从「首次适配」改为 **best-fit**：在所有块的空闲区间里挑「够用的最小一个」，
避免小请求切走大区间。代价是一次全扫描；空闲区间通常只有个位数，开销可忽略。

验收（`examples/bench_pool_bestfit.rs`）构造「一个大空洞 + 一个小空洞」：

| 步骤 | 块数 | 空闲区间 |
|---|---:|---:|
| 布局 X(4) A(16) Y(4) B(4) MB，共 1 块 | 1 | 0 |
| 释放 A(16MB)+B(4MB)（中间隔着存活的 Y） | 1 | 2（未合并） |
| 申请 3 MB | 1 | — |
| 再申请 14 MB | **1** | 2 |

3 MB 的小请求切走 4 MB 的小空洞，16 MB 完整留给 14 MB 的请求。
若用首次适配，3 MB 会切走 16 MB 空洞的前段（剩 13 MB < 14 MB），
14 MB 就只能**新建块**（1 → 2 块）。

回归确认：`bench_pool_recycle` 稳态 200 轮仍恒为 1 块；抖动（1..8 MB）与 32 MB
大块复用均无退化。

## 剩余优化

1. Metal 后端（macOS）**骨架已就位**；CANN 后端（昇腾）**骨架已就位**——两者都缺真机验证
2. 让激活留在显存、避免 round-trip（fp16/int8 回读都已完成，剩下的是「不回读」）
3. 内存池按 size class 分组（best-fit 已能保护大区间，分组可进一步降低扫描成本）
