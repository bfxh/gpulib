# 性能基线

> 全部读数：RTX 4060 Ti（FP32 峰值约 22 TFLOPS，显存带宽 288 GB/s，PCIe 负载时 Gen4 x4）。

> **修订（2026-11-17）**：交错布局存在正确性缺陷（`wp & xn` / `wn & xp` 恒为 0，
> 两个负项失效），已修复并重测。本文件下方 2026-11-17 之前的历史条目中，
> 涉及交错 / swizzle / tiling / prefill 的数字已过期，以下为修复后口径：
>
> | 场景 | 修复前 | **修复后** |
> |---|---:|---:|
> | 微基准纯带宽 | 6.69× | **6.86×** |
> | GEMV 双数组 | 2.19× | **2.19×**（本来就正确） |
> | GEMV 交错 | 2.28× | **2.14×** |
> | GEMV swizzle | 2.09× | **1.99×** |
> | GEMV tiling | 1.57× | **1.51×** |
> | prefill batch=64 | 5.23× | **4.72×** |
>
> 修复后**双数组反超交错**：交错省的 coalescing 收益被每 word 两条移位指令抵消。
> 详见 `docs/TRIT-EVIDENCE.md`「交错布局的正确性修复」。

## prefill 场景：batch>1 让三进制超过数据量比（2026-11-17）——batch=64 时 5.23×

前面 GEMV（batch=1）只拿到 2.28×，因为权重**没有复用机会**。prefill 场景
batch>1 时多个激活共享同一份权重（acc 数组扩到 64 以支持大 batch）：

| batch | int8 时间 | trit 时间 | 时间比 | int8 每输出 | trit 每输出 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.293~0.314 ms | 0.104~0.112 ms | 2.67~2.85× | 71~77 ns | 25~27 ns |
| 8 | 0.960~0.998 ms | 0.228~0.233 ms | 4.22~4.29× | 29~31 ns | 6.9~7.1 ns |
| 16 | 1.777 ms | 0.378 ms | 4.71× | 27.1 ns | 5.8 ns |
| 32 | 3.271~3.296 ms | 0.630~0.646 ms | 5.07~5.19× | 25.0 ns | 4.8~4.9 ns |
| **64** | **6.669~6.716 ms** | **1.273~1.283 ms** | **5.23~5.26×** | **25.4 ns** | **4.9 ns** |

**加速比超过数据量比（4.00×）**，达到 5.23~5.26×。两个原因叠加：

1. 权重 4× 复用充分（batch ≥ 32 时饱和）
2. **trit 的 ALU 优势**：`popc` 一条指令处理 32 个 trit，`dp4a` 只有 4 路

每输出成本：

- int8：71~77 → 25.4 ns（约 2.8×）
- trit：25~27 → **4.9 ns**（约 5.2×）

**饱和点**：batch=32 → 64 时 5.19× → 5.23×，基本不再提升。

**结论**——LLM 推理的两个阶段：

| 场景 | batch | 加速比 | 说明 |
|---|---:|---:|---|
| decode | 1 | 2.67~2.85× | 带宽受限，权重无复用 |
| prefill | 8 | 4.22~4.29× | 达到数据量比 |
| **prefill（大）** | **32~64** | **5.07~5.26×** | **超过数据量比，ALU 优势显现** |

之前 tiling 失败是因为 GEMV 里权重不复用；batch>1 之后复用出现了，
带宽优势完整兑现，再叠加 `popc` 的 ALU 优势就超过了纯带宽上界。

## 完整 GEMV 对比（2026-11-17）——数据量 4×，交错存储后 2.29×

微基准（读 + 归约）给出 6.69×，但换成真正的 GEMV（`y = W·x`，含激活读取、
乘加、输出写回）后大幅缩水：

| 路径 | 权重 | 耗时 | 带宽 | 相对 int8 |
|---|---:|---:|---:|---:|
| int8（8 bit/参数） | 16.8 MB | 0.219 ms | 76.7 GB/s | 1.00× |
| trit 双数组（2 bit/参数） | 4.2 MB | 0.121 ms | 34.7 GB/s | 1.81× |
| **trit 交错（2 bit/参数）** | **4.2 MB** | **0.094 ms** | **44.6 GB/s** | **2.28×** |
| trit swizzle（2 bit/参数） | 4.2 MB | 0.102 ms | 40.9 GB/s | 2.09× |
| trit tiling（2 bit/参数） | 4.2 MB | 0.137 ms | 30.5 GB/s | 1.57× |

**交错存储验证了「访存模式」假设**：把 pos/neg 从两个数组合成一个 word
（每 word 16 个 trit，偶数位 pos、奇数位 neg）后，时间从 1.81× 提升到
2.28×（+26%），带宽从 34.7 升到 44.6 GB/s。

**swizzle 是负结果**：把权重按「32 行一组转置」存储（warp 内 32 个线程读同一
word 位置时地址连续），结果反而更慢（40.9 GB/s，2.09×）。原因：

- swizzle 改善了 **warp 内 coalescing**，但破坏了**每个线程的空间局部性**
- 每个线程每次只能从 cache line 里取 4 字节（1/32），预取收益没了
- 权重 4.2 MB 全在 32 MB 的 L2 里——**顺序读的预取**比并行读的合并更值钱

**tiling 也是负结果，而且更慢**（30.5 GB/s，1.57×）。根因很本质：

- GEMV 里**每个权重元素只被用一次**——不像 GEMM 里 A/B 矩阵被多个输出复用
- 所以「读进共享内存再复用」的前提不成立：只是多一次拷贝
- 每个 K 块还要 2 次 `workgroupBarrier`（256 线程 × 8 个块 = 16 次同步）
- 共享内存的读写开销没有换来任何复用收益

**这揭示了一个边界**：GEMV（batch=1，decode）的权重**没有复用机会**，
tiling / swizzle 这类「改善访存」的手段都无效。要发挥 tiling，需要 **batch > 1**
（prefill 阶段：多个激活共享同一份权重）。

剩余方向：

| 方案 | 前提 | 状态 |
|---|---|---|
| ~~访存 swizzle~~ | — | **已试，负结果（2.09×）** |
| ~~workgroup tiling~~ | 需要权重复用 | **已试，负结果（1.57×）** |
| **batch > 1** | 多个激活共享权重 | 未试，tiling 才有意义 |
| 自研 SPIR-V 后端 | — | 未做，可突破 warp shuffle 限制 |

**结论**：带宽优势是上界（6.69×），GEMV（batch=1）上拿到 **2.28×**。
已试三种布局：交错（2.28×，最好）、swizzle（2.09×，负）、tiling（1.57×，负）。
**2.28× 很可能是该算法在 batch=1 下的极限**——再往上需要 weight 复用机会。

## 三进制带宽优势（2026-11-17）——6710 万参数，trit 比 int8 快 6.69×

存储布局（同样 6710 万个参数）：

```
int8   每 word 装 4 个 int8              → 8 bit/参数
trit   每 word 覆盖 32 个 trit（pos+neg）→ 2 bit/参数
```

两个 kernel 都只做「读 + 归约」，避免算力差异干扰：

| 路径 | 数据量 | 耗时 | 带宽 |
|---|---:|---:|---:|
| int8（8 bit/参数） | 67.1 MB | 0.607 ms | 110.5 GB/s |
| **trit（2 bit/参数）** | **16.8 MB** | **0.091 ms** | **185.0 GB/s** |

**数据量比 4.00×｜时间比 6.69×**——时间优势比数据量优势还大。

原因：三进制不只省带宽，还省 ALU。

| 路径 | 每 word 的指令 | 每字节指令 |
|---|---|---:|
| int8 | 4 次「移位 + 掩码 + 加法」≈ 12 条 | 3 条/字节 |
| trit | 2 次 `countOneBits` + 2 次减法 = 4 条 | 0.5 条/字节 |

int8 被 ALU 拖到 110.5 GB/s，trit 跑到 185.0 GB/s。这是「三进制比 int8/浮点更强」
的第一个直接证据：在 memory-bound 场景，**带宽和 ALU 双重优势叠加**。

> 注：这是「读 + 归约」微基准，不是完整 GEMV。真实推理还要加上激活读取与累加，
> 但数据量差（4×）与指令数差（6×）是这个方向的上界依据。

## 端到端组合验收（2026-11-17）——三项优化叠加：15.34 → 5.70 ms（−62.9%）

前面几项优化各自独立测过；这一节把**激活驻留 + fp16 回读**叠在同一条链上，
给出完整端到端读数（`examples/bench_e2e.rs`，三层 conv_tiled 64→128→256，cin=cout=64）。

| 路径 | 耗时 | 传输量 | 相对 A |
|---|---:|---:|---:|
| A 逐层 f32 round-trip（朴素实现） | 15.34 ms | 27.5 MB | — |
| B 激活驻留 + f32 回读 | 10.17 ms | 17.0 MB | 传输 −38.1%，耗时 −33.7% |
| C 激活驻留 + fp16 回读 | **5.70 ms** | **8.7 MB** | 传输 **−68.6%**，耗时 **−62.9%** |

**正确性**：A 与 B **逐位相同**（f32 往返无损）；C 与 B 最大误差 2.176e-4、
ε = 0.98（容差 `|x|·5.0e-4 + 6e-8`）；输出最大绝对值 0.7，远在 fp16 量程内。

**算术**：驻留省掉中间层来回（27.5 → 17.0 MB），fp16 再把最终回读减半
（17.0 → 8.7 MB），两者可叠加且互不干扰——优化之间能组合，才算真的能用。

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

## 双 stream 重叠基准（2026-11-28～29）——queue 0/1 已创建，但当前负载没有观测到重叠

`examples/bench_stream_overlap.rs` 用两组独立 CONV_TILED workload，对比“两条 stream 串行”
和“两条 stream 同时 submit”。设备创建 2 个 compute queue，stream 轮询绑定；`Caps.multi_queue=true`。

| 负载 | 串行 | 并行 | speedup |
|---|---:|---:|---:|
| 32 workgroups × 1 次 dispatch | 2.377 ms | 2.559 ms | 0.93× |
| 1 workgroup × 32 次 dispatch（cin=1024） | 62.694 ms | 66.851 ms | 0.94× |
| 1 workgroup × 8 次 dispatch（cin=4096） | 62.721 ms | 62.981 ms | 1.00× |
| 独立 pipeline：CONV_TILED vs GEMM_TRIT_TILED | 76.305 ms | 77.218 ms | 0.99× |
| 双 VkDevice：device0 conv / device1 gemm | 77.131 ms | 78.398 ms | 0.98× |
| 双进程：两个独立进程各 8 次 conv | 69.986 ms | 211.814 ms | 0.33× |

结论：**不能把 `Caps.multi_queue=true` 当成“双 stream 已重叠”**。当前驱动/负载下，
两条 queue 的提交没有带来墙钟收益，甚至略慢。`GPULIB_DEBUG_QUEUES=1` 可确认绑定的是两个
不同的 queue 句柄（`stream 0 -> queue 0/2`、`stream 1 -> queue 1/2`），所以不是“都落到 queue 0”的实现 bug。
`bench_stream_overlap_independent.rs` 又换成 **两个不同的 shader/pipeline**（conv / gemm），
仍然是 0.99×，因此“同 pipeline 被驱动串行化”也可以排除。再用两个独立 `VkDevice` 做对照，
仍是 0.98×，所以**也不是单设备内 queue alias**。最后用两个独立进程各跑一个 conv，
并行反而 0.33×（211.8 ms vs 串行 70.0 ms），说明**也不是 host 提交线程的问题**；
跨进程反而更慢，可能叠加了 WDDM context 时间片/抢占开销。但下面的 CUDA 对照证明
WDDM 本身能重叠，所以最终归因是 **Vulkan 队列/提交路径**，不是整个 OS/GPU 不能并行。

## CUDA driver 对照（2026-11-29）——硬件/WDDM 能重叠，Vulkan 路径拿不到

为了区分“GPU/WDDM 不行”与“Vulkan 路径不行”，用 `scripts/cuda_overlap_probe.ps1`
直接调用 `nvcuda.dll`：PTX 内核只启 1 个线程、1 个 block，循环 50M 次，两个 CUDA stream
分别 launch 同一个内核。

| 路径 | 串行 | 并行 | speedup |
|---|---:|---:|---:|
| CUDA driver API（C# 探针）：两个 stream 各 1 个 spin 内核 | 246.986 ms | 123.118 ms | **2.01×** |
| `gpulib-cuda` 后端：两个 `CudaStream` 各 1 个 spin | 244.278 ms | 122.064 ms | **2.00×** |

同一台 Windows + WDDM + 4060 Ti，CUDA stream 能拿到接近线性的重叠；而 Vulkan 的
双 stream 只有 0.93–1.00×（独立 pipeline 0.99×、双 VkDevice 0.98×、双进程 0.33×）。
`gpulib-cuda` 的 PTX vector_add 也已通过 CPU 对照（4096 元素）。
`inspect` 还确认这台机器 Vulkan 只有一个队列族：`family 0, count=16,
GRAPHICS|COMPUTE|TRANSFER|SPARSE_BINDING`，没有独立的 compute-only 队列族。

结论：**不是 GPU/WDDM 不能并行，是当前 Vulkan 队列/提交路径没有拿到 CUDA 同等的并发**。
Vulkan 侧继续调 queue 绑定没有收益；要让 `gpulib` 真正拿到多 stream 性能，需要 CUDA 第二后端
（或 CUDA interop），否则 `Stream` 只能当 ordering API 用，不能当性能卖点。

## CUDA 启动延迟（2026-11-29）

1 block / 1 thread / spin 只跑 1 次；单位 µs/launch。`enqueue` 是连续提交 1000 次、
最后只 sync 一次；`launch+sync` 是每次提交都等一次往返。

| 环境 / 路径 | enqueue | launch+sync each |
|---|---:|---:|
| Windows `gpulib-cuda` | **5.80** | 12.53 |
| Windows CUDA driver（C# P/Invoke） | 6.70 | 11.13 |
| WSL2 `gpulib-cuda`（Ubuntu-24.04） | **2.14** | 40.45 |

读法：

- Windows 上 5.8 µs 基本就是 `cuLaunchKernel` 的提交成本，连续提交 1000 次会被它卡住；
- WSL2 的 host 入队降到 2.14 µs，但“每次 launch+sync”反而更差（40.45 µs），说明
  **WSL2 适合批量提交，不适合逐核同步**；
- 这不是原生 Linux 读数；WSL2 仍跑在 Windows 宿主上，原生 Linux 需要另装系统/双系统验证。

复现：

```powershell
cargo run --release -p gpulib-cuda --example bench_launch_latency
pwsh -NoProfile -File scripts/cuda_overlap_probe.ps1
```

WSL2：

```bash
cd /mnt/d/KF/gpulib
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
cargo run --release -p gpulib-cuda --example bench_launch_latency
```

## CUDA Graph（2026-11-29）

`gpulib-cuda` 的 capture/replay 最小闭环。负载：1000 个 1-block / 1-thread spin，
`iters=1`，固定 buffer、固定 grid，直接对照：

| 提交方式 | 总时间 | 折算 |
|---|---:|---:|
| 逐次 `dispatch`（1000 次） | **5.547 ms** | 5.55 µs/launch |
| 一次 graph replay（1000 个节点） | **0.770 ms** | 0.77 µs/kernel |
| 单 kernel graph replay | 0.012 ms | 11.90 µs/replay |

结论：**节点多时 graph 有 7.20×**；单 kernel graph 反而比直接 launch 贵（11.9 µs），
所以 Graph 只适合固定序列、节点较多的重复推理，不适合“一个 kernel 也套 graph”。

复现：

```powershell
cargo run --release -p gpulib-cuda --example bench_cuda_graph
```

### Graph 在真实多 kernel 链上的交叉点

`vector_add` 链（workgroup=256），每 case 固定 buffer、固定 grid：

| n | kernels | 逐次 dispatch | 一次 graph replay | speedup | 判断 |
|---:|---:|---:|---:|---:|---|
| 4096 | 128 | 0.822 ms | **0.129 ms** | **6.36×** | Graph 有收益 |
| 65536 | 32 | 0.203 ms | **0.054 ms** | **3.77×** | Graph 有收益 |
| 1048576 | 8 | 0.087 ms | 0.077 ms | **1.13×** | 执行占主导 |

读法：

- n 小、节点多：5.5 µs/launch 的 host 成本占主导，Graph 直接把它压掉；
- n 大、节点少：kernel 执行占主导，Graph 只省一点提交，1.13× 不值得为它加复杂度；
- 这正是 **Trit 融合该上的位置**：减少节点/中间 buffer，而不是继续给大 kernel 套 Graph。

复现：

```powershell
cargo run --release -p gpulib-cuda --example bench_cuda_graph_chain
```

## 融合 vs Graph（手写 add3 原型，2026-11-29）

两次 `vector_add`：`t = a+b`，`out = t+c`；一次 `add3`：`out = a+b+c`。
固定 buffer / 固定 grid，`workgroup=256`，取 5 次最小值：

| n | 两次 launch | 两节点 Graph | 一次 fused add3 | fused/direct | fused/graph |
|---:|---:|---:|---:|---:|---:|
| 4096 | 0.015 ms | **0.009 ms** | 0.013 ms | 1.17× | **0.72×** |
| 65536 | 0.016 ms | 0.014 ms | 0.014 ms | 1.17× | 1.01× |
| 1048576 | 0.029 ms | 0.027 ms | **0.021 ms** | **1.36×** | **1.27×** |

读法：

- **小 n**：Graph 把两次 host launch 压成一次，赢过融合；融合只省内存流量，省不了 launch。
- **大 n**：融合减少一次中间 buffer 往返，`1.36×` 直接收益，且比 Graph 再快 `1.27×`。
- 所以不是“Graph 或融合二选一”，而是按 n 选：小 n 上 Graph，大 n 上融合；两者都大时先融合再 Graph。
- 这只是手写 `add3`，不是 Trit IR；但它证明融合的收益方向是对的。

正确性：`crates/backend-cuda/tests/fused_add3.rs`，4096 元素 CPU 对照通过。

复现：

```powershell
cargo run --release -p gpulib-cuda --example bench_cuda_fusion
```

### Trit IR lowering 验收

`crates/trit/src/fusion.rs` 已把同类表达式 lowering 成 PTX：

```rust
let e = ElementwiseExpr::add(
    ElementwiseExpr::add(ElementwiseExpr::Input(0), ElementwiseExpr::Input(1)),
    ElementwiseExpr::Input(2),
);
let ptx = e.lower_ptx("fused_add3", 3)?;
```

`crates/trit/tests/fusion_cuda.rs` 把生成的 PTX 交给 `gpulib-cuda`，4096 元素与 CPU
对照通过。`crates/trit/examples/bench_ir_fusion.rs` 用同一份生成 PTX 跑基准：

| n | 两次 vector_add | 两节点 Graph | IR 生成 add3 | IR/direct | IR/graph |
|---|---:|---:|---:|---:|---:|
| 4096 | 0.015 ms | 0.014 ms | 0.014 ms | 1.07× | 0.98× |
| 65536 | 0.017 ms | 0.014 ms | 0.014 ms | 1.22× | 1.01× |
| 1048576 | 0.030 ms | 0.027 ms | 0.022 ms | 1.37× | 1.26× |

结论与手写 add3 一致：小 n 两节点 Graph 略好，大 n 融合减少中间 buffer 后赢。
q8 输出走 `lower_ptx_q8`（`cvt.rni.s32.f32` + clamp + `st.global.s8`），
`tests/fusion_q8_cuda.rs` 1024 个 i8 与 CPU 对照通过。
`lower_ptx_cse` / `lower_ptx_q8_cse` 用结构 key 缓存重复子表达式；
`(a+b)*(a+b)+c` 的全局 load 从 5 条降到 3 条，`tests/fusion_cse_cuda.rs`
4096 元素 CPU 对照通过。CSE 只复用表达式，不做 tiling 或寄存器压力模型。
`lower_ptx_via_ir` 把同一棵表达式树先降成 SIMT IR 再出 PTX；
`tests/fusion_ir_cuda.rs` 用 `(a+b+c)*c` 做 4096 元素 CPU 对照，验证 L1→L2
组合路径。q8 和 CSE 还没有迁到 SIMT IR。

通用 SIMT IR（`crates/trit/src/ir.rs`）不再为单个 op 拼 PTX：
`tests/ir_add_cuda.rs` 用 IR 生成 4096 元素 vector_add，
`tests/ir_gemm_cuda.rs` 用 IR 生成 33×27×128 ternary GEMM（reduction +
边界判断），两者都与 CPU 精确一致。`ir` 现在也支持静态 shared 数组：
`tests/ir_shared_cuda.rs` 验证 store/barrier/错位 load；
`programs::ternary_gemm_shared` 用 IR 生成 16×16 输出块、K 按 32 word
分块的 shared GEMM，`tests/ir_shared_gemm_cuda.rs` 在 33×27×2048 上与 CPU
逐元素一致；`tests/ir_shared_gemm_epilogue_cuda.rs` 再接 f32 `scale/bias/ReLU` epilogue，同样与 CPU 一致。`tests/ir_gemv_cuda.rs` 用 IR 的 `for_step` / `shfl.down` / `eq` 生成 warp-per-row GEMV，67×4096 的 i32 与 f32 两条路径都与 CPU 一致。`tests/ir_conv_cuda.rs` 用 IR 的 `for` / `div` / `rem` / `bfe.s32` 生成 packed i8 权重的 naive 2x 3×3 conv（4×4×8×8），与 CPU 一致；`tests/ir_conv_tiled_cuda.rs` 再生成 shared 输入 tile + shared 权重的 16×16 输出 tile conv（4×4×16×16），同样一致。`programs::conv2x_tiled_vec4` 让一个 block 处理 4 个输出通道、每线程算 4 个连续输出，用两次 `ld.shared.v2.f32` 装输入条带、`st.global.v4.f32` 写回，`tests/ir_conv_tiled_vec4_cuda.rs` 在 8×4×16×16 上与 CPU 一致。`programs::conv2x_tiled_vec4_pair` 做 8 oc/block、每线程 4 输出 × 2 oc，条带跨两个 oc 复用，`tests/ir_conv_tiled_vec4_pair_cuda.rs` 在 16×4×16×16 上与 CPU 一致。`tests/ir_vec_cuda.rs` 用 IR 的 `vec_load4` / `vec_store4` 生成 `ld.global.v4.f32` / `st.global.v4.f32` 的 vector_add（4096 个 f32），与 CPU 一致。这些新路径都只有正确性，没有性能数字（GPU 仍被外部 `turbo.exe` 占满）。IR 生成的是 global / shared 等价版本，还没有 tile-layout
inference 和向量化。`bench_ir_shared_gemm` 对比手写 `lower_ptx_shared` 与
IR `programs::ternary_gemm_shared`：本轮 GPU 被外部 `turbo.exe` 占满
（100% / 约 7.7 GiB），absolute 时间是正常空闲时的 40 倍左右（256 方阵
1.3–1.4 ms vs 正常 0.033 ms），因此**只记比值、不记绝对时间**。在 256/512
方阵、K=4096、每轮 3 次的最小规模下，`hand/IR` 为 **1.08× / 1.00×**，
说明 IR 生成路径与手写 shared 版同量级；1024 方阵因外部占用无法在超时内
跑完，不记数。设计边界见 `docs/IR.md`。

### 三值 GEMV PTX

`crates/trit/src/gemv.rs` 把 `y[m] = Σ W[m][k] * x[k]` lowering 成 CUDA PTX。
W 和 x 都是 pos/neg 双位平面，点积退化成四次 `popc`；一个 warp 处理一行，
lane 按 32 步长遍历 words，`shfl.sync.down` 归约，lane0 写 `i32`。
binding 顺序 `wpos, wneg, xpos, xneg, params, y`，共 6 个 storage；`m` / `words`
由 params buffer 传入，grid 为 `ceil(m/8)` 个 block、每 block 256 线程。

`tests/gemv_cuda.rs` 用 67×4096 做 CPU 精确对照（67 不是 8 的倍数，最后
一 warp 的越界行会被 `row >= m` 挡掉）。

GPU 空闲、每档 100 次 launch + 一次 sync、取 3 组最好值：

| M×K | µs/launch | words/s |
|---|---:|---:|
| 256×4096 | 6.9 | 4.74 G/s |
| 1024×4096 | 6.8 | 19.18 G/s |
| 4096×4096 | 8.2 | 64.10 G/s |
| 16384×4096 | 14.6 | 143.93 G/s |

1024/4096 行仍被 6.8–8.2 µs 的 launch 开销盖住；16384 行、权重 16 MB
时才看到计算开始主导。这是 warp-per-row 原型，没有 tiling、多行 per block；
不能当 GEMM 性能结论。

`TritGemvSpec::lower_ptx_epilogue` 在 warp 归约后由 lane0 写
`y = max(acc * scale[row] + bias[row], 0)` 的 f32；binding 为
`wpos, wneg, xpos, xneg, params, scale, bias, y`，共 8 个 storage。
`tests/gemv_cuda.rs` 的 i32 版和 f32 epilogue 版都用 67×4096 做 CPU
精确对照，均通过。

`examples/bench_gemv.rs` 同一轮跑 i32 / epilogue 两路（每档 100–200 次
launch，3 组最好值）：

| M×K | i32 µs | epi µs | epi/i32 |
|---|---:|---:|---:|
| 256×4096 | 6.75–6.79 | 6.65–6.87 | 0.99–1.01× |
| 1024×4096 | 6.91–6.93 | 6.85–6.87 | 0.99× |
| 4096×4096 | 8.20–8.26 | 6.98–7.20 | 0.85–0.88× |
| 16384×4096 | 14.59–14.74 | 15.76–15.82 | 1.07–1.08× |

小 m 的 epilogue 开销完全被 launch 噪声盖住；4096 行出现 epi 更快的轮次，
说明仍在测量噪声内；只有 16384 行、计算主导时才看到约 7% 的稳定增量。
epilogue 不是免费，但也不是主要成本。

### 三值 GEMM PTX

`crates/trit/src/gemm.rs` 把 `Y[m][n] = Σ W[m][k] * X[k][n]` lowering 成
CUDA PTX。W 行主序、X 列主序，均按 32-trit pos/neg 双位平面打包；一个 block
覆盖 16×16 个输出，`tid.x` 是列、`tid.y` 是行，每个线程循环 words 独立算
一个输出，点积仍是四次 `popc`。binding 顺序
`wpos, wneg, xpos, xneg, params, y`，共 6 个 storage；`m/n/words` 走 params
buffer，grid 为 `ceil(n/16) × ceil(m/16)`，workgroup `[16,16,1]`。

`tests/gemm_cuda.rs` 用 33×27×128 做 CPU 精确对照：m/n 都不是 16 的倍数，
能覆盖右/下边界 tile；k=128 让每个线程走 4 个 word。输出是 `i32`，没有
bias/scale/ReLU epilogue。

GPU 空闲、3 组取最好值（256/512 各 50 次，1024 各 20 次）：

| M×N×K | ms/launch | 逻辑 GMAC/s |
|---|---:|---:|
| 256×256×4096 | 0.113–0.124 | 2.17–2.38 T/s |
| 512×512×4096 | 0.416–0.459 | 2.34–2.58 T/s |
| 1024×1024×4096 | 1.596–1.773 | 2.42–2.69 T/s |

这是线程一输出、无 shared tile 的 GEMM 基线；W 行被同一 block 的 16 个
列线程复用，X 列被 16 个行线程复用，靠 L1/L2 命中，没有做块内显式
shared memory。规模翻倍时时间近似线性，1024 方阵约 1.6–1.8 ms；它不是
cuBLAS 级性能结论，下面的 shared tile 版才是主路径。

#### shared-memory tile

`TritGemmSpec::lower_ptx_shared` 保留 16×16 输出 block，把 K 按 32 word
（1024 trit）分块：每块 W 的 16 行 + X 的 16 列由 256 个线程协作搬进
shared，`bar.sync` 后每个线程只读 shared；shared 四平面共 8448 B，
行跨度 33 word 以避免 X 列线程落到同一 bank。要求 `k % 1024 == 0`。

`tests/gemm_cuda.rs` 的 `gemm_shared_matches_cpu_reference` 用 33×27×2048
（两个 chunk）做 CPU 精确对照，已通过；global 版仍用 33×27×128 覆盖
非 16 倍数边界。

GPU 空闲、3 组取最好值（256/512 各 50 次，1024 各 20 次），
`examples/bench_gemm.rs` 同轮跑四路：

| M×N×K | global | shared | global+epi | shared+epi | shared/global | s+epi/g+epi |
|---|---:|---:|---:|---:|---:|---:|
| 256×256×4096 | 0.113–0.124 | **0.033–0.037** | 0.113–0.124 | **0.032–0.038** | 3.34–3.43× | 3.44–3.48× |
| 512×512×4096 | 0.424–0.470 | **0.113–0.124** | 0.421–0.423 | **0.113** | 3.74–3.79× | 3.72–3.74× |
| 1024×1024×4096 | 1.643–1.665 | **0.415–0.432** | 1.661–1.669 | **0.417–0.419** | 3.80–4.00× | 3.97–4.00× |

shared 版把 W/X tile 的重复全局读变成块内复用，1024 方阵从约 1.65 ms
降到约 0.42 ms，稳定 **3.8–4.0×**；256/512 也有 3.3–3.8×。这个比值不再
受外部负载污染，可作为当前 shared tile 的基线。

#### f32 epilogue

`TritGemmSpec::lower_ptx_epilogue` 在 global GEMM 后接
`y = max(acc * scale[row] + bias[row], 0)`：`scale` / `bias` 各是长度 m 的
f32 数组，输出从 i32 变为 f32；binding 顺序为
`wpos, wneg, xpos, xneg, params, scale, bias, y`，共 8 个 storage。
`tests/gemm_epilogue_cuda.rs` 用 33×27×128 做 global epilogue 的 CPU 对照，
并额外用 33×27×2048 验证 `lower_ptx_shared_epilogue` 的两个 K chunk，
两项都通过。epilogue 只增加一次 per-row scale/bias load 和末尾三条浮点
指令；上表里 `g+epi` 与 `global`、`s+epi` 与 `shared` 的差都在噪声内，
基本是免费融合。

### conv + bias + ReLU PTX

`crates/trit/src/conv.rs` 生成 2x 上采样 3×3 conv 的 PTX，权重按
`conv_tiled.wgsl` 的 packed i8 布局读取，epilogue `max((acc*scale+bias)*ga+gb, 0)`
在同一个 kernel 里。

四个版本：

| 版本 | 映射 | 输入/权重复用 |
|---|---|---|
| `lower_ptx` | 一线程一个输出像素 | 每线程直接读全局，naive |
| `lower_ptx_tiled` | 16×16 tile，一个 block 一个输出通道 | 输入 tile + 该通道权重进 shared |
| `lower_ptx_tiled_vec4` | 16×16 tile，一个 block 4 个输出通道；每线程 4 个连续像素 | 输入 tile 共享给 4 oc；4 个输出复用同一条 4 元素输入条带，`ld.shared.v2` 一次加载、12 次 FMA 复用 |
| `lower_ptx_tiled_vec4_oc8` | 同上，但 block 8 个输出通道、512 线程 | 输入 tile 共享给 8 oc；线程翻倍，占用率下降 |
| `lower_ptx_tiled_vec4_oc8_pair` | 同上，但 256 线程、每线程 2 个 oc（8 个累加器） | 输入条带在 2 个 oc 间继续复用；线程数不变，寄存器压力上升 |
| `lower_ptx_tiled_vec4_oc8_pair_batch` | 同上，并支持 batch-major 输入/输出 | 权重/scale 仍共享；grid z = `batch * cout/8`，每个 block 只处理一个 batch 切片 |

`tests/conv_fusion_cuda.rs` 覆盖 naive、tiled cin=4、tiled cin=8、vec4 cin=4、
vec4 cin=8/cout=8、vec4 oc8、vec4 oc8 pair、pair batch=2 八种 CPU 对照。
`bench_conv_tiled` 支持可选边长和 batch 参数（`... -- 1024 2`）。
多尺寸 `cout=8, cin=16`（GPU 空闲，同一轮基准；512/1024 是跨轮范围）：

| 边长 | naive | tiled | vec4 | oc8 | oc8_pair | vec4/tiled | pair/vec4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.070 ms | 0.042 ms | 0.022 ms | 0.021 ms | **0.021 ms** | 1.94× | **1.04×** |
| 256 | 0.205 ms | 0.099 ms | 0.047 ms | 0.049 ms | **0.042 ms** | 2.08× | **1.12×** |
| 512 | 0.740–0.752 ms | 0.319–0.328 ms | 0.114–0.121 ms | 0.122–0.131 ms | **0.095–0.102 ms** | 2.70–2.80× | **1.20×** |
| 1024 | 2.653–2.916 ms | 1.145–1.256 ms | 0.384–0.423 ms | 0.462–0.500 ms | **0.321–0.348 ms** | 2.97–2.98× | **1.20–1.21×** |
| WSL2 1024 | 2.790 ms | 1.189 ms | 0.409 ms | 0.477 ms | **0.325 ms** | 2.91× | **1.26×** |

128/256 小尺寸现在也有干净数据：pair 比 vec4 只快 1.04–1.12×，主要收益
要到 512 以上才明显；小尺寸受 launch 和 tile 边界影响更大。

`oc8_pair` 是 512×512 以上的主路径：1024×1024 上比 vec4 快 **1.20×**、
比 tiled 快 **3.57×**、比 naive 快 **8.26×**。4 oc 的 vec4 仍是 `cout%8!=0`
时的路径；8 oc/512 线程的 `oc8` 因占用率下降，512 以上比 vec4 慢 8%–20%，
只保留为对比。

batch=2 时按每张图归一化：

| 边长 | pair 单图 | batch2 总时间 | batch2 每图 | 每图加速 |
|---:|---:|---:|---:|---:|
| 512 | 0.095–0.102 ms | 0.167–0.182 ms | **0.083–0.091 ms** | **1.08–1.14×** |
| 1024 | 0.321–0.348 ms | 0.609–0.660 ms | **0.304–0.330 ms** | **1.05–1.06×** |
| WSL2 1024 | 0.325 ms | 0.631 ms | **0.315 ms** | **1.03×** |

batch 版的价值主要是摊薄提交/启动开销；512 上每图 1.14×，1024 上计算量更大，
收益回落到 1.05×，不是算法级加速。

再往上加 batch（同一轮、GPU 空闲；pair 单图和 batch 版对比）：

| 边长 | batch | pair 单图 | batch 每图 | 每图加速 |
|---:|---:|---:|---:|---:|
| 512 | 4 | 0.098 ms | 0.085 ms | 1.14× |
| 512 | 8 | 0.102 ms | 0.083 ms | 1.23× |
| 1024 | 4 | 0.352 ms | 0.323 ms | 1.09× |
| 1024 | 8 | 0.346 ms | 0.322 ms | 1.07× |

batch=2 仍是甜点：512 每图 0.083 ms、1024 每图 0.304 ms；batch=4/8
只是继续摊薄 launch，没有额外的算法收益，1024 上每图稳定在 0.322–0.323 ms，
说明计算/带宽已经饱和。batch>2 不再优先投入。

### 两层 conv 链：中间激活常驻显存

`examples/bench_conv_chain.rs` 把两个 pair kernel 串起来：L1 是 `16→8` 通道、
64×64 输入 → 128×128 输出；L1 的输出恰好是 L2 的输入，L2 是 `8→8` 通道、
128×128 → 256×256。L1 的输出 buffer 直接作为 L2 的输入 binding，不经过 CPU。

对照三种执行方式：

1. **resident**：L1 + L2 连续提交，只在最后 `sync` 一次；
2. **two_sync**：每层后各 `sync` 一次，但不下载/上传；
3. **roundtrip**：每层后 `sync`，把 L1 输出 download 再 upload 回显存，再跑 L2。

GPU 空闲、21 次中位数：

| 方式 | 时间 | 相对 resident |
|---|---:|---:|
| resident | **0.036 ms** | 1.00× |
| two_sync | 0.047 ms | 1.3× |
| roundtrip | 0.281 ms | **7.8×** |

两次 `sync` 只贵约 11 µs；真正贵的是 0.5 MB 中间激活的 download/upload
（约 0.28 ms，PCIe 延迟主导，不是带宽）。所以“层间不回读 CPU”本身就是
一个数量级的东西；这个例子只验证链式 kernel 与 binding 复用，不是完整网络。

`tests/conv_chain_cuda.rs` 用 8→8 通道、32×32 → 64×64 的两层小链做 CPU 对照，
确认 L1 输出直接喂 L2 的 binding 顺序和 batch=1 布局正确。

vec4 的输入复用不是理论账：4 个连续输出在同一个 `c/ky` 下只需要 4 个输入
元素（之前是 12 次 scalar `ld.shared`），代码用两次 `ld.shared.v2.f32` 装进
`%fI0..3`，12 次 FMA 全部复用这四个寄存器；输出再用一条 `st.global.v4.f32`
写回 4 个连续像素。pair 版再把这条输入条带复用给第二个 oc，shared 输入 load
从每输出 48 次降到 24 次，权重仍是 36 次。

## 剩余优化

1. Metal 后端（macOS）**骨架已就位**；CANN 后端（昇腾）**骨架已就位**——两者都缺真机验证
2. 让激活留在显存、避免 round-trip（fp16/int8 回读都已完成，剩下的是「不回读」）
3. 内存池按 size class 分组（best-fit 已能保护大区间，分组可进一步降低扫描成本）
