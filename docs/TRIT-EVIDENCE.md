# 三进制 GPU 计算：证据链

> 2026-11-17 · RTX 4060 Ti · Windows · `ash 0.38`（Vulkan 1.3.281）· 驱动 616.92
> 全部数字可用仓库内示例复现，命令见文末。
>
> **修订（2026-11-17）**：修复了交错布局的正确性缺陷（负项恒为 0），所有受影响的
> 数字已重测。详见文末「交错布局的正确性修复」。

## 一句话结论

三值权重（{-1, 0, +1}）在 Vulkan compute 上，对比 int8：

| 场景 | 加速比 | 说明 |
|---|---:|---|
| **decode**（batch=1） | **2.14×** | 带宽受限，权重无复用 |
| **prefill**（batch=8） | **3.97×** | 接近数据量比 |
| **prefill**（batch=32~64） | **4.72×** | 超过数据量比，ALU 优势显现 |

以上都是 **trit 相对 int8** 的比值。在此之上，还有两项针对 kernel **结构**的
优化（与精度无关，改的是并行划分）：

| 场景 | 优化 | 结果 |
|---|---|---:|
| decode（GEMV） | warp 协作（subgroupAdd） | **4.95×**（616 GB/s） |
| prefill（GEMM） | split-K S=8 | **2.80×**（2142 GMAC/s） |

第 1~4 级用**标准 Vulkan compute + naga** 得到；第 3.5 级的 warp 协作需要
`subgroupAdd`，而 WGSL 前端不支持 `enable subgroups`，于是用 `crates/spv-gen`
直接构造 SPIR-V 生成。

## 为什么可能更快

三值权重每个只需 **2 bit**（pos/neg 双位平面），int8 要 8 bit——**数据量差 4×**。
而 LLM 推理的 decode 阶段是内存带宽受限的，所以数据量直接换算成时间。

点积退化为位运算（乘法消失）：

```
Σ w_i · x_i = popc(wp & xp) + popc(wn & xn) − popc(wp & xn) − popc(wn & xp)
```

> 上式中 `wp`/`xn` 必须是**完整 32 位位图**（双数组布局）。若 pos/neg 交错进同一
> word，两个负项要先移位对齐（`xn << 1`、`xp >> 1`），否则恒为 0——见文末。

`popc` 一条指令处理 **32 个 trit**，而 int8 的 `dp4a` 只有 **4 路**——这是 8 倍的
指令效率差，在算力受限时额外叠加收益。

## 证据链（四级，逐级引入真实复杂度）

### 第 1 级：纯带宽上界 — 6.86×

只做「读 + 归约」，不引入激活与累加。同样 6710 万参数：

| 路径 | 数据量 | 耗时 | 带宽 |
|---|---:|---:|---:|
| int8（8 bit/参数） | 67.1 MB | 0.598 ms | 112.3 GB/s |
| **trit（2 bit/参数）** | **16.8 MB** | **0.087 ms** | **192.6 GB/s** |

数据量比 4.00×，时间比 **6.86×**（超过数据量比，因为 int8 的解包 ALU 更重）。

> **口径警告**：上表是单次 `dispatch + sync` 口径，0.087 ms 里有约 60 µs 是提交
> 开销。同一 kernel 走批处理口径（N=32）是 **0.019 ms / 902.2 GB/s**——这才是
> 4.2 MB 级权重全命中 L2 时的真实读带宽。后文所有「占上界百分之多少」都以
> **902.2 GB/s** 为分母，不要用 192.6。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_trit_bw`

### 第 2 级：完整 GEMV — 2.14×

引入激活读取、乘加、输出写回（`y = W·x`，M=4096 K=4096）：

| 路径 | 权重 | 耗时 | 带宽 | 相对 int8 |
|---|---:|---:|---:|---:|
| int8 | 16.8 MB | 0.216 ms | 77.6 GB/s | 1.00× |
| **trit 双数组** | **4.2 MB** | **0.099 ms** | **42.5 GB/s** | **2.19×** |
| trit 交错 | 4.2 MB | 0.101 ms | 41.5 GB/s | 2.14× |
| trit swizzle | 4.2 MB | 0.109 ms | 38.6 GB/s | 1.99× |
| trit tiling | 4.2 MB | 0.143 ms | 29.2 GB/s | 1.51× |

比第 1 级大幅缩水——因为 GEMV 每线程读一整行权重（1 KB），相邻线程地址跨 1 KB，
**不 coalesced**。

**修复后的结论变化**：双数组（2.19×）反超交错（2.14×）。交错省下的是 warp 内
合并收益，代价是每 word 两条移位指令；在带宽受限的 GEMV 里，这笔交换并不划算。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemv`

### 第 2.5 级：批处理口径 — 2.14× 是最坏情况

上面所有数字都是 `dispatch + sync` 配对测的，也就是每次测量都付一次提交开销。
实测这笔开销约 50~60 µs（见 `bench_overhead`），而 GEMV 的理论计算只要
22.7 µs——**单次口径下固定开销占掉一半以上，把两种精度的差距压扁了**。

LLM 推理是连续多步，不会每步同步。把 N 次 dispatch 累积、一次提交：

| N | trit µs/次 | int8 µs/次 | 加速比 | trit 相对自身单次 |
|---:|---:|---:|---:|---:|
| 1 | 96.40 | 215.10 | 2.23× | 1.00× |
| 4 | 46.55 | 167.18 | 3.59× | 2.07× |
| 16 | 34.71 | 155.74 | 4.49× | 2.78× |
| 32 | 33.16 | 152.87 | **4.61×** | 2.91× |
| 64 | 32.08 | 137.37 | 4.28× | 3.01× |

**结论：批处理口径下三进制优势约 4.3~4.6×，接近数据量比（4.00×）。**
2.14× 是「每步都同步」这一最坏情况下的数字，不应作为推理场景的预期值。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemv_pipeline`
>              `cargo run --release -p gpulib-vulkan --example bench_overhead`

### 第 3 级：两个负结果（边界）

| 方案 | 结果 | 原因 |
|---|---:|---|
| 访存 swizzle（32 行一组转置） | 1.99× ❌ | 改善 warp 内合并，但破坏**线程内局部性**；权重 4.2 MB 全在 L2，顺序预取更值钱 |
| workgroup tiling（32 KB 共享内存） | 1.51× ❌ | **GEMV 里每个权重只被用一次**——复用前提不成立，只是多一次拷贝 + 16 次 barrier |

这两个负结果说明了同一件事：**GEMV 没有复用可挖**，改访存布局无效。

### 第 3.5 级：warp 协作 — 4.95×（改并行划分，而不是布局）

两个负结果说明「改权重排列」无效。真正有效的是改**并行划分**：不再让一个线程
算一整行，而是让**一个 warp 协作算一行**——lane 读该行的 lane、lane+32、
lane+64、lane+96 四个 word，warp 内 32 个线程每次迭代正好覆盖连续 32 word
（128 字节），完全合并；最后 `subgroupAdd` 归约，lane 0 写回。

`subgroupAdd` 需要 `enable subgroups`，WGSL 前端拒绝，所以用 naga IR 直接构造
`OpGroupNonUniformIAdd` 生成 SPIR-V（`examples/subgroup_gemv.rs`）。

批处理 N=32 口径（M=K=4096，权重 4.2 MB）：

| 方案 | µs/次 | 有效带宽 | 占真实上界(902.2) |
|---|---:|---:|---:|
| 双数组（每线程一行） | 33.67 | 124.6 GB/s | 13.8% |
| **warp 协作（subgroupAdd）** | **6.81** | **616.0 GB/s** | **68.3%** |
| 真实纯读上界 | 4.66 | 902.2 GB/s | 100% |

**4.95× 加速**，正确性 4096 行全部与标量参考一致。访存效率从 14% 提到 68%，
距上界仍有 1.46× 空间。

**那 1.46× 是什么**：kernel 内置「只读不乘」变体（2 popc/word）做对照——砍掉
一半 popc 只快 3.3%（6.80 → 6.57 µs），所以 **ALU 不是瓶颈**；只读变体仍只有
637.9 GB/s（上界 902.2），差距来自 `subgroupAdd` 的 warp 内归约：K=4096 时每
线程只处理 4 个 word（约 12 条计算指令），5 步 shuffle 占约 30%。K 更大时归约
会自然摊薄。

> 命令：`cargo run --release -p gpulib-vulkan --example subgroup_gemv`

### 第 4 级：prefill（batch>1）— 4.72×

batch>1 时多个激活共享同一份权重，复用出现（M=4096 K=4096）：

| batch | int8 | trit | 时间比 | trit 每输出 |
|---:|---:|---:|---:|---:|
| 1 | 0.325 ms | 0.107 ms | 3.02× | 26.2 ns |
| 8 | 0.978 ms | 0.246 ms | 3.97× | 7.5 ns |
| 16 | 1.756 ms | 0.403 ms | 4.36× | 6.1 ns |
| 32 | 3.326 ms | 0.713 ms | 4.66× | 5.4 ns |
| **64** | **6.698 ms** | **1.419 ms** | **4.72×** | **5.4 ns** |

**超过数据量比（4.00×）**，因为权重 4× 复用 + `popc` 的 8 倍指令效率叠加。

每输出成本：
- int8：79 → 26 ns（3.0×，纯复用）
- trit：26 → **5.4 ns**（4.8×，复用 + ALU）

**饱和点**：batch=32 → 64 时 4.66× → 4.72×，不再提升。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemm_batch`

### 第 4.5 级：prefill 的并行度问题 — split-K 2.80×

第 4 级那个 4.72× 是 trit 相对 int8 的比值。但 GEMM 的**绝对**性能还有很大
空间：单行版只有 776 GMAC/s。这一级先定位瓶颈，再逐条试方案。

**诊断**：把激活读取换成常量（其余指令流完全相同），batch=64 时从 1.359 ms
降到 0.648 ms——**43~52% 的时间花在读激活上**，不是 ALU。

于是先后试了四条路，全部为负，且归因一致：

| 方案 | 结果 | 根因 |
|---|---:|---|
| shared memory 广播 | 0.62× | 32 KB 把每 SM 占用压到 2~3 个 workgroup |
| 线程粗化（R=4） | 0.25× | 线程数 ÷4；`acc[]` 动态索引降级 local memory |
| 寄存器级标量（16 个） | 0.69× | 线程数 ÷4（local memory 已解决，仍慢） |
| 编译器 pass（u32 域累加） | −1.03% | ALU 本来就不是瓶颈 |

四条都错在同一个方向：**它们都在减少指令数，代价是减少线程数。**

正确的方向是反过来——**提高并行度**。把 K 切成 S 段，`M×S` 个线程并行算部分
和，最后一趟小 kernel 归约（partial 4~16 MB，约 1% 开销）：

| S | 单行版 | split-K | 提升 | split-K GMAC/s |
|---:|---:|---:|---:|---:|
| 1 | 1.423 ms | 1.438 ms | 0.99× | 746 |
| 2 | 1.414 ms | 0.843 ms | 1.68× | 1273 |
| 4 | 1.393 ms | 0.798 ms | 1.75× | 1346 |
| **8** | 1.401 ms | **0.501 ms** | **2.80×** | **2142** |
| 16 | 1.294 ms | 0.620 ms | 2.09× | 1731 |

**在 M=4096 下 S=8 是峰值**：`M×S = 32768` 线程接近占满 GPU。S=16 回落——
归约数据涨到 16 MB，且每段只剩 8 个 word，循环开销开始占比。

但这个峰值**随 M 变化**（见下节），不能把 S=8 写死。

> **一个被推翻的数字**：诊断时把「不读激活」的 1658 GMAC/s 当上限，但 S=8 跑出
> 了 2142。那个 1658 只是**单行版并行度下**的吞吐，不是硬件上限。所有「上限」
> 都必须说清是在什么并行度下测的。

**形状普适性**：换 5 个形状重测（batch=64）：

| M | K | 最佳 S | 提升 | 线程数 |
|---:|---:|---:|---:|---:|
| 4096 | 4096 | 8 | 2.64× | 32768 |
| **1024** | 4096 | **16** | **7.09×** | 16384 |
| 512 | 4096 | 16 | 5.43× | 8192 |
| 4096 | 2048 | 8 | 3.47× | 32768 |
| 4096 | 1024 | 8 | 2.59× | 32768 |

三条规律：

1. **M 越小，收益越大**——M=1024 时单行版只有 1024 个线程（约占容量 1.5%），
   几乎完全空转；split-K 拉到 16384 后拿到 7.09×
2. **最佳 S 与 M 反比**，饱和点都落在 16k~32k 线程：`S ≈ clamp(32768 / M, 1, 16)`
3. **K 变小后收益略降**（每段 word 少，循环与归约开销占比上升），但仍在 2.5× 以上

S=1 在所有形状都是 0.96~0.99×，把归约开销量在 1~4%。

这条与第 3.5 级是同一个规律的两个实例：

| 优化 | 并行度变化 | 结果 |
|---|---|---:|
| GEMV warp 协作 | 每行 1 → 32 线程（×32） | **4.95×** |
| GEMM split-K | M → M×8（×8） | **2.80×** |
| GEMM 寄存器级 | ÷4 | 0.69× |
| GEMM 线程粗化 | ÷4 | 0.25× |

**在这块卡上（M=4096 这类规模只占 GPU 容量约 6%），并行度是第一决定因素**，
比 load 条数、ALU、local memory 都重要。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemm_diag`
>              `cargo run --release -p gpulib-vulkan --example bench_splitk`

## ternary 专用路径（2-popc）没有收益

如果激活也二值化（x ∈ {-1,+1}，故 `xn = ~xp`），通用公式可以代数消项：

```
|wp&~xp| = |wp| − |wp&xp|
|wn&~xp| = |wn| − |wn&xp|

Σ = 2·(popc(wp&xp) − popc(wn&xp)) + |wn| − |wp|
```

`|wp|`、`|wn|` 是每行常量，可预计算。每 word 的 `popc` 从 **4 次降到 2 次**。
这是 Platinum 所说的「ternary 专用路径」——省掉的两次来自「激活无 0」这一额外
约束，而不是权重位宽。

实测（M=K=4096，权重 4.2 MB）：

| 场景 | 通用 4-popc | 专用 2-popc | 加速比 |
|---|---:|---:|---:|
| GEMV batch=1 | 0.097 ms | 0.095 ms | 1.02× |
| GEMM batch=8 | 0.244 ms | 0.235 ms | 1.04× |
| GEMM batch=32 | 0.722 ms | 0.704 ms | 1.03× |
| GEMM batch=64 | 1.466 ms | 1.419 ms | 1.03× |

**结论：ALU 减半买不到东西。** GEMV 里 90 µs 的固定派发开销压死一切——权重缩到
0.3 MB（本应全在 L2、理论 1.6 µs）仍是 0.093 ms。GEMM 里瓶颈在带宽与调度。
ALU 从来不是本机的瓶颈，所以第二次 popc 的节省无处兑现。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemv_bin`
>              `cargo run --release -p gpulib-vulkan --example bench_gemm_bin`

## 为什么 batch>1 是关键

| | GEMV（batch=1） | GEMM（batch=8+） |
|---|---|---|
| 每个权重被读 | 1 次 | 1 次 |
| 每个权重被用 | **1 次** | **batch 次** |
| 复用机会 | 无 | 有 |
| 访存优化 | 无效（两个负结果） | 有效 |

这对应 LLM 推理的两个阶段：**decode 是带宽受限**（2.14×），
**prefill 是算力受限**（4.72×）。

## 复现

```bash
cd gpulib

# 1) 纯带宽上界：6.86×
cargo run --release -p gpulib-vulkan --example bench_trit_bw

# 2) 完整 GEMV：2.19× 双数组 / 2.14× 交错
cargo run --release -p gpulib-vulkan --example bench_gemv

# 3) prefill batch 曲线：最高 4.72×
cargo run --release -p gpulib-vulkan --example bench_gemm_batch

# 4) ternary 专用路径（2-popc）对照：约 1.03×
cargo run --release -p gpulib-vulkan --example bench_gemv_bin
cargo run --release -p gpulib-vulkan --example bench_gemm_bin

# 5) warp 协作 GEMV（subgroupAdd，走自研 spv-gen）：4.95×
cargo run --release -p gpulib-vulkan --example subgroup_gemv

# 6) GEMM 并行度诊断 + split-K 曲线：峰值 2.80×
cargo run --release -p gpulib-vulkan --example bench_gemm_diag
cargo run --release -p gpulib-vulkan --example bench_splitk
```

全部 63 项当前 Vulkan 集成测试（含交错布局回归测试）：

```bash
cargo test --release
```

## 局限（必须说清）

1. **合成数据，不是真实模型**。权重是构造的位模式，激活是常数。真实模型有分布差异
   （尤其激活的稀疏性），端到端数字会低于这里。
2. **三值权重需要训练**。不是把已有 fp16 模型量化就行——BitNet 类方法要从头训练或
   做 QAT。本项目只验证「推理侧硬件效率」，不涉及训练。
3. **部分 kernel 用了自研 SPIR-V 后端**。第 3.5 级的 warp 协作依赖 `subgroupAdd`，
   而 WGSL 前端不支持 `enable subgroups`，所以由 `crates/spv-gen` 直接构造 naga
   IR 生成 SPIR-V（绕开前端）。其余 kernel 仍是标准 WGSL + naga。cooperative
   matrix 仍只支持 16×16，未使用。
4. **单卡单尺寸**。M=4096 K=4096 是中等规模；更大/更小的形状可能表现不同。
5. **批处理不等于异步流水线**。第 2.5 级的 4.3~4.6× 来自「N 次累积、一次提交」，
   末尾仍要等待完成；真正的异步（CPU 与 GPU 重叠、多帧流水）可能更高，本仓库未测。

## 交错布局的正确性修复（2026-11-17）

交错布局把 pos/neg 塞进同一个 word（`POS_MASK = 0xAAAA_AAAA` = bit 2i+1，
`NEG_MASK = 0x5555_5555` = bit 2i）。两个掩码不相交，所以直接写

```wgsl
acc += popc(wp & xp) + popc(wn & xn) - popc(wp & xn) - popc(wn & xp);
```

时，`wp & xn` 与 `wn & xp` **恒为 0**，两个负项永久失效。正确写法必须先把 neg
位平面对齐到 pos 位：

```wgsl
- popc(wp & (xn << 1u)) - popc(wn & (xp >> 1u))
```

**为什么长期没被发现**：基准里的权重与激活都填 `0xAAAA_AAAA`（全 +1），此时
`wn`、`xn` 恒为 0，错误项恰好消失，结果看起来正确。最小反例「权重全 +1 × 激活
全 -1」在修复前给出 0，期望 -32。

影响 4 个 kernel：`gemv_trit_iw`、`gemv_trit_sw`、`gemv_trit_tile`、
`gemm_trit_batch`。修复后上表所有数字已重测，代价是每 word 两条移位指令
（交错 2.28× → 2.14×，prefill 5.23× → 4.72×）。

回归测试：`crates/backend-vulkan/tests/trit_layout.rs`。

## KV cache：下一个战场（2026-11-17）

权重侧已经压到底（4.95× / 2.88×）。按 SPARTA 的结论，长上下文时 decode 的瓶颈
会从权重流量转向 **KV-cache 流量**。这一节量化 KV 侧的空间，并说明为什么三进制
在 attention 上只在特定阶段有效。

### 带宽空间：5.5~11×

典型 KV 规模（32 层 × 32 头 × 2048 seq × 128 dim = 2.68 亿元素）：

| 格式 | 数据量 |
|---|---:|
| int8（对照） | 268 MB |
| trit（2 bit） | 67 MB |

纯读取（`bench_kv_bw`）：

| 口径 | int8 | trit | 时间比 |
|---|---:|---:|---:|
| 单次 | 2.214 ms | 0.486 ms | 4.56× |
| 批处理 N=32 | 2.174 ms | 0.396 ms | **5.49×** |

批处理口径超过数据量比（4.00×），因为 int8 侧的解包 ALU 更重。换算到真实 fp16
KV（16 bit，是 int8 的 2 倍数据量），时间比约 **5.5~11×**。

### 但 attention 的算术强度分两个阶段

QK^T 的瓶颈取决于一次算多少个 query：

| 阶段 | Q 形状 | MAC 数 | 读 K | 算术强度 | 瓶颈 |
|---|---|---:|---:|---:|---|
| prefill | 2048×128 | 5.4e8 | 64 KB | **4200 MAC/byte** | 算力 |
| decode | 1×128 | 2.6e5 | 64 KB | **4 MAC/byte** | 带宽 |

本机平衡点约 `11 TMAC/s ÷ 900 GB/s ≈ 12 MAC/byte`。

- **prefill 的 QK^T 极度算力密集**（4200 ≫ 12）：三进制的 popc 路径（实测约
  2 TMAC/s）打不过 fp16 FMA（约 11 TMAC/s），**三进制在这里是劣势**
- **decode 的 QK^T 带宽受限**（4 < 12）：这才是三进制 KV 的主场

这正是 SPARTA 说的 **phase-aware**——同一个 attention，两个阶段要用不同策略。
把 prefill 的数字套到 decode 上会得到完全错误的结论。

### 两个前提，都还没验证

1. **KV 必须超出 L2**。上面的 5.5~11× 是在 268 MB 规模测的。若 KV 只有几 MB、
   全在 32 MB L2 内，优势会像 GEMV 那次（权重缩到 0.3 MB 后仍是 0.093 ms）一样
   大幅缩水。
2. **Q 三值化的精度代价未知**。两边都是三值才能用纯 `popc`，但 attention 对 Q
   敏感，合成数据测不出掉点，必须在真实模型上验证。

### decode 规模实测：4.52×

用真实 decode 形状跑了一次 QK^T（`bench_kv_qk`）：

- Q 1×128，K = 32 heads × 32768 seq × 128 dim
- M = 1,048,576，d = 128
- trit 33.6 MB / int8 134.2 MB（都超出 32 MB L2）

| 口径 | int8 | trit | 时间比 |
|---|---:|---:|---:|
| 单次 | 0.718 ms | 0.205 ms | 3.51× |
| 批处理 N=16 | 0.659 ms | 0.146 ms | **4.52×** |

换算到真实 fp16 KV：**4.5~9.0×**。与纯读的 5.49× 基本一致，说明 attention 的
点积计算没有破坏带宽优势——这是 KV 章节的核心验证。

**这不是「未优化」，而是显存带宽上限**。补测了显存带宽曲线（`bench_mem_bw`）：

| trit 数据量 | 批处理带宽 | 相对 288 GB/s |
|---:|---:|---:|
| 2.1 MB | 277 GB/s | 96% |
| 4.2 MB | 445 GB/s | 155% |
| 8.4 MB | 652 GB/s | 226% |
| 16.8 MB | 837 GB/s | 291% |
| **33.6 MB** | **176 GB/s** | **61%** |
| 67.1 MB | 168 GB/s | 58% |

L2 内（≤16.8 MB）能跑到 837 GB/s，**一旦超过约 32 MB 的 L2 就骤降到 176 GB/s**。
decode QK^T 的 33.6 MB 正落在断崖之后，230 GB/s 已是显存带宽的 80%——到顶了，
warp 协作没有空间。要再提只能减少数据量，而三值 2 bit 已是最低位宽。

> 提醒：不要把 L2 内的带宽当作「上界」去对比超 L2 的场景——两者差 5 倍，会得出
> 「还有 4 倍空间」的错误结论（本项目就踩过这个坑）。

### 尚未做的

- softmax 与 AV：A 是连续值，三进制帮不上，只能靠 KV 读取的带宽收益来摊
- 完整 attention kernel
- prefill 阶段的三进制 attention——算术强度 4200 MAC/byte，popc 打不过 fp16 FMA，
  已知是劣势，不应在那里投入

> 命令：`cargo run --release -p gpulib-vulkan --example bench_kv_bw`

## 为什么不用 NPU（2026-11 实测）

本机另有一块 Intel AI Boost（NPU 3720：INT8 13.11 TOPS、FP16 6.55 TOPS）。
实测结论：**NPU 吃不到三进制的核心收益**，因为它没有 kernel 提交接口。

NPU 只能经 graph extension API 把整张图交给 UMD 编译器，且仅支持静态 shape、
FP16/INT8 逐元素布局——**2-bit 位平面无法表达**。同尺寸（N=K=4096）矩阵乘：

| 设备 / 权重 | batch=1 | batch=64 | batch=256 |
|---|---:|---:|---:|
| NPU / 三进制 | 1.599 ms | 2.156 ms | 7.104 ms |
| NPU / 随机 int8 | 1.862 ms | 2.622 ms | 9.493 ms |
| iGPU / 三进制 | 1.389 ms | 1.949 ms | 4.205 ms |
| **4060 Ti / trit 位平面** | **0.101 ms** | **1.419 ms** | — |

两点值得记下：

1. **NPU 上三进制确实略快**（+16% / +22% / +34%，随 batch 增大），但来源是 ALU 侧
   强度削减（1/3 权重为零 + 值域极窄），不是带宽。同样的对照在 iGPU 上只有 +4%、
   CPU 上是负的——**只有 NPU 的编译器吃到了这个优化**。
2. **decode 的 17× 差距里有 8× 是存储格式造成的**（2-bit 打包 4.2 MB vs f16 33.5 MB），
   这部分 NPU 永远拿不到。

所以本机的取舍是：三进制走 Vulkan（4060 Ti / iGPU），NPU 留给低功耗常驻小模型。
若目标之一是「摆脱 NVIDIA」，**iGPU 才是答案**（batch=1024 达 1045 GMAC/s，
是 NPU 峰值的 1.7×），不是 NPU。完整数据见 `docs/NPU-NOTES.md`。

## 相关文档

| 文档 | 内容 |
|---|---|
| `docs/BENCH.md` | 全部性能读数（含 11 项正结果、9 项负结果） |
| `crates/spv-gen` | 自研 SPIR-V 层：读写 / def-use / 类型 / 控制流 / 改写 / 自动 pass |
| `docs/NPU-NOTES.md` | NPU 实测：为什么图级加速器拿不到三进制收益 |
| `docs/MEMORY-REUSE.md` | 复用范围分析（thread/warp/block/grid） |
| `docs/TRIT-DRIVER.md` | 三进制驱动栈方案（对比 gpu-unlock） |
| `docs/COOPMAT.md` | 张量核能力探测（15 种组合） |
