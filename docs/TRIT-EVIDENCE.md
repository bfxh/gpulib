# 三进制 GPU 计算：证据链

> 2026-11-17 · RTX 4060 Ti · Windows · `ash 0.38`（Vulkan 1.3.281）· 驱动 616.92
> 全部数字可用仓库内示例复现，命令见文末。

## 一句话结论

三值权重（{-1, 0, +1}）在 Vulkan compute 上，对比 int8：

| 场景 | 加速比 | 说明 |
|---|---:|---|
| **decode**（batch=1） | **2.28×** | 带宽受限，权重无复用 |
| **prefill**（batch=8） | **4.22×** | 达到数据量比 |
| **prefill**（batch=32~64） | **5.23×** | 超过数据量比，ALU 优势显现 |

全部用**标准 Vulkan compute + naga** 得到——没有自定义后端、没有 warp shuffle、
没有 cooperative matrix。

## 为什么可能更快

三值权重每个只需 **2 bit**（pos/neg 双位平面），int8 要 8 bit——**数据量差 4×**。
而 LLM 推理的 decode 阶段是内存带宽受限的，所以数据量直接换算成时间。

点积退化为位运算（乘法消失）：

```
Σ w_i · x_i = popc(wp & xp) + popc(wn & xn) − popc(wp & xn) − popc(wn & xp)
```

`popc` 一条指令处理 **32 个 trit**，而 int8 的 `dp4a` 只有 **4 路**——这是 8 倍的
指令效率差，在算力受限时额外叠加收益。

## 证据链（四级，逐级引入真实复杂度）

### 第 1 级：纯带宽上界 — 6.69×

只做「读 + 归约」，不引入激活与累加。同样 6710 万参数：

| 路径 | 数据量 | 耗时 | 带宽 |
|---|---:|---:|---:|
| int8（8 bit/参数） | 67.1 MB | 0.607 ms | 110.5 GB/s |
| **trit（2 bit/参数）** | **16.8 MB** | **0.091 ms** | **185.0 GB/s** |

数据量比 4.00×，时间比 **6.69×**（超过数据量比，因为 int8 的解包 ALU 更重）。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_trit_bw`

### 第 2 级：完整 GEMV — 2.28×

引入激活读取、乘加、输出写回（`y = W·x`，M=4096 K=4096）：

| 路径 | 权重 | 耗时 | 带宽 | 相对 int8 |
|---|---:|---:|---:|---:|
| int8 | 16.8 MB | 0.215 ms | 78.1 GB/s | 1.00× |
| trit 双数组 | 4.2 MB | 0.098 ms | 42.7 GB/s | 2.19× |
| **trit 交错** | **4.2 MB** | **0.094 ms** | **44.6 GB/s** | **2.28×** |

比第 1 级大幅缩水——因为 GEMV 每线程读一整行权重（1 KB），相邻线程地址跨 1 KB，
**不 coalesced**。

**关键优化：交错存储**。把 pos/neg 从两个数组合进一个 word（每 word 16 个 trit，
偶数位 pos、奇数位 neg），时间从 1.81× 提升到 2.28×。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemv`

### 第 3 级：两个负结果（边界）

| 方案 | 结果 | 原因 |
|---|---:|---|
| 访存 swizzle（32 行一组转置） | 2.09× ❌ | 改善 warp 内合并，但破坏**线程内局部性**；权重 4.2 MB 全在 L2，顺序预取更值钱 |
| workgroup tiling（32 KB 共享内存） | 1.57× ❌ | **GEMV 里每个权重只被用一次**——复用前提不成立，只是多一次拷贝 + 16 次 barrier |

这两个负结果说明了同一件事：**GEMV 没有复用可挖**，改访存布局无效。

### 第 4 级：prefill（batch>1）— 5.23×

batch>1 时多个激活共享同一份权重，复用出现（M=4096 K=4096）：

| batch | int8 | trit | 时间比 | trit 每输出 |
|---:|---:|---:|---:|---:|
| 1 | 0.293~0.314 ms | 0.104~0.112 ms | 2.67~2.85× | 25~27 ns |
| 8 | 0.960~0.998 ms | 0.228~0.233 ms | 4.22~4.29× | 6.9~7.1 ns |
| 16 | 1.777 ms | 0.378 ms | 4.71× | 5.8 ns |
| 32 | 3.271~3.296 ms | 0.630~0.646 ms | 5.07~5.19× | 4.8~4.9 ns |
| **64** | **6.669~6.716 ms** | **1.273~1.283 ms** | **5.23~5.26×** | **4.9 ns** |

**超过数据量比（4.00×）**，因为权重 4× 复用 + `popc` 的 8 倍指令效率叠加。

每输出成本：
- int8：71~77 → 25.4 ns（2.8×，纯复用）
- trit：25~27 → **4.9 ns**（5.2×，复用 + ALU）

**饱和点**：batch=32 → 64 时 5.19× → 5.23×，不再提升。

> 命令：`cargo run --release -p gpulib-vulkan --example bench_gemm_batch`

## 为什么 batch>1 是关键

| | GEMV（batch=1） | GEMM（batch=8+） |
|---|---|---|
| 每个权重被读 | 1 次 | 1 次 |
| 每个权重被用 | **1 次** | **batch 次** |
| 复用机会 | 无 | 有 |
| 访存优化 | 无效（两个负结果） | 有效 |

这对应 LLM 推理的两个阶段：**decode 是带宽受限**（24.6 场景 2.28×），
**prefill 是算力受限**（5.23×）。

## 复现（三条命令）

```bash
cd gpulib

# 1) 纯带宽上界：6.69×
cargo run --release -p gpulib-vulkan --example bench_trit_bw

# 2) 完整 GEMV：2.28×
cargo run --release -p gpulib-vulkan --example bench_gemv

# 3) prefill batch 曲线：最高 5.23×
cargo run --release -p gpulib-vulkan --example bench_gemm_batch
```

全部 71 项正确性测试：

```bash
cargo test --release
```

## 局限（必须说清）

1. **合成数据，不是真实模型**。权重是构造的位模式，激活是常数。真实模型有分布差异
   （尤其激活的稀疏性），端到端数字会低于这里。
2. **三值权重需要训练**。不是把已有 fp16 模型量化就行——BitNet 类方法要从头训练或
   做 QAT。本项目只验证「推理侧硬件效率」，不涉及训练。
3. **未使用自定义后端**。当前受 naga 限制：`enable subgroups` 不可用、
   cooperative matrix 只支持 16×16。自研 SPIR-V 后端可能进一步提升。
4. **单卡单尺寸**。M=4096 K=4096 是中等规模；更大/更小的形状可能表现不同。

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
| **4060 Ti / trit 位平面** | **0.094 ms** | **1.273 ms** | — |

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
| `docs/NPU-NOTES.md` | NPU 实测：为什么图级加速器拿不到三进制收益 |
| `docs/MEMORY-REUSE.md` | 复用范围分析（thread/warp/block/grid） |
| `docs/TRIT-DRIVER.md` | 三进制驱动栈方案（对比 gpu-unlock） |
| `docs/COOPMAT.md` | 张量核能力探测（15 种组合） |
