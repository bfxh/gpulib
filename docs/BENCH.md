# 性能基线

> 全部读数：RTX 4060 Ti（FP32 峰值约 22 TFLOPS，显存带宽 288 GB/s）。

## 与 wgpu 同 kernel 对照（2026-11-17）——gpulib 快 11.2%

同一份 `kernels/conv_tiled.wgsl`、同一规模（cin=cout=256、h=w=256、77.3 GFLOP/次）、同一张卡：

| 实现 | 每次 | GFLOPS | 相对 |
|---|---:|---:|---:|
| **gpulib（原生 Vulkan / ash）** | **11.41 ms** | **6777** | **1.00×** |
| wgpu 30（`examples/bench_conv_wgpu.rs`） | 12.69 ms | 6090 | 慢 11.2% |

差异来源：wgpu 需要 wgpu-core / wgpu-hal 的抽象层（资源跟踪、验证、间接派发），gpulib 直接
构造命令缓冲、自己管理 descriptor 与内存池。

**依赖对比**：gpulib 运行时 18 包（core + ash），wgpu 侧 `cargo tree` 106 包。
wgpu 只出现在 gpulib 的 `[dev-dependencies]`（对照程序用），不进运行时。

## 真实负载：CONV_TILED 大尺寸（2026-11-17）

driftnet 的核心卷积（`kernels/conv_tiled.wgsl`，419 行，原样迁移）。

| 项 | 值 |
|---|---|
| 规模 | cin=256, cout=256, h=w=256, batch=1 |
| workgroups | 2048（每 128 线程） |
| 每次 FLOP | 77.3 GFLOP（2·cout·h·w·cin·9） |
| 实测 | **11.41 ms/次｜6777 GFLOPS（6.78 TFLOPS）** |
| 相对 FP32 峰值 | **30.8%** |

计算密度 77.3 GFLOP / 84 MB ≈ 920 FLOP/byte → 计算密集，不受带宽限制。
对「tiled + `unpack4x8snorm` 量化权重解包 + 16 个 vec4 累加器」这种非 Tensor Core 的
f32 卷积，30.8% 属正常区间（cuDNN 的 f32 conv 通常 30~50%）。

**正确性**（同 kernel、最小尺寸）：`conv_tiled` DIFF = 0，最大误差 5.7e-6。

## 真实负载：FC 三值全连接（2026-11-17）

`kernels/fc.wgsl` 原样取自 driftnet，`examples/fc.rs` 用 CPU 参考对照：

- rows=64 cols=96 words=3 batch=2｜不一致 0｜最大误差 1.9e-6
- 踩坑：FC 权重按 batch 共享（`rb = r0 * p.words` 不含 batch 项），最初 CPU 参考按
  `[batch][rows][words]` 索引，导致恰好一半不一致。

## P3（2026-11-17）：批量上传 + HOST_CACHED 修复 —— 循环负载 37.88 → 5.17 ms（7.3×）

**诊断过程（前两次归因都错了，记下来）**

| 轮次 | 假设 | 结果 |
|---|---|---|
| ① | 「6 次 fence 是主开销」 | 批量上传后总时间没变（38.19 → 38.14 ms），推翻 |
| ② | 「staging 落在 reBAR 显存」 | 排除 DEVICE_LOCAL 后仍 36.21 ms，推翻 |
| ③ | 分段计时 | 回读 35.15 ms（93%） |
| ④ | 拆 map/memcpy/unmap | **memcpy 33.51 ms**，map/unmap 都是 0.00 |
| ⑤ | 根因：staging 缺 `HOST_CACHED` | 修复后 memcpy → 1.33 ms |

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| download 4 MB | 35.36 ms（0.1 GB/s） | **2.75 ms（1.5 GB/s）** |
| 循环负载每轮 | 37.88 ms | **5.17 ms** |

**教训**：`HOST_VISIBLE | HOST_COHERENT` 不等于 CPU 读写都快；缺 `HOST_CACHED` 的是
write-combined 内存，读回慢一个数量级。wgpu 用 `MemoryHints` 挡的正是这一类问题。

## P1.1（2026-11-17）：workgroup 64 → 256

| n | workgroup 64 | workgroup 256 | 变化 |
|---:|---:|---:|---:|
| 1 M | 631.6 GB/s | 842.7 GB/s | +33%（L2 内） |
| 4 M | 259.9 GB/s | 244.1 GB/s | −6%（噪声） |
| 16 M | 247.3 GB/s | **253.7 GB/s** | +2.6%（理论 **88.1%**） |

## P1（2026-11-17）：descriptor 复用 + 命令批处理

| n | P0.5 | P1 | 提升 |
|---:|---:|---:|---:|
| 1 M | 148.1 GB/s | 631.6 GB/s | 4.3× |
| 4 M | 176.7 GB/s | 259.9 GB/s | 1.47× |
| 16 M | 226.0 GB/s | 247.3 GB/s | 1.09× |

## P0.5（2026-11-17）：device-local + staging —— 23.8×

| n | P0（host-visible） | P0.5（device-local） | 提升 |
|---:|---:|---:|---:|
| 1 M | 8.5 GB/s | 148.1 GB/s | 17.4× |
| 4 M | 9.2 GB/s | 176.7 GB/s | 19.2× |
| 16 M | 9.5 GB/s | 226.0 GB/s | 23.8× |

## 数据路径（全部验收）

| 路径 | kernel | 硬件指令 | 验收 |
|---|---|---|---|
| f32 | `vector_add` | FP32 | DIFF = 0，253.7 GB/s |
| 三值 → 二进制位运算 | `trit_dot` | `LOP3`+`POPC` | CPU 109 = GPU 109 |
| 纯二进制 1 bit/元素 | `bit_hamming` | `LOP3`+`POPC` | CPU 65450 = GPU 65450 |
| int8 定点 | `int8_dot` | `dp4a` | CPU 839303 = GPU 839303 |

## 剩余优化

1. Metal 后端（macOS）/ CANN 后端（昇腾）
2. 传输与计算重叠（现在 upload → dispatch → download 串行）
3. 内存池按 size class 分组（现在首次适配，碎片化后可能退化）
