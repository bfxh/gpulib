# gpulib

自研的跨平台 GPU **计算**库——替代 wgpu 的探索。compute-only，薄抽象层 + 多原生后端。

> 目前只实现了 Vulkan 后端（Windows / Linux 全厂商）。Metal（macOS）与 CANN（昇腾）
> 留了接口，尚未实现。详见文末「后续路线」。

## 三进制：核心结果

三值权重（{-1, 0, +1}）在 Vulkan compute 上，对比 int8：

| 场景 | 加速比 |
|---|---:|
| decode（batch=1） | **2.14×** |
| prefill（batch=8） | **3.97×** |
| prefill（batch=32~64） | **4.72×** |

> 上表是「每步同步」口径（最坏情况）。连续提交、不逐步同步时，decode 的
> trit/int8 比值升到 **4.3~4.6×**，接近数据量比。详见证据链第 2.5 级。

原因：三值权重只需 **2 bit/参数**（int8 要 8 bit），数据量差 4×；且点积退化为
`popc` 位运算（一条指令处理 32 个 trit，`dp4a` 只有 4 路）。

全部用**标准 Vulkan compute + naga** 得到——没有自定义后端、warp shuffle、
cooperative matrix。完整证据链（含两个负结果）见
**[docs/TRIT-EVIDENCE.md](docs/TRIT-EVIDENCE.md)**。

```bash
# 复现三组读数
cargo run --release -p gpulib-vulkan --example bench_trit_bw      # 6.86× 纯带宽上界
cargo run --release -p gpulib-vulkan --example bench_gemv         # 2.19× 完整 GEMV
cargo run --release -p gpulib-vulkan --example bench_gemm_batch   # 4.72× prefill
```

## 为什么

wgpu 的四个问题，以及本库对应的做法：

| wgpu 的问题 | 本库的做法 |
|---|---|
| 构建/依赖重（wgpu-core + hal + naga + 验证层） | 只绑一个原生 API 绑定 crate（`ash`），不引入 wgpu 栈 |
| 驱动/硬件兼容差（单一后端硬扛所有厂商） | 多后端设计：Vulkan 覆盖 Win/Linux，Metal 覆盖 macOS，CANN 覆盖昇腾 |
| 性能被抽象层压平 | 直接构造命令缓冲；同 kernel 实测比 wgpu 快 **11.2%** |
| API 难用、调优不透明 | 面向 compute 的薄 API：`Buffer` + `Kernel` + `Dispatch`，无图形概念 |

**当前读数**：依赖 **18 包**（wgpu 侧 106 包）；同 `conv_tiled.wgsl` 同规模，
gpulib **6777 GFLOPS** vs wgpu **6090 GFLOPS**（同张 4060 Ti）。

## 快速开始

```bash
cd /d/KF/gpulib

# 全部验收：集成测试 71 项，约 6 秒（需要可用的 Vulkan 驱动）
cargo test -q --release -p gpulib-vulkan

# 真实负载：driftnet 的三值全连接层（CPU 参考对照）
cargo run --release -p gpulib-vulkan --example fc

# 真实负载：driftnet 的核心卷积（419 行 WGSL，原样迁移）
cargo run --release -p gpulib-vulkan --example conv_tiled

# 真实负载：SWD 排序 + 差值（迁移自 trit-grad，值/索引 DIFF = 0）
cargo run --release -p gpulib-vulkan --example swd

# 四条数据路径
cargo run --release -p gpulib-vulkan --example vector_add   # f32
cargo run --release -p gpulib-vulkan --example trit_dot     # 三值 → popcount
cargo run --release -p gpulib-vulkan --example bit_hamming  # 纯二进制 1 bit/元素
cargo run --release -p gpulib-vulkan --example int8_dot     # int8 dp4a

# 性能与对照
cargo run --release -p gpulib-vulkan --example coopmat_probe     # 张量核支持矩阵（本机 15 种组合）
cargo run --release -p gpulib-vulkan --example bench_chain       # 三层 conv 链：激活驻留 -33.7%
cargo run --release -p gpulib-vulkan --example bench_conv        # 6777 GFLOPS
cargo run --release -p gpulib-vulkan --example bench_conv_wgpu   # 同 kernel 的 wgpu 对照
cargo run --release -p gpulib-vulkan --example bench_conv_quant  # 端到端：量化回读 -67.3%
```

## 架构

```text
+------------------------------------------------------+
|  examples/：验收与基准（每个 kernel 都有 CPU 参考对照）   |
+------------------------------------------------------+
|  kernels/：*.wgsl + 预编译 *.spv（naga 只在生成阶段用）  |
+------------------------------------------------------+
|  crates/core：Device / Buffer / Kernel / Pipeline      |
|               （trait 定义，仅依赖 bytemuck + thiserror）|
+------------------------------------------------------+
|  crates/backend-vulkan：ash 0.38 实现                   |
+------------------------------------------------------+
```

**关键取舍：不做跨后端着色器翻译。** 每个后端写自己的 kernel（Vulkan = WGSL → SPIR-V，
Metal = MSL，昇腾 = AscendC）。wgpu 的 naga 跨编译路线是它最重、特性最受限的根源。

## 库 API

`crates/core/src/lib.rs`：

| 方法 | 说明 |
|---|---|
| `create_buffer(len)` / `destroy_buffer(buf)` | 显式生命周期（常驻语义，不会自动回收） |
| `upload(buf, &[u8])` / `upload_many(&[(buf, &[u8])])` | 单条 / 批量上传（批量合并成一次提交） |
| `download(buf) -> Vec<u8>` | 回读（多线程 memcpy） |
| `compile(&Kernel) -> PipelineId` | 编译内核（按 `bindings` 类型建 descriptor layout） |
| `dispatch(pipeline, &[buffers], groups)` | 累积命令（`sync` 时统一提交） |
| `sync()` | 提交并等待 |
| **`download_q8(buf, scale) -> Vec<i8>`** | **内置量化：回读量 1/4，-87% 回读时间** |
| **`download_f16(buf) -> Vec<f32>`** | **内置 fp16 打包：回读量 1/2，64 MB -61.6%（无需 scale）** |
| `upload_q8(buf, &[i8], scale)` | 对称接口（当前实现有负结果，见下） |

`BindingKind::Storage` / `Uniform` 两种绑定。

## 能力清单（全部有 CPU 参考对照）

| kernel | 内容 | 验收 |
|---|---|---|
| `vector_add` | f32 elementwise | DIFF = 0，16 M 档 253.7 GB/s（理论 88.1%） |
| `trit_dot` | 三值点积 → `popc` 四象限 | CPU 109 = GPU 109 |
| `bit_hamming` | 纯二进制 1 bit/元素 | CPU 65450 = GPU 65450 |
| `int8_dot` | 硬件 `dot4I8Packed` | CPU 839303 = GPU 839303 |
| **`fc`** | **driftnet 三值全连接层（原样迁移）** | **DIFF = 0，误差 1.9e-6** |
| **`conv_tiled`** | **driftnet 核心卷积 419 行（tile + 2x 上采样融合）** | **DIFF = 0，误差 5.7e-6** |
| `quantize_q8` / `dequantize_q8` | f32 ↔ int8 量化 | 误差 ≤ scale/2 |
| **`pack_f16`** | **f32 → fp16 打包（2 个装进 1 个 u32）** | **ε = 0.63，64 MB 回读 −61.6%** |
| **`swd_sort` / `swd_diff`** | **SWD 排序 + 差值（迁移自 trit-grad）** | **值/索引 DIFF = 0，loss 相对误差 3.6e-6** |

性能摘要：`vector_add` 16 M 档达理论带宽 88.1%；`conv_tiled` 大尺寸 **6777 GFLOPS**
（FP32 峰值 30.8%，计算密度 920 FLOP/byte，属正常区间）；端到端 conv+量化回读
**15.94 ms**（原 48.78 ms，**-67.3%**）。

完整读数见 [`docs/BENCH.md`](docs/BENCH.md)。

## 负结果（写下来是为了不再重走）

| 尝试 | 结果 | 教训 |
|---|---|---|
| staging 用 `HOST_VISIBLE`（系统内存） | 带宽只有 9.5 GB/s | 计算 buffer 必须 `DEVICE_LOCAL`，传输走 staging |
| staging 缺 `HOST_CACHED` | 回读 4 MB 要 33 ms | `HOST_VISIBLE\|HOST_COHERENT` 不等于 CPU 读写都快 |
| 假设 staging 落在 reBAR 显存 | 排除 `DEVICE_LOCAL` 后无改善 | 归因错了，真因是 `HOST_CACHED` |
| 持久映射（只 map 一次） | 回读 44.43 → 46.73 ms | map/unmap 不是瓶颈 |
| 分块流水线（双 cmd buffer + 双 fence） | 回读只 -7%，多 150 行 | 收益不足，已回退 |
| `upload_q8`（int8 上传 + GPU 反量化） | 4 MB **+64.8%**，64 MB **+37.6%** | 反量化 kernel 的 dispatch+sync 开销盖过传输节省 |
| `FC` 的 CPU 参考按 `[batch][rows][words]` 索引 | 恰好一半不一致 | FC 权重按 batch 共享（`rb = r0 * p.words`） |
| 用 `sed` 提取 kernel 时截到 `out[base+7u]` 之前 | WGSL 解析失败 | 提取范围要包含函数闭合括号 |

## 后续路线

1. **Metal 后端**（macOS）——**骨架已就位**：`crates/backend-metal` 是完整的 `Device`
   trait 实现（全部返回 `Unimplemented`），`src/lib.rs` 顶部有 gpulib → Metal 的逐项
   映射表和 6 条与 Vulkan 的关键差异（统一内存、无 descriptor set、运行时编译 MSL、
   无 push constant、`dispatchThreadgroups` 语义、fence 更轻）。接入真机时按表填即可。
2. **CANN 后端**（华为昇腾）——**骨架已就位**：`crates/backend-cann` 里是完整的
   `Device` trait 实现（全部返回 `Unimplemented`），`src/lib.rs` 顶部有 gpulib → ACL 的
   逐项映射表和 4 条与 Vulkan 的关键差异（无运行时着色器编译、UB/L1 内存层级、
   无 descriptor set、fp16 优先）。接入真机时按表填即可。
3. **更多 kernel 迁移**——`CONV_TILED` 变体、SWD、上采样
4. ~~异步 dispatch~~ —— **已完成**：`dispatch` 只累积命令、`sync` 统一提交；
   多 kernel 场景 **-48.9%**（1.20 → 0.61 ms），见 `docs/BENCH.md`

## 目录结构

```text
gpulib/
├── Cargo.toml            workspace
├── crates/
│   ├── core/             Device/Buffer/Kernel/Pipeline trait（18 包依赖）
│   └── backend-vulkan/   ash 实现 + examples（验收与基准）
├── kernels/              *.wgsl 源 + *.spv 预编译产物
└── docs/
    ├── DESIGN.md         架构、后端矩阵、分阶段路线
    └── BENCH.md          全部性能读数与负结果
```

## 相关

- `driftnet/crates/driftnet/src/gpu.rs`——本库的需求来源（wgpu 版实现）
- `driftnet/crates/trit-grad/src/gpu/tern_resident.rs`——「常驻显存、不再上传/读回」的思路来源
- `driftnet/crates/driftnet/src/dp4a.rs`——int8 `dot4I8Packed` 布局来源
