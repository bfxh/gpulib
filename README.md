# gpulib · Rust GPU 计算库

把一批数据送到显卡，运行计算内核，再读回结果。`gpulib` 封装了这些步骤，可以用来做向量运算、卷积和三值权重推理。这个仓库版本提供的是计算接口，窗口和画面呈现不在这套接口里。

[运行示例](#快速开始) · [库 API](#库-api) · [后端支持情况](docs/BACKENDS.md)

## 先看你的设备

| 环境 | 建议先试 | 能确认什么 |
| --- | --- | --- |
| 有 Vulkan 计算驱动 | 查询设备能力，再跑集成测试 | 设备是否可用、计算结果与 CPU 参考是否一致 |
| NVIDIA CUDA | 先跑 PTX `vector_add`，再比较单流和双流 | 驱动能否执行内核，以及这份负载能否重叠执行 |
| Metal、CANN、HIP | 查看后端矩阵 | 这些后端目前是框架，不能据此认定能运行上述示例 |

后端负责把命令交给驱动，计算内核决定每个线程做什么。双 CUDA 流曾在特定测试中测到 2.00×，不代表换一份负载也会翻倍。下面的三值测试用的是 Vulkan，比较对象是 int8。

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

# Vulkan 集成测试 63 项（`scripts/conformance.ps1` / `conformance.sh`）
cargo test -q --release -p gpulib-vulkan

# CUDA 后端：PTX vector_add 正确性 + Graph + 双 stream 重叠 + 启动延迟
cargo test -q --release -p gpulib-cuda --test vector_add
cargo test -q --release -p gpulib-cuda --test graph
cargo run --release -p gpulib-cuda --example bench_cuda_stream_overlap
cargo run --release -p gpulib-cuda --example bench_cuda_graph
cargo run --release -p gpulib-cuda --example bench_cuda_graph_chain
cargo run --release -p gpulib-cuda --example bench_cuda_fusion
cargo run --release -p gpulib-cuda --example bench_launch_latency

# Trit 融合 IR -> CUDA PTX
cargo test -p gpulib-trit --test fusion_cuda
cargo test -p gpulib-trit --test fusion_q8_cuda
cargo test -p gpulib-trit --test conv_fusion_cuda
cargo run --release -p gpulib-trit --example bench_ir_fusion
cargo run --release -p gpulib-trit --example bench_conv_tiled
pwsh scripts/conformance-trit.ps1

# 当前设备能力（Caps）
cargo run --release -p gpulib-vulkan --example inspect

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
|  kernels/：*.wgsl + *.spv + *.ptx（按后端分开，不翻译）  |
+------------------------------------------------------+
|  crates/core：Device / Stream / Event / Buffer / Caps  |
|               （trait 定义，仅依赖 bytemuck + thiserror）|
+------------------------------------------------------+
|  backend-vulkan  | backend-cuda | backend-hip         |
|  backend-cann    | backend-metal                         |
+------------------------------------------------------+
```

**关键取舍：不做跨后端着色器翻译。** 每个后端写自己的 kernel（Vulkan = WGSL → SPIR-V，
NVIDIA = PTX，AMD = HIP C++/HSACO，Metal = MSL，昇腾 = AscendC）。wgpu 的 naga
跨编译路线是它最重、特性最受限的根源。

## 库 API

`crates/core/src/lib.rs`：

| 方法 | 说明 |
|---|---|
| `caps() -> Caps` | 当前已启用的能力（设备/队列/push constant/coopmat…） |
| `create_stream() -> Box<dyn Stream>` | 独立命令流；`Stream::dispatch/submit/wait/sync`，轮询 1–2 个 compute queue |
| `create_buffer(len)` / `destroy_buffer(buf)` | 显式生命周期（常驻语义，不会自动回收） |
| `upload(buf, &[u8])` / `upload_many(&[(buf, &[u8])])` | 单条 / 批量上传（批量合并成一次提交） |
| `download(buf) -> Vec<u8>` | 回读（多线程 memcpy） |
| `compile(&Kernel) -> PipelineId` | 编译内核（按 `bindings` 类型建 descriptor layout；同 kernel 复用） |
| `destroy_pipeline(id)` | 显式释放 pipeline / layout（长跑按 shape 编译时用） |
| `dispatch(pipeline, &[buffers], groups)` | 累积命令（`sync` 时统一提交） |
| `sync()` | 提交并等待 |
| **`download_q8(buf, scale) -> Vec<i8>`** | **内置量化：回读量 1/4，-87% 回读时间** |
| **`download_f16(buf) -> Vec<f32>`** | **内置 fp16 打包：回读量 1/2，64 MB -61.6%（无需 scale）** |
| `upload_q8(buf, &[i8], scale)` | 对称接口（当前实现有负结果，见下） |

`BindingKind::Storage` / `Uniform` 两种绑定。

## Trit 融合与 kernel（原型）

`crates/trit/src/fusion.rs` 是最小融合 IR：把 `Add/Sub/Mul/Relu` 表达式树 lowering
成一个 CUDA PTX kernel，减少 launch 和中间 buffer。

```rust
use gpulib_trit::fusion::ElementwiseExpr;

let expr = ElementwiseExpr::add(
    ElementwiseExpr::add(ElementwiseExpr::Input(0), ElementwiseExpr::Input(1)),
    ElementwiseExpr::Input(2),
);
let ptx = expr.lower_ptx("fused_add3", 3)?;
```

验收：`cargo test -p gpulib-trit --test fusion_cuda`（4096 元素 CPU 对照）。
`lower_ptx_q8` 生成 q8 输出（`clamp(round(x/scale)+zp, -128, 127)`），
`cargo test -p gpulib-trit --test fusion_q8_cuda` 对照 i8 结果。
`lower_ptx_via_ir` 把同一棵表达式树先降成通用 SIMT IR 再出 PTX，
`cargo test -p gpulib-trit --test fusion_ir_cuda` 用 `(a+b+c)*c` 做 4096 元素对照。
`lower_ptx_cse` / `lower_ptx_q8_cse` 对输入和重复子表达式做 CSE：
`(a+b)*(a+b)+c` 的全局 load 从 5 条降到 3 条；
`fusion_cse_cuda` 4096 元素 CPU 对照通过。

`crates/trit/src/ir.rs` 是更底层的通用 SIMT IR：显式 block/thread 映射、
`for` / `for_step` / `if`、全局/共享 load/store、warp `shfl.down`、
`bfe`、U32/I32/F32、`div` / `rem` / `and` / `shr` / `shl` / `popc` /
`max` / 比较，lowering 成一个 PTX entry。它已经能生成任意
pointwise/reduction kernel：
`tests/ir_add_cuda.rs` 用 IR 生成 4096 元素 vector_add，
`tests/ir_gemm_cuda.rs` 用 IR 生成 33×27×128 ternary GEMM（含 reduction 和
边界判断），`tests/ir_shared_cuda.rs` 验证 shared store/barrier/load，
`tests/ir_shared_gemm_cuda.rs` 用 `programs::ternary_gemm_shared` 生成
16×16 输出块、K 按 32 word 分块的 shared GEMM（33×27×2048），
`tests/ir_shared_gemm_epilogue_cuda.rs` 再接 f32 `scale/bias/ReLU` epilogue，
`tests/ir_gemv_cuda.rs` 用 `programs::ternary_gemv` / `_epilogue` 生成
warp-per-row GEMV（67×4096，i32 与 f32 两条），
`tests/ir_conv_cuda.rs` 用 `programs::conv2x_naive` 生成 packed i8 权重的
naive 2x 3×3 conv（4×4×8×8），`tests/ir_conv_tiled_cuda.rs` 用
`programs::conv2x_tiled` 把输入 tile 和权重搬进 shared（4×4×16×16），
`programs::conv2x_tiled_vec4` 再让每线程算 4 个连续输出，用两次
`ld.shared.v2.f32` 装输入条带、`st.global.v4.f32` 写回（8×4×16×16），
`programs::conv2x_tiled_vec4_pair` 做 8 oc/block、每线程 4 输出 × 2 oc
（16×4×16×16），
`tests/ir_vec_cuda.rs` 用 IR 的 `vec_load4` / `vec_store4` 生成
`ld.global.v4.f32` / `st.global.v4.f32` 的 vector_add，
十二条都与 CPU 一致。
设计边界和下一步见 [`docs/IR.md`](docs/IR.md)。

`crates/trit/src/gemv.rs` 是三值 GEMV：W/x 都是 pos/neg 双位平面，一个 warp
处理一行，lane 按 32 步长遍历 words，四次 `popc` 算点积，`shfl.sync.down`
归约后由 lane0 写 `i32`。`m` / `words` 走 params buffer，不烧进 PTX；
`cargo test -p gpulib-trit --test gemv_cuda` 用 67×4096 做 CPU 精确对照。
`lower_ptx_epilogue` 由 lane0 写 `max(acc*scale[row]+bias[row], 0)` 的 f32，
binding 增加到 8 个；同一测试文件覆盖 i32 与 f32 epilogue。
`cargo run --release -p gpulib-trit --example bench_gemv` 量 launch 开销：
1024/4096 行约 6.8/8.2 µs，16384 行 14.6 µs；小 shape 完全被 launch 盖住，
这不是 GEMM 级吞吐。同轮 epilogue 对照里小 m 在噪声内，16384 行约
15.8 µs（+7%），epilogue 不是主要成本。

`crates/trit/src/gemm.rs` 是三值 GEMM：W 行主序、X 列主序，均按 pos/neg
双位平面打包；16×16 输出 tile、线程一输出，一个线程循环 words 做四次 `popc`。
`m/n/words` 走 params buffer；`cargo test -p gpulib-trit --test gemm_cuda`
用 33×27×128（非 16 倍数边界）做 CPU 精确对照。
`lower_ptx_shared` 再按 32-word 分块，W 的 16 行和 X 的 16 列先协作搬进
shared（行跨度 33 word，避免 X 列线程 bank 冲突），要求 `k%1024==0`；
`gemm_cuda` 同时覆盖 global 和 shared 两条路径。
`lower_ptx_epilogue` 把 i32 累加结果转成
`max(acc * scale[row] + bias[row], 0)` 的 f32 输出，binding 增加到 8 个；
`lower_ptx_shared_epilogue` 把同一 epilogue 接到 shared tile 版；
`gemm_epilogue_cuda` 用 33×27×128 和 33×27×2048 做 CPU 对照。
`bench_gemm` 在 256/512/1024 方阵、K=4096 上：global 约
0.113–0.124 / 0.424–0.470 / 1.643–1.665 ms，shared 约 0.033–0.037 /
0.113–0.124 / 0.415–0.432 ms，shared/global 稳定在 **3.3–4.0×**；
shared+epilogue 与 shared 同量级，epilogue 基本免费。

`crates/trit/src/conv.rs` 是 conv epilogue 原型：2x 上采样 3×3、packed i8 权重、
`max((acc*scale+bias)*ga+gb, 0)` 全部在一个 PTX kernel 里。
`lower_ptx` 是一线程一输出像素的 naive 版；`lower_ptx_tiled` 用 16×16 输出 tile，
把输入 tile 和当前输出通道的权重搬进 shared memory。要求 `h/w` 是 16 的倍数。
`lower_ptx_tiled_vec4` 再进一步：一个 block 同时处理 4 个输出通道，64 个像素线程
各算 4 个连续输出，共 256 线程；4 个输出复用一条输入条带（两次
`ld.shared.v2.f32`），输出用 `st.global.v4.f32` 写回。要求 `cout` 是 4 的倍数。
`lower_ptx_tiled_vec4_oc8` 是 8 个输出通道、512 线程的备选版：
小尺寸略快，512×512 以上因占用率下降反而慢 8%–20%，默认不用。
`lower_ptx_tiled_vec4_oc8_pair` 用 256 线程、每线程 2 个 oc 的 8 累加器版本，
把同一条输入条带复用给第二个 oc；512×512 以上比 vec4 再快 **1.20–1.26×**。
`lower_ptx_tiled_vec4_oc8_pair_batch` 支持 batch-major 输入输出，grid z 为
`batch * cout/8`；batch=2 时每图比单图快 1.14×（512）/1.05×（1024），
batch=4/8 只是继续摊薄 launch，没有额外收益，batch=2 是甜点。
`examples/bench_conv_chain.rs` 把两层 pair kernel 串起来，L1 输出直接作为 L2 输入：
resident 0.036 ms、每层 sync 0.047 ms、CPU roundtrip 0.281 ms，
**不回读中间激活比 roundtrip 快 7.8×**；`tests/conv_chain_cuda.rs` 做两层 CPU 对照。
`cargo test -p gpulib-trit --test conv_fusion_cuda` 做 CPU 对照；
`cargo run --release -p gpulib-trit --example bench_conv_tiled [边长]` 对照
naive/tiled/vec4/oc8/pair；1024×1024 cout=8 cin=16 上 pair 比 tiled 快 **3.59×**。

## 多后端：每厂商一条独立路径

| 硬件 | crate | kernel | 状态 |
|---|---|---|---|
| NVIDIA | `gpulib-cuda` | PTX（CUDA driver JIT） | **真实可用**：vector_add 正确；Graph 1000 节点 **7.20×**；fused add3 大 n **1.36×**；双 stream 2.00×；Trit IR 生成 add3 / q8 / conv+bias+ReLU / 三值 GEMV+GEMM 均有 CPU 对照 |
| AMD | `gpulib-hip` | HIP C++ / HSACO | 骨架，等 AMD/ROCm 真机 |
| 华为昇腾 | `gpulib-cann` | AscendC / `.om` | 骨架，等昇腾真机 |
| Apple | `gpulib-metal` | MSL | 骨架，等 Apple 真机 |
| 跨厂商 fallback | `gpulib-vulkan` | SPIR-V | 可用；不做多 queue 性能承诺 |

CUDA 后端不经过 Vulkan：直接 `nvcuda` / `libcuda`，buffer 是 CUDA device memory，
`Stream` 是 CUDA stream，`Event` 是 CUDA event。AMD/Huawei/Apple 各自是独立 crate，
不共享 Vulkan 实现，也不假装在没有硬件的机器上通过。完整规则见
[`docs/BACKENDS.md`](docs/BACKENDS.md)。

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

> API v0.2 草案见 [`docs/API-V0.2-RFC.md`](docs/API-V0.2-RFC.md)；测试统一入口见
> [`docs/CONFORMANCE.md`](docs/CONFORMANCE.md)。

1. **CUDA 后端已落地**（NVIDIA）：PTX vector_add 正确；Graph 1000 节点 7.20×；
   fused add3 大 n 1.36×；双 CUDA stream 2.00×；下一步把 `trit_dot` / `gemv` / `gemm` /
   `conv_tiled` 的 PTX 版本接进来，并把 `KernelSource::Ptx` 接成 Trit IR 的 CUDA lowering 目标。
2. **AMD HIP 后端**（`crates/backend-hip`）——骨架已就位：`Device` trait 实现全部返回
   `Unimplemented`，模块文档写了 `hipMalloc` / `hipModuleLoadData` / `hipLaunchKernel` /
   `hipStreamCreate` 映射，以及 wavefront=64 / LDS / MFMA 与 NVIDIA 的差异。等 AMD/ROCm 真机。
3. **CANN 后端**（华为昇腾）——骨架已就位：`Device` trait 实现全部返回 `Unimplemented`，
   模块文档写了 ACL 映射和 AscendC / `.om` 的 AOT 约束。等昇腾真机。
4. **Metal 后端**（Apple）——骨架已就位：`Device` trait 实现全部返回 `Unimplemented`，
   模块文档写了统一内存、MSL 运行时编译、`dispatchThreadgroups` 等差异。等 Apple 真机。
5. **更多 kernel 迁移**——Vulkan 侧 `CONV_TILED` 变体、SWD、上采样；CUDA/其他后端按硬件排。
6. ~~异步 dispatch~~ —— **已完成**：`dispatch` 只累积命令、`sync` 统一提交；
   多 kernel 场景 **-48.9%**（1.20 → 0.61 ms），见 `docs/BENCH.md`

## 目录结构

```text
gpulib/
├── Cargo.toml            workspace
├── crates/
│   ├── core/             Device/Stream/Caps/Buffer/Kernel trait
│   ├── trit/             TritTensor + trit_dot 原型（CPU 参考 / GPU lowering）
│   ├── backend-vulkan/   ash 实现 + examples（验收与基准/跨厂商 fallback）
│   ├── backend-cuda/     CUDA driver API + PTX（NVIDIA 真后端）
│   ├── backend-hip/      HIP / ROCm 骨架（AMD）
│   ├── backend-cann/     CANN / ACL 骨架（昇腾）
│   ├── backend-metal/    Metal 骨架（Apple）
│   └── driver-shell/     特权驱动通道壳子（只要求签名，不接实现）
├── kernels/              *.wgsl/*.spv/*.ptx（按后端分开）
├── scripts/              conformance* / cuda_overlap_probe
└── docs/
    ├── BACKENDS.md       每厂商独立 backend 的规则与矩阵
    ├── DRIVER-CHANNEL.md 特权驱动通道：壳子、签名要求、后期阶段
    ├── DESIGN.md         架构、后端矩阵、分阶段路线
    ├── BENCH.md          全部性能读数与负结果
    ├── API-V0.2-RFC.md   Runtime API 草案
    └── CONFORMANCE.md    统一测试入口
```

## 相关

- `driftnet/crates/driftnet/src/gpu.rs`——本库的需求来源（wgpu 版实现）
- `driftnet/crates/trit-grad/src/gpu/tern_resident.rs`——「常驻显存、不再上传/读回」的思路来源
- `driftnet/crates/driftnet/src/dp4a.rs`——int8 `dot4I8Packed` 布局来源
