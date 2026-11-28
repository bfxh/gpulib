# gpulib 多厂商 backend 设计

目标不是“一个 Vulkan 跑所有卡”，而是 **每个厂商一条独立 backend**，共享 `gpulib-core`
的 `Device / Stream / Event / Buffer / Caps` 契约；Vulkan 只作为跨厂商 fallback，不是主力。

## 1. Backend 矩阵

| 厂商 / 硬件 | crate | 底层 API | kernel 格式 | 状态 |
|---|---|---|---|---|
| NVIDIA | `gpulib-cuda` (`backend-cuda`) | CUDA driver API（`nvcuda` / `libcuda`） | PTX | **真实可用**：PTX vector_add；Graph 1000 节点 7.20×；fused add3 大 n 1.36×；双 CUDA stream 2.00× |
| AMD | `gpulib-hip` (`backend-hip`) | HIP / ROCm（`amdhip64` / `libamdhip64`） | HIP C++ → HSACO / code object | 骨架，无 AMD 真机 |
| 华为昇腾 | `gpulib-cann` (`backend-cann`) | CANN / ACL | AscendC → `.om` | 骨架，无昇腾真机 |
| Apple | `gpulib-metal` (`backend-metal`) | Metal | MSL | 骨架，无 Apple 真机 |
| 跨厂商 fallback | `gpulib-vulkan` | Vulkan compute | SPIR-V | 真实可用；Windows NVIDIA 上多 queue 不重叠（见 `BENCH.md`） |
| Intel（可选） | 未来 `gpulib-sycl` | oneAPI / Level Zero | SYCL / SPIR-V | 暂不做；有真机再评估 |

## 2. 硬规则

1. **每个 backend 自己实现 `Device`**：内存、命令、stream、event、descriptor/参数绑定都在
   自己的 crate 里，不共享 Vulkan 的 command buffer / descriptor set。`gpulib-core` 只放 trait
   和通用类型。
2. **kernel 不跨厂商复用**。`KernelSource` 按后端区分：
   - Vulkan：`SpirV`（后续可加 `Glsl` 运行时编译）
   - NVIDIA：`Ptx`
   - AMD：`Hip`
   - 昇腾：`AscendC`
   - Apple：`Msl`

   同一份 Trit IR 可以 lowering 到多种格式，但不能把 SPIR-V 直接喂给 CUDA/HIP/CANN。
3. **能力必须可查**。`Caps` 至少报告：`device_name`、`api_version`、`multi_queue`、
   `max_workgroup`、`max_storage_buffer_range`、`subgroup_ops`、`f16/bf16/int8_dot`、
   `graph`。没有实现的能力必须 `false` 或 `Unimplemented`，不能“看起来支持”。
4. **conformance 按 backend 跑，不共用一套二进制**。同一组逻辑 case（vector_add /
   trit_dot / gemv / gemm）各自准备该后端的 kernel 产物；没有硬件就明确 skip，不刷绿。
5. **backend 之间不互相依赖**。`gpulib-cuda` 不依赖 `gpulib-vulkan`；`gpulib-hip` 不依赖
   CUDA。共享的只有 `gpulib-core` 和 Trit IR 的 lowering 规则。
6. **Vulkan 是 fallback，不是抽象层**。有 native backend 时优先 native；没有时回退 Vulkan，
   并在 `Caps`/日志里明确标注。

## 3. 每个后端的最小验收

所有 backend 都先过这四关，再谈性能：

1. `create_buffer` → `upload` → `download` 往返逐字节一致。
2. 一个 `vector_add` kernel 与 CPU 参考一致。
3. `Stream` 单流 dispatch / submit / wait 正确；`sync` 能等到。
4. 双 stream 重叠基准：至少记录真实数字；不达标就写“不达标”，不宣称并行。
5. 有 `graph=true` 的后端，再补一项固定 shape 的 capture/replay 对照；没有 graph 就明确 `false`。
6. 有 `fused` kernel 的后端，补一项“两次 launch vs 一次融合”对照；融合是可选能力，
   不要求每个后端立刻有。

NVIDIA 已过 1–6（`crates/backend-cuda/tests/vector_add.rs`、
`crates/backend-cuda/tests/graph.rs`、`crates/backend-cuda/tests/fused_add3.rs`、
`examples/bench_cuda_stream_overlap.rs`、`examples/bench_cuda_graph.rs`、
`examples/bench_cuda_fusion.rs`）。AMD/Huawei/Apple 在拿到真机前只保留接口，
不写假 kernel、不写假测试。

## 4. kernel/lowering 路线

```
Trit IR
  ├─ Vulkan lowering  → SPIR-V
  ├─ CUDA lowering    → PTX
  ├─ HIP lowering     → HIP C++ / HSACO
  ├─ CANN lowering    → AscendC / .om
  └─ Metal lowering   → MSL
```

第一版只做 `vector_add`、`trit_dot`、`gemv`、`gemm` 四个 case；每个后端先跑通自己的
`vector_add`，再谈 Trit。不要一开始就在 4 个后端上同时写完整 kernel 集。

## 5. 优先级

1. **NVIDIA CUDA**：本机唯一能真实验证的加速器后端；先把 PTX + Stream/Event 做稳。
2. **Vulkan**：继续作为跨厂商 fallback；不再为多 queue 重叠投入（CUDA 对照已证明
   Windows/WDDM 能重叠，问题在 Vulkan 路径）。
3. **AMD HIP / 华为 CANN / Apple Metal**：有真机再实现；没有硬件只保留骨架和映射表。
4. **Intel / 其他**：等真有卡再加，不提前写。

## 6. 特权驱动通道（超级后期）

`gpulib-driver-shell` 只是一个壳子：`SignedImage` + `DriverChannel` + `ShellChannel`，
`probe()` / `open()` 都返回 `SignatureRequired`，`DriverSession::submit()` 永远
`Unsupported`。它不执行 `ioctl`、不加载内核模块、不做签名校验。

完整边界和阶段见 [`DRIVER-CHANNEL.md`](DRIVER-CHANNEL.md)。这条线不属于当前
用户态 backend 主线，也不应为了“绕过 CUDA driver API”提前打开。
