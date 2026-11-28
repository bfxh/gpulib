# gpulib 设计（暂名）

替代 wgpu 的跨平台 GPU **计算**库：薄抽象层 + 多原生后端，compute-only。

## 1. 为什么不继续用 wgpu（逐条对应痛点）

| wgpu 的问题 | 本库的做法 |
|---|---|
| 构建/依赖重（wgpu-core + hal + naga + 验证层，编译慢、拉一大堆 crate） | 每个后端只绑一个原生 API 绑定 crate（`ash` / `metal` / `cudarc` / CANN），不引入 wgpu-core/naga 全栈 |
| 驱动/硬件兼容差（单一后端硬扛所有厂商，遇到 quirk 只能绕） | 多后端：Vulkan 覆盖 Win/Linux 全厂商，Metal 覆盖 macOS，CANN 覆盖昇腾；可按厂商/驱动选后端 |
| 性能不达标（统一抽象把特性压平：coopmat、timestamp、pipeline cache 都受限） | 每个后端用原生能力（Vulkan cooperative matrix / CUDA tensor core / AscendC 融合算子） |
| API 难用、调优不透明（BindGroup/管线样板、看不到内部布局） | 面向 compute 的薄 API：`Buffer` + `Kernel` + `Dispatch`，没有图形概念；暴露 specialization、pipeline cache、timestamp query |

## 2. 目标 / 非目标

**目标**

- compute-only：GEMM、conv、elementwise、reduce、softmax/attention、量化矩阵乘
- 平台：Windows / Linux / macOS
- 厂商：NVIDIA（CUDA + Vulkan）、AMD（HIP + Vulkan）、Intel（Vulkan）、Apple（Metal）、华为昇腾（CANN）
- 性能：同一 kernel 不低于 wgpu 后端；Vulkan 路径目标 ≥ 1.2×
- 依赖：单个后端的编译依赖明显少于 wgpu

**非目标（第一年）**

- 图形管线 / 渲染
- 浏览器 / WebGPU
- 自动微分（留给上层框架）

## 3. 架构

```text
+------------------------------------------------------+
|  kernels：具体算子实现（gemm / conv / elementwise ...）  |
+------------------------------------------------------+
|  core：Device / Buffer / Kernel / Pipeline / Queue     |
|        （trait 定义，只依赖 std + bytemuck + thiserror） |
+------------------------------------------------------+
|  backend-vulkan | backend-cuda | backend-hip | backend-cann | backend-metal |
|      (ash)     |  (CUDA driver)|   (HIP)     |  (CANN-sys)  |     (metal)   |
+------------------------------------------------------+
```

core 不依赖任何图形栈；后端各自独立成 crate，可按平台/厂商按需编译（`cfg` + feature）。

## 4. 着色器策略（最关键的技术取舍）

**不做跨后端着色器翻译。** 那是 wgpu（naga）的路线，也正是它最重、特性最受限的根源。

- Vulkan：GLSL → SPIR-V（`shaderc` 或预编译产物入仓）
- Metal：MSL
- 昇腾：AscendC
- NVIDIA：CUDA C / PTX（当前 driver API 直接吃 PTX）
- AMD：HIP C++ → HSACO / code object

代价：同一算法要写 N 份 kernel；收益：每个后端都能用满平台特性，且失败可以按后端绕开。
一致性用「算法说明文件 + 各后端实现的对照测试」保证，而不是共享源码。

## 5. 分阶段

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0** | core trait + Vulkan 后端 + vector add | 与 CPU 参考 DIFF = 0；能跑通 init→upload→dispatch→readback |
| **P1** | GEMM（tile + shared memory） | 对照 wgpu 同尺寸 GEMM，GFLOPS 不低于 wgpu |
| **P2** | conv / elementwise / reduce，迁移 driftnet 的 kernel | 逐 kernel 对照 driftnet 现有 wgpu 输出，误差 < 1e-5 |
| **P3** | Metal 后端 | macOS 上跑通 P0~P2 的对照测试 |
| **P4** | CANN 后端（昇腾） | 需 Atlas 卡 + CANN SDK |
| **P5** | CUDA 后端（NVIDIA） | **最小闭环已落地**：PTX vector_add 正确；双 stream 2.01× |
| **P6** | HIP 后端（AMD） | 需 AMD/ROCm 真机；骨架已就位 |

## 6. 每个阶段的硬验收

1. **正确性**：整数结果与 CPU 参考逐元素相等；浮点相对误差 < 1e-5
2. **性质测试**：如 GEMM 结合律抽查、转置一致性、padding 不变量
3. **性能预算**：同 kernel 对照 wgpu，报告 GB/s 或 GFLOPS，退化不超过 5%
4. **负结果入册**：每个失败的优化方向写进 `docs/NEGATIVE.md`，不删记录

## 7. 风险

- **kernel 要写 N 份**：一致性靠对照测试，不靠共享源码；这是为性能付出的必要代价
- **昇腾生态封闭**：需要 Atlas 卡 + CANN SDK，本机无法验证，只能先留接口
- **macOS 的 LLM 性能天花板**：Metal 上大模型推理不如 CUDA，属平台限制
- **迁移成本**：driftnet 现有 7333 行 `gpu.rs` 需要逐步搬到新库，期间两套并存

## 8. 与现有代码的关系

- `driftnet/crates/driftnet/src/gpu.rs`（7333 行）是本库最好的**需求来源**：它已经是一个隐式后端层
- 迁移策略：先让 gpulib 提供与 `gpu.rs` 中 wgpu 用法一一对应的最小集合，再按 kernel 逐个替换
- `trit-wspace` 不用 wgpu，不受影响
