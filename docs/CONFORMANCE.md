# gpulib conformance

单一入口，避免“README / 证据文档手写测试数，和实际跑出来的不一致”这种口径漂移。

## 入口

Windows（pwsh 7），Vulkan fallback：

```powershell
pwsh scripts/conformance.ps1
```

Windows（pwsh 7），CUDA 后端：

```powershell
pwsh scripts/conformance-cuda.ps1
```

Trit 融合 IR / q8 / conv epilogue：

```powershell
pwsh scripts/conformance-trit.ps1
```

Linux / macOS，Vulkan fallback：

```bash
bash scripts/conformance.sh
```

两端都做同一件事：

1. `cargo test --release -p <backend> --tests -- --list` 统计当前集成测试数；
2. `cargo test --release -p <backend> --tests -- --test-threads=1` 串行跑全部 GPU 测试（不编译 examples）；
3. 把结果写到 `target/conformance*.json` 和 `target/conformance*.log`；
4. 失败时返回非零退出码。

CUDA 入口在无 NVIDIA/CUDA 的机器上会明确 skip，不会假绿；`tests` 只统计实际枚举到的 case。

如果 `target` 所在磁盘满了，可把日志/摘要换到别的盘：

```powershell
$env:GPULIB_CONFORMANCE_DIR='C:\Users\lbx13\gpulib-conformance'
pwsh scripts/conformance.ps1
```

## 为什么串行

多个 integration test 进程会各自创建 Vulkan 设备；并行跑既慢，又可能在显存/驱动状态上互相干扰。`GPU_LOCK` 只能串行同一进程内的测试，不能跨进程。`--test-threads=1` 是入口层的兜底。

## 输出

`target/conformance.json`（Vulkan）：

```json
{
  "git": "8344ce3",
  "cargo": "cargo 1.99.0",
  "tests": 63,
  "passed": true,
  "log": "target/conformance.log",
  "finished_at": "2026-11-28T..."
}
```

`target/conformance-cuda.json`（CUDA）：

```json
{
  "backend": "cuda",
  "git": "8344ce3",
  "cargo": "cargo 1.99.0",
  "tests": 3,
  "passed": true,
  "log": "target/conformance-cuda.log",
  "finished_at": "2026-11-29T..."
}
```

`tests` 是 `--list` 的实测数，不是文档里手写的数。以后 README / 证据文档引用测试数，直接抄这个 JSON。

`target/conformance-trit.json`（Trit 融合）：

```json
{
  "backend": "trit",
  "git": "8344ce3",
  "cargo": "cargo 1.99.0",
  "tests": 53,
  "passed": true,
  "log": "target/conformance-trit.log",
  "finished_at": "2026-11-29T..."
}
```

当前 Trit 53 项 = 18 个 lowering 单元测试 + 1 个 fusion_cuda + 2 个 fusion_q8_cuda + 1 个 fusion_cse_cuda + 1 个 fusion_ir_cuda + 8 个 conv_fusion_cuda + 1 个 conv_chain_cuda + 3 个原有 dot 测试 + 2 个 gemv_cuda + 2 个 gemm_cuda + 2 个 gemm_epilogue_cuda + 12 个 ir_cuda（ir_add_cuda / ir_gemm_cuda / ir_shared_cuda / ir_shared_gemm_cuda / ir_shared_gemm_epilogue_cuda / ir_gemv_cuda 的 i32 + epilogue / ir_conv_cuda / ir_conv_tiled_cuda / ir_conv_tiled_vec4_cuda / ir_conv_tiled_vec4_pair_cuda / ir_vec_cuda）。

## 后续

- 正确性 case 仍分散在 `acceptance.rs`、`trit_kernels_all.rs` 等；下一步把它们抽成共享 case 表，让 CUDA/HIP/Metal/CANN 跑同一套。
- 性能读数不进 conformance（避免机器噪声把正确性门变成性能门）；单独用 `bench_*` 示例。
