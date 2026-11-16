# 性能基线

## P0（2026-11-17）

**环境**

- GPU：NVIDIA GeForce RTX 4060 Ti（显存带宽理论值 288 GB/s）
- 后端：`gpulib-vulkan`（ash 0.38，Vulkan 1.1，compute only）
- kernel：vector add（`out[i] = a[i] + b[i]`），workgroup 64
- 计时：同步 dispatch（内部 fence 等待），20 次迭代，预热 3 次

**读数**

| n | 用时 | 有效带宽 | 单次延迟 |
|---:|---:|---:|---:|
| 1 M | 0.0283 s | 8.5 GB/s | 1.413 ms |
| 4 M | 0.1049 s | 9.2 GB/s | 5.245 ms |
| 16 M | 0.4044 s | 9.5 GB/s | 20.221 ms |

有效带宽按 12 字节/元素计（读 a + 读 b + 写 out）。

**诊断：只用到理论带宽的 3.3%**

主因是**内存类型**，不是 dispatch 开销：P0 的所有 buffer 都用
`HOST_VISIBLE | HOST_COHERENT`（系统内存），GPU 计算时经 PCIe 访问，上限约 10~12 GB/s。
VRAM（`DEVICE_LOCAL`）才有 288 GB/s。这是 P0 刻意的简化（便于上传/回读），现在有了实测依据。

**P1 优化清单（按预期收益排序）**

1. `DEVICE_LOCAL` buffer + staging 中转：计算在显存，传输走 host-visible staging。预期 10~20×
2. descriptor set 复用：P0 每次 dispatch 分配/释放，改为按 buffer 组合缓存
3. command buffer 批处理：多次 dispatch 一次 submit，而非每次 fence 等待
4. workgroup 调大（64 → 256）减少 workgroup 组数

**正确性**

- `examples/vector_add`：n = 4096，与 CPU 参考逐元素 **DIFF = 0**
