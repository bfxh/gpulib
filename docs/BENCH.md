# 性能基线

## P0.5（2026-11-17）：device-local + staging —— 23.8× 提升

**背景**：P0 把所有 buffer 放在 `HOST_VISIBLE`（系统内存），GPU 计算走 PCIe，9.5 GB/s 封顶。
而项目既有做法（`driftnet/src/gpu.rs`、`coop*.rs`、`wino.rs`、`dp4a.rs`）一直是
「STORAGE = 显存 + `MAP_READ` staging 中转」。P0 丢掉了这一层，属于实现退步，不是设计选择。

**修正**：

- `create_buffer` 改 `DEVICE_LOCAL` + `TRANSFER_SRC | TRANSFER_DST`（找不到时退回 host-visible）
- `upload` / `download` 走一块按 2 的幂增长的 host-visible staging（对应 `gpu.rs` 的 staging 模式）
- staging 复用，不每次重建；`Drop` 里统一释放

**读数**（RTX 4060 Ti，理论带宽 288 GB/s，workgroup 64，20 次迭代）

| n | P0（host-visible） | P0.5（device-local） | 提升 |
|---:|---:|---:|---:|
| 1 M | 8.5 GB/s | **148.1 GB/s** | 17.4× |
| 4 M | 9.2 GB/s | **176.7 GB/s** | 19.2× |
| 16 M | 9.5 GB/s | **226.0 GB/s** | 23.8× |

16 M 档达到理论带宽的 **78.5%**——vector add 是「读 2 写 1」，这个区间已是合理上限。

**正确性**：`examples/vector_add` n = 4096，与 CPU 参考 **DIFF = 0**（修改后复验未退化）。

## P1 剩余优化（按预期收益）

1. descriptor set 复用：P0 每次 dispatch 分配/释放，改为按 buffer 组合缓存
2. command buffer 批处理：多次 dispatch 一次 submit，而非每次 fence 等待
3. workgroup 64 → 256
4. **常驻显存**：对齐 `trit-grad/src/gpu/tern_resident.rs` 的「不再上传/读回」思路——
   把权重/中间结果长期留在显存，只传增量

## P0（2026-11-17）：初始基线（已被 P0.5 取代）

| n | 用时 | 有效带宽 | 单次延迟 |
|---:|---:|---:|---:|
| 1 M | 0.0283 s | 8.5 GB/s | 1.413 ms |
| 4 M | 0.1049 s | 9.2 GB/s | 5.245 ms |
| 16 M | 0.4044 s | 9.5 GB/s | 20.221 ms |
