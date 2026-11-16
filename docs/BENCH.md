# 性能基线

> 全部读数：RTX 4060 Ti（显存带宽理论值 288 GB/s），vector add（读 a + 读 b + 写 out = 12 B/元素），
> workgroup 64，20 次迭代，预热 3 次。

## P1（2026-11-17）：descriptor 复用 + 命令批处理

**改动**

- descriptor set 按 buffer id 组合缓存，不再每次 dispatch 分配/释放
- 命令批处理：多次 `dispatch` 累积进同一 command buffer，`sync()` 时一次 submit + fence
- dispatch 之间插入 `SHADER_WRITE → SHADER_READ|SHADER_WRITE` 屏障（保证 kernel 间数据依赖）
- `upload`/`download` 前先 `flush()` 累积命令，避免命令缓冲状态冲突

**读数**

| n | P0.5 | **P1** | 提升 |
|---:|---:|---:|---:|
| 1 M | 148.1 GB/s | **631.6 GB/s** | 4.3× |
| 4 M | 176.7 GB/s | **259.9 GB/s** | 1.47× |
| 16 M | 226.0 GB/s | **247.3 GB/s** | 1.09× |

- 1 M 档超过显存理论值：12 MB（3 × 4 MB）全落在 4060 Ti 的 32 MB L2 里，属正常现象
- **16 M 档 247.3 GB/s = 理论带宽的 85.9%**，vector add 已接近这个形状的上限

**正确性复验**（批处理改变了提交语义，必须重测）

- `examples/vector_add`：DIFF = 0
- `examples/trit_dot`：CPU 109 = GPU 109

## P0.5（2026-11-17）：device-local + staging —— 23.8×

P0 把所有 buffer 放在 `HOST_VISIBLE`（系统内存），GPU 计算走 PCIe，9.5 GB/s 封顶。
而项目既有做法（`driftnet/src/gpu.rs`、`coop*.rs`、`wino.rs`、`dp4a.rs`）一直是
「STORAGE = 显存 + `MAP_READ` staging 中转」——P0 丢掉这一层是实现退步。

修正：`create_buffer` 改 `DEVICE_LOCAL` + `TRANSFER_SRC|TRANSFER_DST`（找不到时退回
host-visible）；`upload`/`download` 走一块按 2 的幂增长的 host-visible staging，复用不重建。

| n | P0（host-visible） | P0.5（device-local） | 提升 |
|---:|---:|---:|---:|
| 1 M | 8.5 GB/s | 148.1 GB/s | 17.4× |
| 4 M | 9.2 GB/s | 176.7 GB/s | 19.2× |
| 16 M | 9.5 GB/s | 226.0 GB/s | 23.8× |

## 三值路径（与 f32 并列的第一条非浮点 kernel）

`kernels/trit_dot.wgsl`：三值乘法完全用二进制位运算实现，不碰浮点单元。

```text
dot = popc(a+ & b+) + popc(a- & b-) - popc(a+ & b-) - popc(a- & b+)
```

- 布局与 `driftnet/trit-grad/src/gpu_tern.rs` 的 `Pack` 一致：pos/neg 双位平面，每 32 trit 一个 u32
- 读数：32768 trit（1024 个 u32），CPU 109 = GPU 109
- NVIDIA 上走 `LOP3` + `POPC`

## 剩余优化（按预期收益）

1. workgroup 64 → 256（减少 workgroup 组数、提高 occupancy）
2. **常驻显存**：对齐 `trit-grad/src/gpu/tern_resident.rs` 的「不再上传/读回」，只传增量
3. int8 定点路径（对齐 `driftnet/src/dp4a.rs` 的 `dot4I8Packed`）
4. 二进制 kernel（1 bit/元素）：掩码、汉明距离、bitset 集合运算
