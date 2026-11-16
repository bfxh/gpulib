# 性能基线

> 全部读数：RTX 4060 Ti（显存带宽理论值 288 GB/s），vector add（读 a + 读 b + 写 out = 12 B/元素），
> 20 次迭代，预热 3 次。

## P1.1（2026-11-17）：workgroup 64 → 256

| n | workgroup 64 | **workgroup 256** | 变化 |
|---:|---:|---:|---:|
| 1 M | 631.6 GB/s | **842.7 GB/s** | +33%（L2 内，纯缓存命中） |
| 4 M | 259.9 GB/s | 244.1 GB/s | −6%（噪声量级） |
| 16 M | 247.3 GB/s | **253.7 GB/s** | +2.6%（理论 **88.1%**） |

16 M 档从理论带宽的 85.9% 提到 **88.1%**。1 M 档的 842.7 GB/s 远超显存带宽，是
12 MB（3 × 4 MB）全落在 32 MB L2 里的正常现象，不能当作显存带宽读数。

正确性：`vector_add` DIFF = 0（groups 由 64 组变 16 组，`4096/256`）。

## P1（2026-11-17）：descriptor 复用 + 命令批处理

- descriptor set 按 buffer id 组合缓存，不再每次 dispatch 分配/释放
- 多次 `dispatch` 累积进同一 command buffer，`sync()` 时一次 submit + fence
- dispatch 之间插 `SHADER_WRITE → SHADER_READ|SHADER_WRITE` 屏障
- `upload`/`download` 前先 `flush()` 累积命令

| n | P0.5 | P1 | 提升 |
|---:|---:|---:|---:|
| 1 M | 148.1 GB/s | 631.6 GB/s | 4.3× |
| 4 M | 176.7 GB/s | 259.9 GB/s | 1.47× |
| 16 M | 226.0 GB/s | 247.3 GB/s | 1.09× |

## P0.5（2026-11-17）：device-local + staging —— 23.8×

P0 把所有 buffer 放在 `HOST_VISIBLE`（系统内存），GPU 计算走 PCIe，9.5 GB/s 封顶。
项目既有做法（`driftnet/src/gpu.rs`、`coop*.rs`、`wino.rs`、`dp4a.rs`）一直是
「STORAGE = 显存 + `MAP_READ` staging 中转」——P0 丢掉这一层是实现退步。

| n | P0（host-visible） | P0.5（device-local） | 提升 |
|---:|---:|---:|---:|
| 1 M | 8.5 GB/s | 148.1 GB/s | 17.4× |
| 4 M | 9.2 GB/s | 176.7 GB/s | 19.2× |
| 16 M | 9.5 GB/s | 226.0 GB/s | 23.8× |

## 三值路径（第一条非浮点 kernel）

`kernels/trit_dot.wgsl`：三值乘法完全用二进制位运算，不碰浮点单元。

```text
dot = popc(a+ & b+) + popc(a- & b-) - popc(a+ & b-) - popc(a- & b+)
```

- 布局对齐 `driftnet/trit-grad/src/gpu_tern.rs` 的 `Pack`：pos/neg 双位平面，每 32 trit 一个 u32
- 读数：32768 trit（1024 个 u32），CPU 109 = GPU 109
- NVIDIA 上走 `LOP3` + `POPC`

## 剩余优化（按预期收益）

1. **常驻显存**：对齐 `trit-grad/src/gpu/tern_resident.rs` 的「不再上传/读回」，只传增量
2. int8 定点路径：对齐 `driftnet/src/dp4a.rs` 的 `dot4I8Packed`
3. 纯二进制 kernel（1 bit/元素）：掩码、汉明距离、bitset 集合运算
4. 内存子分配（pool）：减少 `vkAllocateMemory` 次数，P1 里每个 buffer 仍独立分配
