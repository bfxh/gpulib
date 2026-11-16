# 性能基线

> 全部读数：RTX 4060 Ti（显存带宽理论值 288 GB/s），20 次迭代，预热 3 次。

## P2（2026-11-17）：常驻显存基础设施

**问题**：原 API 没有 `destroy_buffer`，buffer 只增不减——训练循环跑几轮就 OOM；且每个
buffer 一次 `vkAllocateMemory`，分配成本高。

**改动**

- `Device::destroy_buffer` 加入 core trait（常驻语义：生命周期由调用方显式管理）
- 内存池：`pool_alloc` 以 64 MB 为块 bump 子分配，按 `req.alignment` 对齐；多 buffer 共享同一块
- `destroy_buffer` 同时失效引用它的 descriptor 缓存（否则悬垂），并归还 descriptor set
- `Drop` 改为「只销毁 VkBuffer，统一释放 chunk」——不再是每个 buffer 一次 `free_memory`

**读数**（训练循环式负载：每轮分配 3 个 4 MB buffer → 上传 → dispatch → 回读 → 释放）

```text
50 轮｜1.909 s｜每轮 38.19 ms
```

**这一轮暴露的下一个瓶颈**：38 ms/轮里绝大部分不是算力，而是 **6 次 fence 等待**
（2 次 upload + 1 次 sync + 1 次 download，每次 upload/download 各自 submit+fence）。
=> 下一步应做「批量上传/下载」：多个 buffer 的数据合并进一次 staging 写入、一次 submit。

## P1.1（2026-11-17）：workgroup 64 → 256

| n | workgroup 64 | workgroup 256 | 变化 |
|---:|---:|---:|---:|
| 1 M | 631.6 GB/s | 842.7 GB/s | +33%（L2 内，纯缓存命中） |
| 4 M | 259.9 GB/s | 244.1 GB/s | −6%（噪声量级） |
| 16 M | 247.3 GB/s | **253.7 GB/s** | +2.6%（理论 **88.1%**） |

1 M 档 842.7 GB/s 远超显存带宽，是 12 MB 全落 32 MB L2 的正常现象，不能当显存读数。

## P1（2026-11-17）：descriptor 复用 + 命令批处理

descriptor set 按 buffer id 组合缓存；多次 `dispatch` 累积进同一 command buffer，`sync()` 时
一次 submit；dispatch 间插 `SHADER_WRITE → SHADER_READ|SHADER_WRITE` 屏障。

| n | P0.5 | P1 | 提升 |
|---:|---:|---:|---:|
| 1 M | 148.1 GB/s | 631.6 GB/s | 4.3× |
| 4 M | 176.7 GB/s | 259.9 GB/s | 1.47× |
| 16 M | 226.0 GB/s | 247.3 GB/s | 1.09× |

## P0.5（2026-11-17）：device-local + staging —— 23.8×

P0 把 buffer 放在 `HOST_VISIBLE`（系统内存），GPU 计算走 PCIe，9.5 GB/s 封顶。
项目既有做法（`driftnet/src/gpu.rs`、`coop*.rs`、`wino.rs`、`dp4a.rs`）一直是
「STORAGE = 显存 + `MAP_READ` staging 中转」。

| n | P0（host-visible） | P0.5（device-local） | 提升 |
|---:|---:|---:|---:|
| 1 M | 8.5 GB/s | 148.1 GB/s | 17.4× |
| 4 M | 9.2 GB/s | 176.7 GB/s | 19.2× |
| 16 M | 9.5 GB/s | 226.0 GB/s | 23.8× |

## 三值路径（第一条非浮点 kernel）

```text
dot = popc(a+ & b+) + popc(a- & b-) - popc(a+ & b-) - popc(a- & b+)
```

布局对齐 `driftnet/trit-grad/src/gpu_tern.rs` 的 `Pack`（pos/neg 双位平面，每 32 trit 一个 u32），
NVIDIA 上走 `LOP3` + `POPC`。验收：32768 trit，CPU 109 = GPU 109。

## 剩余优化（按预期收益）

1. **批量上传/下载**：合并为一次 staging 写入 + 一次 submit（P2 实测每轮 6 次 fence 是主开销）
2. int8 定点路径：对齐 `driftnet/src/dp4a.rs` 的 `dot4I8Packed`
3. 纯二进制 kernel（1 bit/元素）：掩码、汉明距离、bitset 集合运算
4. 内存池 free list（现在只 bump 不回收，长时间运行会持续增长）
