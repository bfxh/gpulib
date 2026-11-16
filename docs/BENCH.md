# 性能基线

> 全部读数：RTX 4060 Ti（显存带宽理论值 288 GB/s），20 次迭代，预热 3 次。

## P3（2026-11-17）：批量上传 + HOST_CACHED 修复 —— 循环负载 37.88 → 5.17 ms（7.3×）

**改动**

1. `upload_many` / `submit_copies`：N 个 buffer 一次 staging 写入 + 一次 submit（N 次 fence → 1 次）
2. **关键修复**：staging 内存优先 `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`

**诊断过程（前两次归因都错了，记下来）**

| 轮次 | 假设 | 结果 |
|---|---|---|
| ① | 「6 次 fence 是主开销」 | 实现批量上传后总时间 **没变**（38.19 → 38.14 ms），假设被推翻 |
| ② | 「staging 落在 reBAR 显存（DEVICE_LOCAL\|HOST_VISIBLE）」 | 排除 DEVICE_LOCAL 后仍是 36.21 ms，假设被推翻 |
| ③ | 分段计时：分配/上传/dispatch/sync/回读/释放 | **回读 35.15 ms（93%）** |
| ④ | 再拆 map/memcpy/unmap | **memcpy 33.51 ms**，map/unmap 都是 0.00 |
| ⑤ | 根因：staging 缺 `HOST_CACHED` | 修复后 memcpy **1.33 ms** ✓ |

**读数**

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| download 4 MB | 35.36 ms（0.1 GB/s） | **2.75 ms（1.5 GB/s）** |
| 循环负载每轮（分配 3 buffer + 上传 + dispatch + 回读 + 释放） | 37.88 ms | **5.17 ms** |
| ├ 回读 | 35.15 ms | 2.73 ms |
| ├ 上传 | 2.41 ms | 2.14 ms |
| └ dispatch / sync / 分配 / 释放 | 0.22 ms | 0.20 ms |

**教训**：Vulkan 里 `HOST_VISIBLE | HOST_COHERENT` 不等于「CPU 读写都快」。缺 `HOST_CACHED`
的是 write-combined 内存——CPU 写还行，**读回慢一个数量级**（4 MB 要 33 ms）。
wgpu 用 `MemoryHints` 挡的正是这一类问题，自己写后端必须显式处理。

## P2（2026-11-17）：常驻显存基础设施

- `Device::destroy_buffer` 加入 core trait（此前 buffer 只增不减，训练循环跑几轮就 OOM）
- 内存池 `pool_alloc`：64 MB 为块 bump 子分配，按 `req.alignment` 对齐，多 buffer 共享一块
- `destroy_buffer` 同时失效引用它的 descriptor 缓存并归还 set
- `Drop` 改为「只销毁 VkBuffer，统一释放 chunk」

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

## 剩余优化

1. int8 定点路径：对齐 `driftnet/src/dp4a.rs` 的 `dot4I8Packed`（激活 int8 + 三值权重）
2. 纯二进制 kernel（1 bit/元素）：掩码、汉明距离、bitset 集合运算
3. 内存池 free list（现在只 bump 不回收，长时间运行会持续增长）
4. 上传/回读分离的 staging（读写各一块，避免 write-combined 与 cached 互相妥协）
