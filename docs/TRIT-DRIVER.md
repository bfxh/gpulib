# 三进制驱动栈方案（对比 gpu-unlock）

> 2026-11-17 · 目标：驱动层三进制、比 gpu-unlock 更好、可持续、跨厂商

## 一、gpu-unlock 的真实机制（从它的逆向文档提取）

它是**利用固件漏洞修改限速寄存器**，不是编译器，也不是驱动补丁：

1. SEC2 booter 有栈溢出 → ROP → 得到一个 `MEMORY[addr] = value` 写原语（v67 payload）
2. 调试固件用公开测试密钥（key index 37）加密，所以能被解密分析
3. 关键寄存器 `FEAT_OVR_PLM` @ `0x00823804` 默认 `0xffffff8f`，低字节 `0x8f` = 只允许 L3 写
4. 写 `0xFFFFFFFF` 解锁后，再写两个速率寄存器：

| 寄存器 | 地址 | 字段 | 默认 |
|---|---|---|---|
| `FEAT_OVR_SM_SPD` (SS0) | `0x0082381c` | 8×4bit：DP、FFMA、FMLA16、FMLA32、**IMLA0–3** | `0x00000001` |
| `FEAT_OVR_SM_SPD_1` (SS1) | `0x00823820` | [3:0]：**IMLA4** | `0x00000001` |

每个 4-bit 字段：`bit3`=启用覆盖，`bits2:0`=速率（`000` 全速 / `001` 1/2 / `010` 1/4 / `011` 1/8）。

写入 `0x88888888`（SS0）+ `0x8`（SS1）= 全部字段全速。

## 二、它对三进制有没有用？——一个被漏掉的实验

**表面结论**：没用。README 明确写 `INT8, FP8 and INT4 models — No change`，而三进制走 `popc`（整数 ALU），既不是浮点也不是矩阵指令。

**但寄存器表暴露了矛盾**：SS0 的 8 个字段里包含 **IMLA0–3**（int8 矩阵乘），SS1 里是 **IMLA4**。写 `0x88888888` 会把它们一起设为全速。

那为什么 README 说 INT8 无变化？只有两种可能：

1. IMLA 在 GeForce 上**本来就没被砍**（默认 `bit3=0`，硬件走默认全速）
2. 或者被砍了，但作者的测试负载没压到 IMLA 瓶颈

**这是一个 gpu-unlock 作者没做的测量，也是你最重要的一条捷径**：

> 如果 IMLA 确实被限速，那么「三进制 → 编码成 int8 → 走 int8 张量核（设备支持 16×16×32，K=32）」这条路，
> 在解锁后能直接翻倍。三进制不需要浮点张量核，但可以**借用 int8 张量核**。

**验证方法**（需要 Linux + 一张支持解锁的卡）：

```
1. 装 gpu-unlock，记录 int8 GEMM 吞吐（BF16 前后对比）
2. 用 gpulib 的 int8_dot / conv_tiled(int8 量化) 跑同一负载
3. 如果解锁前后差 ~2×，说明 IMLA 被砍 → 三进制可借力
4. 如果无差异，说明 IMLA 本来全速 → 三进制在 int8 路径上没有额外红利
```

这个实验成本很低（一次启动 + 两次基准），但结论会直接决定方案走向。

## 三、为什么"驱动层三进制"不能靠加指令

必须先承认一个硬件事实：**GPU 没有三进制单元**。NVIDIA/AMD/Intel 的 SM 里是
FP32 / INT32 / INT8(dp4a) / FP16 单元，没有 `trit` 指令，也不可能有——厂商不会为一个
小众数据格式加晶体管。

所以"驱动层三进制"的正确含义只能是三件事之一：

| 落点 | 能否做 | 收益 |
|---|---|---|
| 加新指令 `OpTritDot` | ❌ 硬件不支持 | — |
| **编译器优化**：把三进制模式生成最优 `popc`/位平面序列 | ✅ **现在能做** | 中高 |
| **调度/布局**：位平面打包、tiling、复用分析 | ✅ 现在能做 | 高（带宽） |

**结论：驱动层三进制的战场在编译器，不在指令集。** 这正是它比 gpu-unlock 更可持续的原因——
gpu-unlock 依赖固件漏洞（NVIDIA 一个补丁就能封），而编译器是纯软件、永远有效。

## 四、方案：三层三进制栈

### L0 · 自有 SPIR-V 后端（Windows 现在就能做）

**2026-11-17 验证：绕过路径已跑通。** 用 naga 的 **IR API 直接构造**（跳过前端的
WGSL 解析），成功生成带 `OpGroupNonUniformBallot` 的 SPIR-V
（`examples/spv_ir_probe.rs`，167 字 / 668 字节）。三个踩坑细节：

1. 必须显式加 `Statement::Emit` 声明表达式可见范围
2. 只能 Emit「需要计算的表达式」（`Binary` / `Access`）；`FunctionArgument` /
   `Literal` 自动可见，重复 Emit 会报 `ExpressionAlreadyInScope`
3. `Range` 用 `Range::from_index_range(.., &arena)`（`arena` 模块私有，不能用
   `Range::from`）

结论：**不用手写 SPIR-V 二进制**——沿用 naga 的 SPIR-V 后端、只跳过 WGSL 前端，
就能突破 `enable subgroups` 的限制。

**为什么必须自己写**：naga 29 实测挡住了两条路——

- `enable subgroups;` 被标为 `Unimplemented`（`enable_extension.rs:150`）→ 用不了 `subgroupShuffle`，
  `swd_sort` 的 121 次 barrier 优化做不了
- cooperative matrix 只支持 `coop_mat8x8` / `coop_mat16x16` 两种尺寸，构造也受限
  → 设备 15 种组合里只能用 1 种

一个自己写的 SPIR-V 发射器能精确控制：

```
OpBitCount            → popc（三进制点积核心）
OpBitfieldExtract     → 提取单个 trit
OpGroupNonUniformBallot → warp 级广播（naga 不给，硬件给）
OpCooperativeMatrixMulAddKHR → 任意 M/N/K（不受 naga 的 8x8/16x16 限制）
```

**关键设计**：三进制不用打散成 int8，而是保持**双位平面**（pos/neg），
用 `popc(a.pos & b.pos) - popc(a.pos & b.neg) - ...` 直接算。这是 gpulib 已验证的路径
（`trit_dot` CPU 109 = GPU 109）。

### L1 · Vulkan 驱动层（Linux + Mesa NVK）

这是"真正驱动层"的部分，可行性建立在 **Mesa 是开源的**：

1. **自定义 SPIR-V 扩展**：fork NVK/radv，在驱动里加 `OpTritDot` → 展开成最优位运算序列
   - 好处：应用层写 `trit_dot(a, b)`，驱动负责选最优指令组合
   - 风险：需要维护 fork，且只有 Linux
2. **或绕开扩展，用现有能力**：`VK_KHR_cooperative_matrix` 的 int8 路径（K=32）
   - 把 trit 编码成 int8（-1/0/+1），用 int8 矩阵乘
   - 优点：不改驱动，Windows 也能跑
   - 缺点：int8 是 8 bit，三进制是 1.58 bit，**带宽优势被浪费了**

**我的判断**：短期（Windows）走"绕开扩展 + 位平面"，长期（Linux）才考虑改驱动。
因为改驱动的收益是"指令选择"，而位平面 + popc 已经接近硬件极限；带宽优势在 L0 就拿到了。

### L2 · 固件层（研究性质，只做一件事）

学 gpu-unlock 的 PLM/SS 机制，但**目标不是解锁浮点**，而是回答第二节那个问题：

> IMLA 是否被限速？如果被限速，int8 编码的三进制能否受益？

如果答案是否，固件层对三进制**没有价值**（因为三进制的 popc 走 ALU，不走矩阵单元）。
如果答案是是，则有一条"三进制 → int8 → 解锁的 IMLA"的叠加路径。

## 五、为什么这个方案比 gpu-unlock 更好

| 维度 | gpu-unlock | 三进制栈 |
|---|---|---|
| 杠杆 | 恢复被砍的浮点速度（+25~100%） | **带宽降 10×**（1.58 bit vs 16 bit） |
| 可持续性 | 依赖固件漏洞，会被 NVIDIA 修 | 纯软件，永久有效 |
| 平台 | Linux only | Windows/Linux/macOS（Vulkan/其他后端） |
| 厂商 | 只对 NVIDIA | 跨厂商 |
| 算力密集场景 | 有优势（Tensor Core 全速） | **劣势**（popc 吞吐有限） |
| memory-bound 场景 | 无变化（decode 不加速） | **优势**（带宽是瓶颈） |

**诚实地说**：它们不是替代关系，是**不同战场**。gpu-unlock 赢在算力，三进制栈赢在带宽。
LLM decode 是 memory-bound，所以三进制栈在这个场景有结构性优势；而大 GEMM 预填充
仍然是 Tensor Core 的天下。

**最优解是组合**：Linux 上装 gpu-unlock 拿浮点全速，同时用三进制栈跑 decode——
两条路互不冲突。

## 六、第一步做什么（建议）

按"成本最低、结论最有信息量"排序：

1. **验证 IMLA 是否被限速**（一次启动 + 两次基准，需要 Linux 卡）—— 决定 L2 有没有价值
2. **写 L0 的 SPIR-V 发射器原型**：先只做 `trit_dot`，用 `OpBitCount` + 位平面，
   对照现有 `trit_dot` 验证 DIFF = 0，再测 `subgroupBallot` 能否提升
3. **做一个 memory-bound 基准**：用 `swd` 或小 batch decode 形状，对比三进制 vs fp16 的端到端时间
   —— 这是"带宽降 10×"唯一能被证明的地方

## 七、参考

- `gpu-unlock/docs/How Ampere was unlocked.md`：PLM/SS 寄存器与 ROP payload 原理
- `gpu-unlock/README.md`：实测负载表（INT8 无变化是关键反证）
- `docs/COOPMAT.md`：本机 15 种 cooperative matrix 组合（int8 有 K=32）
- `docs/MEMORY-REUSE.md`：复用范围分析 + 三进制编译器三层设计
- arXiv:2611.14741 (cuVein)：复用范围标注，L0 的编译器依据
- arXiv:2611.16248 (MegaOps)：tile 级依赖同步
- TernaryNet (2018)：三值 + popcount 的经典实现（10× 内存降低，与本文带宽论点一致）
