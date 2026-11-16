# NPU 实测：Intel AI Boost (NPU 3720) 能不能跑三进制

> 2026-11-17 · Core Ultra 7 270K Plus · RTX 4060 Ti · Intel iGPU · Windows 11
> OpenVINO 2026.4.1 · NPU 驱动 32.0.100.4239

## 一句话结论

**能跑，但拿不到三进制的核心收益。** NPU 是纯图级加速器，无法使用 2-bit
位平面打包，因此三进制只剩「值域窄」这一层浅收益（+25% @ batch=256），
而不是位运算带来的 2.14×～4.72×。绝对吞吐也低于 iGPU 和 4060 Ti。

## 硬件实测规格

OpenVINO 直接读出的 NPU 规格（`DEVICE_GOPS`）：

| 项 | 值 |
|---|---|
| 架构 | `3720`（Arrow Lake 一代） |
| INT8 峰值 | **13.11 TOPS**（6.55 TMAC/s） |
| FP16 峰值 | **6.55 TOPS**（3.28 TMAC/s） |
| PCI ID | `VEN_8086&DEV_AD1D`，节点名 `NPU2_7_w11_26100_DS` |
| 固件 | `npu27_firmware.bin`（另有 `npu4_firmware.bin` 同驱动支持） |
| 用户态入口 | `npu_d3d12_umd.dll`（D3D12/DirectML）、`npu_level_zero_umd.dll` |
| 计算精度 | 硬件 FP16；量化仅认 U8 / INT8 |

驱动包内 `npu_dml_compiler.dll`(128 MB) 与 `npu_driver_compiler.dll`(81 MB)
就是全部能力边界：**只有图编译器，没有 kernel 提交接口**。

## 硬限制（决定了三进制怎么摆）

1. **静态 shape only**——动态维度直接不支持。
2. **不能写 kernel**。OpenVINO 经 graph extension API 把整张图交给 UMD 编译器，
   编译成 proprietary blob 后由固件执行。无法控制 tile 内数据流、无法自定位运算。
3. 可调旋钮只有 `NPU_TILES` / `NPU_TURBO` / `NPU_DEFER_WEIGHTS_LOAD` /
   `NPU_COMPILATION_MODE_PARAMS`。
4. Windows 上另一条路径是 DirectML（dxdiag 报 `D3D12_GENERIC_ML`），
   但 DML 同样是 operator 图级，不能下发自定义 compute shader。

**后果**：gpulib 在 Vulkan 上做的 2-bit 位平面打包（pos/neg 双平面 + `popc`）
在 NPU 上无法表达。三进制权重只能以 f16 或 int8 逐元素存储，
数据量优势归零。

## 实测数据

形状 `N=K=4096`，权重为三值 {-1,0,+1}（非零率 0.667），单位 GMAC/s。

| 设备 / 权重 | batch=1 | batch=64 | batch=256 | batch=1024 |
|---|---:|---:|---:|---:|
| NPU / 三进制 | 1.599 ms (10.5) | 2.156 ms (498) | 7.104 ms (**605**) | — |
| NPU / 随机 int8 | 1.862 ms (9.0) | 2.622 ms (410) | 9.493 ms (452) | — |
| iGPU / 三进制 | 1.389 ms (12.1) | 1.949 ms (551) | 4.205 ms (**1021**) | 16.445 ms (1045) |
| iGPU / 随机 int8 | — | — | 4.370 ms (983) | 16.633 ms (1033) |
| CPU / 三进制 | 1.666 ms (10.1) | 2.718 ms (395) | 15.855 ms (271) | 36.479 ms (471) |
| CPU / 随机 int8 | — | — | 9.681 ms (444) | 35.555 ms (483) |
| **4060 Ti / trit（Vulkan 位平面）** | **0.094 ms (178)** | **1.273 ms (843)** | — | — |
| 4060 Ti / int8（Vulkan） | 0.215 ms (78) | 6.669 ms (160) | — | — |

> 4060 Ti 为 gpulib 自有 kernel（2-bit 打包 + popc），NPU/iGPU/CPU 为 OpenVINO
> f16 图。口径不同，差异来源见下节分解。

### 分解：17× 的差距从哪来

batch=1 时 4060 Ti trit 是 0.094 ms，NPU 是 1.599 ms，差 17×。拆开看：

| 来源 | 倍数 |
|---|---:|
| 存储格式（2-bit 打包 4.2 MB vs f16 33.5 MB） | 8× |
| 剩余（位运算 ALU 效率、调度、带宽） | ~2× |

**8× 那一半 NPU 永远拿不到**，因为它只认 f16/int8 逐元素布局。

### NPU 上三进制 vs 随机 int8 的真实差距

同为 f16 存储、同样 MAC 数，只改权重值域：

| batch | 三进制 | 随机 int8 | 收益 |
|---|---:|---:|---:|
| 1 | 1.599 ms | 1.862 ms | +16% |
| 64 | 2.156 ms | 2.622 ms | +22% |
| 256 | 7.104 ms | 9.493 ms | **+34%** |

收益随 batch 增大，说明它来自 **ALU 侧的强度削减**（值是 -1/0/+1，
1/3 为零，编译器可做稀疏跳过 / 查表 / 常量折叠），而不是带宽。
这与 Platinum、LUT Tensor Core 的结论一致：**三进制的收益在「查表替乘法」，
不在「三态存储」**。

对照：同样条件下 iGPU 上三进制几乎无收益（1021 vs 983，+4%），
CPU 上甚至是负的（271 vs 444）。**只有 NPU 的编译器吃到了这个优化。**

### 动态量化没有额外帮助

`NPU_COMPILER_DYNAMIC_QUANTIZATION=True` 在所有 batch 下与关闭几乎一致
（1.6288 vs 1.5991 ms @ batch=1），说明 UMD 编译器对常量权重本来就在做等价处理。
CPU / GPU 插件直接不支持该属性（抛 `it != m_options_map.end()`）。

## 结论

1. **NPU 上三进制的上限是 +34%**，且只在 ALU 受限的大 batch 出现；
   Vulkan 位平面路径的 2.14×/4.72× 在 NPU 上不可达。
2. **绝对吞吐排序**（batch=64）：4060 Ti 843 > iGPU 551 > NPU 498 > CPU 395。
3. **iGPU 才是本机「去 NVIDIA」的最优解**：1045 GMAC/s @ batch=1024，
   是 NPU 的 1.7×，而且 Vulkan 后端已经跑通。
4. NPU 的合理用途是**低功耗常驻小模型**（ASR / 降噪 / OCR / embedding），
   不是三进制 LLM 推理。
5. 若目标是自研驱动与编译器，**NPU 是最差选择**：固件闭源、图编译器闭源、
   Level Zero 层只暴露 graph extension API。可下手的是 iGPU（Xe，Level Zero
   开放 + IGC 可改）。

## 功耗：未测，说明原因

Windows 上 NPU 功耗没有独立计数器：RAPL 只覆盖 CPU 封装，PresentMon 只覆盖
GPU，`Get-Counter "\Power Meter(*)"` 需电池设备。要精测须外接功率计或
HWiNFO 的整机功耗读数。本次数据只含吞吐，不含能效。

## 复现

脚本随文档放在 `docs/npu/`：

```bash
PY=C:/Users/lbx13/AppData/Local/Programs/Python/Python311/python.exe
pip install openvino

# 四设备 FP16 基线
$PY docs/npu/bench.py 4096 4096 1,64

# 三进制 vs 随机 int8，含动态量化开关
$PY docs/npu/i8.py 4096 4096 1,64,256 NPU
```

## 相关文档

| 文档 | 内容 |
|---|---|
| `docs/TRIT-EVIDENCE.md` | Vulkan 上的三进制证据链（2.14×～6.86×） |
| `docs/TRIT-DRIVER.md` | 三进制驱动栈方案 |
| `docs/BENCH.md` | 全部性能读数 |
