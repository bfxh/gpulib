# 特权驱动通道：先留壳子，不接实现

状态：**壳子（shell only）**。没有 `ioctl`、没有 `DeviceIoControl`、没有内核模块、
没有驱动安装器；只有接口和“需要签名”的拒绝逻辑。

## 为什么现在只做壳子

gpulib 当前能做、能验证的层面都在用户态：

- Vulkan / CUDA / HIP / CANN / Metal 的 `Device`、`Stream`、`Event`、buffer、PTX/SPIR-V；
- CUDA Graph、kernel 融合、conformance；
- WSL2 / 原生 Linux 的环境对照。

再往下是 OS 驱动模式、内核模块、签名、IOCTL 命令环。这些需要：

- 平台签名链（Windows WHQL / attestation；Linux 内核模块签名）；
- 安装/卸载/回滚；
- 崩溃恢复、权限模型、租户隔离；
- 真实硬件和驱动版本矩阵。

所以这条线是**超级后期**，现在只把接口占住，防止以后换架构时再拆 core。

## 壳子做了什么

`crates/driver-shell`（`gpulib-driver-shell`）：

```text
SignedImage        签名镜像的描述：path / signer / sha256 / signature
DriverChannel      probe() + open(SignedImage) -> DriverSession
DriverSession      submit(&[u8]) 的占位
ShellChannel       唯一实现：全部返回 SignatureRequired
```

硬规则：

1. **空签名直接拒绝**；非空签名也只代表“元数据存在”，本 crate 不做密码学验证。
2. **签名校验归 OS 加载器**，用户态不自己写一套“哈希等于签名”的假验证。
3. `ShellChannel::probe()` 不报告“驱动可用”，避免上层误判。
4. `DriverSession::submit()` 不接任何真实命令；现在永远 `Unsupported`。
5. 这个 crate 不是 backend；`gpulib-cuda` / `gpulib-hip` 等用户态后端不依赖它。

自检：

```bash
cargo test -p gpulib-driver-shell
cargo run -p gpulib-driver-shell --example driver_probe
# driver channel: SignatureRequired: 需要已签名的驱动镜像；当前只有壳子，未实现特权通道
```

## 未来通道（不在本轮实现）

### 阶段 1：签名与打包

- Linux：内核模块签名 + 目标内核的 keyring；加载失败必须明确报错，不关 `module_signature_enforcement`。
- Windows：WHQL / attestation 签名；驱动包带版本、设备 ID、支持矩阵。
- 产物带 `SignedImage` 元数据，但**以 OS 报告的签名状态为准**。

### 阶段 2：打开通道

- Linux：`open("/dev/gpulib-...")` + `ioctl`；
- Windows：`CreateFile` + `DeviceIoControl`；
- `probe()` 返回真实 vendor/version/能力；
- 权限不足、签名缺失、版本不匹配分别报错。

### 阶段 3：命令环

- 一块 pinned / mapped 的 host 内存放 command ring；
- 提交 descriptor（kernel id、buffer handle、grid、参数）；
- GPU 侧常驻 kernel 或驱动侧调度器消费；
- 完成事件 / credit / backpressure / 错误恢复。

### 阶段 4：才谈持久化内核

只有阶段 3 稳定，且 trace 证明 host launch 占主导，才考虑常驻命令环。  
否则就是为一个没测过的瓶颈引入一整套特权面。

## 安全边界

不做：

- 关闭驱动签名强制；
- 加载未签名内核模块；
- 绕过 OS 权限/隔离；
- 在用户态伪造“已签名”。

测试只能在没有生产数据的隔离机器/VM 上做；生产机器只接受真实签名产物。

## 和现有后端的关系

```text
gpulib-core          用户态 trait：Device / Stream / Event / Buffer / Caps
gpulib-backend-*     用户态 native backend：CUDA / HIP / CANN / Metal / Vulkan
gpulib-driver-shell  特权通道壳子：签名要求 + 接口占位（本文件）
gpulib-driver-*      未来的真实特权实现（未创建）
```

先做用户态能验证的东西；驱动通道等到有签名、有安装/回滚、有错误恢复能力再开。
