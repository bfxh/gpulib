//! CANN（华为昇腾）后端 —— **只有骨架，没有任何实现**。
//!
//! 本机没有昇腾硬件与 CANN SDK（无 `/dev/davinci*`、无 `Ascend` 安装目录），
//! 所有方法返回 `Unimplemented`，保证 workspace 可编译。接入真机时按下面的表填。
//!
//! ## 实现路线：gpulib → CANN / ACL
//!
//! | gpulib | CANN / ACL |
//! |---|---|
//! | `Device::new` | `aclInit` + `aclrtSetDevice` + `aclrtCreateContext` |
//! | `create_buffer` | `aclrtMalloc`（device 内存，`ACL_MEM_MALLOC_HUGE_FIRST`） |
//! | `upload` / `download` | `aclrtMemcpy`（`ACL_MEMCPY_HOST_TO_DEVICE` / `DEVICE_TO_HOST`） |
//! | `compile` | AscendC kernel：`.cce` → `ccec` → `.o` → `opc` 打包 `.om` |
//! | `dispatch` | `aclrtLaunchKernel` 或 aclnn 算子（`aclnnXxx`） |
//! | `sync` | `aclrtSynchronizeStream` |
//!
//! ## 与 Vulkan 后端的关键差异（实现时必须处理，否则接口会返工）
//!
//! 1. **没有运行时着色器编译**：AscendC 是 C++ 方言，kernel 必须 AOT 编译成 `.om`。
//!    `KernelSource` 需要一个 `AscendC` 变体，且 `compile` 的语义会是「加载 .om」而非
//!    「编译着色器」。
//! 2. **内存层级不同**：AI Core 用 UB（Unified Buffer）+ L1/L0 手工管理 tile，
//!    不存在 GPU 的 workgroup shared memory——kernel 内部的 tiling 策略要重写。
//! 3. **没有 descriptor set**：算子参数经 `aclrtKernelArgs` 直接传，`bindings` 的抽象
//!    需要映射成「参数列表」而不是「描述符绑定」。
//! 4. **数据类型**：昇腾对 fp16/bf16 支持良好，f32 反而可能不是最优路径——这与
//!    Vulkan 后端「f32 优先」的假设相反。
//!
//! ## 建议的落地顺序
//!
//! 1. 先用 `aclnn` 现成算子（conv/matmul）跑通「创建 context → 传数据 → 启动算子 → 读回」；
//! 2. 再把手写 AscendC kernel 接进 `compile`；
//! 3. 最后才考虑把 `download_q8` / `upload_q8` 这类内置 kernel 移植过去。

use gpulib_core::{Buffer, Device, Error, Kernel, PipelineId, Result};

/// 昇腾设备（骨架）。当前无法构造。
pub struct CannDevice {
    name: String,
}

impl CannDevice {
    /// 接入真机时的入口：`aclInit` + `aclrtSetDevice` + `aclrtCreateContext`。
    pub fn new() -> Result<Self> {
        Err(Error::Unimplemented(
            "CANN 后端尚未实现：本机无昇腾硬件与 CANN SDK（接口骨架见模块文档）",
        ))
    }
}

impl Device for CannDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn create_buffer(&self, _len: usize) -> Result<Buffer> {
        Err(Error::Unimplemented("CANN create_buffer（aclrtMalloc）"))
    }

    fn destroy_buffer(&self, _buffer: Buffer) -> Result<()> {
        Err(Error::Unimplemented("CANN destroy_buffer（aclrtFree）"))
    }

    fn upload(&self, _buffer: Buffer, _data: &[u8]) -> Result<()> {
        Err(Error::Unimplemented(
            "CANN upload（aclrtMemcpy H2D）",
        ))
    }

    fn download(&self, _buffer: Buffer) -> Result<Vec<u8>> {
        Err(Error::Unimplemented(
            "CANN download（aclrtMemcpy D2H）",
        ))
    }

    fn compile(&self, _kernel: &Kernel) -> Result<PipelineId> {
        Err(Error::Unimplemented(
            "CANN compile（加载 AscendC 编译好的 .om）",
        ))
    }

    fn dispatch(&self, _pipeline: PipelineId, _buffers: &[Buffer], _groups: [u32; 3]) -> Result<()> {
        Err(Error::Unimplemented(
            "CANN dispatch（aclrtLaunchKernel / aclnnXxx）",
        ))
    }

    fn sync(&self) -> Result<()> {
        Err(Error::Unimplemented(
            "CANN sync（aclrtSynchronizeStream）",
        ))
    }
}
