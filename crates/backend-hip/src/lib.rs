//! HIP / ROCm（AMD）后端 —— **独立 backend 骨架，未实现**。
//!
//! 本机没有 AMD GPU / ROCm runtime（没有 `amdhip64.dll` 或 `libamdhip64.so`），
//! 所以不写假实现：`HipDevice::new()` 直接返回 `Unimplemented`，workspace 仍可编译。
//!
//! ## 为什么不用 Vulkan 代替
//!
//! Vulkan 能跑 AMD，但那是跨厂商 fallback；HIP 后端的目的，是吃 AMD 的
//! wavefront / LDS / MFMA / `__builtin_amdgcn_*` 这些原生能力。
//! 两者可以共存：有 HIP 走 HIP，没有就回退 `backend-vulkan`。
//!
//! ## 接真机时的映射
//!
//! | gpulib | HIP / ROCm |
//! |---|---|
//! | `Device::new` | `hipInit` + `hipSetDevice` |
//! | `create_buffer` | `hipMalloc` |
//! | `upload` / `download` | `hipMemcpy` / `hipMemcpyAsync` |
//! | `compile` | HIP C++ 源码 → `hipcc` 编译成 code object → `hipModuleLoadData` |
//! | `dispatch` | `hipModuleGetFunction` + `hipLaunchKernel` |
//! | `sync` | `hipStreamSynchronize` / `hipDeviceSynchronize` |
//! | Stream | `hipStreamCreate` + `hipEventRecord` / `hipEventSynchronize` |
//!
//! ## 与 CUDA 后端的差异
//!
//! 1. **kernel 格式**：CUDA 吃 PTX，HIP 吃 code object（HSACO）或 HIP C++；
//!    `KernelSource::Hip(String)` 已经预留在 core。
//! 2. **wavefront**：AMD 是 64 lane（GCN/RDNA），不是 NVIDIA 的 32 lane；
//!    subgroup 大小必须从 `Caps` 读，不能写死。
//! 3. **LDS / MFMA**：AMD 的矩阵指令和 shared memory 布局与 NVIDIA 不同，
//!    Trit GEMM 需要单独的 lowering，不能直接复用 CUDA PTX。
//! 4. **Windows**：AMD 在 Windows 上也有 HIP（`amdhip64.dll`），但本机没有装；
//!    不能拿 NVIDIA 机器“顺便测”AMD 后端。

use gpulib_core::{Buffer, Device, Error, Kernel, PipelineId, Result};

/// AMD HIP 设备（骨架）。当前无法构造。
pub struct HipDevice {
    name: String,
}

impl HipDevice {
    /// 接真机入口：`hipInit` + `hipSetDevice`。
    pub fn new() -> Result<Self> {
        Err(Error::Unimplemented(
            "HIP/AMD 后端尚未实现：本机无 AMD GPU / ROCm（接口骨架见模块文档）",
        ))
    }
}

impl Device for HipDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn create_buffer(&self, _len: usize) -> Result<Buffer> {
        Err(Error::Unimplemented("HIP create_buffer（hipMalloc）"))
    }

    fn destroy_buffer(&self, _buffer: Buffer) -> Result<()> {
        Err(Error::Unimplemented("HIP destroy_buffer（hipFree）"))
    }

    fn upload(&self, _buffer: Buffer, _data: &[u8]) -> Result<()> {
        Err(Error::Unimplemented("HIP upload（hipMemcpy H2D）"))
    }

    fn download(&self, _buffer: Buffer) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("HIP download（hipMemcpy D2H）"))
    }

    fn compile(&self, _kernel: &Kernel) -> Result<PipelineId> {
        Err(Error::Unimplemented(
            "HIP compile（HIP C++ → code object → hipModuleLoadData）",
        ))
    }

    fn dispatch(&self, _pipeline: PipelineId, _buffers: &[Buffer], _groups: [u32; 3]) -> Result<()> {
        Err(Error::Unimplemented(
            "HIP dispatch（hipModuleGetFunction + hipLaunchKernel）",
        ))
    }

    fn sync(&self) -> Result<()> {
        Err(Error::Unimplemented("HIP sync（hipStreamSynchronize）"))
    }
}
