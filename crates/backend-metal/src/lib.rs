//! Metal（Apple）后端 —— **只有骨架，没有任何实现**。
//!
//! 本机是 Windows + NVIDIA，没有 Metal 运行时，所有方法返回 `Unimplemented`。
//! 这个 crate 的作用是：保证 workspace 可编译，并把「接真机时要填什么、会遇到哪些
//! 与 Vulkan 不同的坑」写死在代码旁边，避免以后返工。
//!
//! ## 实现路线：gpulib → Metal
//!
//! | gpulib | Metal |
//! |---|---|
//! | `Device::new` | `MTLCreateSystemDefaultDevice()` |
//! | `create_buffer` | `device.newBufferWithLength:options:`（`MTLResourceStorageModeShared`） |
//! | `upload` | 统一内存直接 `memcpy` 到 `buffer.contents()` |
//! | `download` | blit encoder 拷到 shared buffer，再 `memcpy` 出来 |
//! | `compile` | `device.newLibraryWithSource:` + `newComputePipelineStateWithFunction:` |
//! | `dispatch` | `setBuffer:offset:atIndex:` ×N + `dispatchThreadgroups:` |
//! | `sync` | `commandBuffer.commit()` + `waitUntilCompleted()` |
//! | `download_f16` / `download_q8` | 同样的打包 kernel，用 MSL 重写 |
//!
//! ## 与 Vulkan 后端的关键差异（实现时必须先处理）
//!
//! 1. **统一内存**（Apple Silicon）：CPU 与 GPU 共享物理内存，`upload`/`download`
//!    没有 PCIe 拷贝，staging 概念基本消失。因此 `download_f16`/`download_q8` 那类
//!    「少传」优化在 Metal 上收益会明显变小——省下的是 memcpy 与内存带宽，不是总线时间。
//! 2. **没有 descriptor set**：binding 直接用 `setBuffer:offset:atIndex:` 按下标绑定，
//!    与 gpulib「绑定顺序即 `buffers` 顺序」天然一致，不需要 Vulkan 那套 layout/pool/set
//!    缓存，`compile` 会简单很多。
//! 3. **运行时编译 MSL**：`newLibraryWithSource:` 直接吃源码，不需要预编译 SPIR-V。
//!    这意味着 `KernelSource::Msl` 变体可以真正实现（Vulkan 后端目前只支持 `SpirV`），
//!    也是本库在 macOS 上相比 wgpu 的一个切实优势。
//! 4. **没有 push constant 等价物**：小参数用 `setBytes:length:atIndex:`（上限 4 KB）。
//! 5. **dispatch 语义不同**：`dispatchThreadgroups`（按组，越界要自己判）vs
//!    `dispatchThreads`（按总线程数，硬件处理边界）。gpulib 的 `groups` 参数对应前者。
//! 6. **fence 更轻**：多个 kernel 可编进同一个 command buffer，一次 `commit` +
//!    `waitUntilCompleted`——这与 Vulkan 后端「dispatch 只累积、sync 统一提交」的设计
//!    目标一致，但 Metal 上是语言级原生能力。
//!
//! ## 建议的落地顺序
//!
//! 1. `create_buffer` + `upload`/`download`（统一内存，最快跑通）
//! 2. `compile`：先支持 `KernelSource::Msl` 源码
//! 3. `dispatch` + `sync`
//! 4. 跑 P0 验收集（`vector_add` → `trit_dot` → `int8_dot`）
//! 5. 再迁 `conv_tiled` / `swd`——这两份是 WGSL，MSL 需要重写，不能直接复用

use gpulib_core::{Buffer, Device, Error, Kernel, PipelineId, Result};

/// Metal 设备（骨架）。当前无法构造。
pub struct MetalDevice {
    name: String,
}

impl MetalDevice {
    /// 接入真机时的入口：`MTLCreateSystemDefaultDevice()`。
    pub fn new() -> Result<Self> {
        Err(Error::Unimplemented(
            "Metal 后端尚未实现：本机无 Apple/Metal 运行时（接口骨架见模块文档）",
        ))
    }
}

impl Device for MetalDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn create_buffer(&self, _len: usize) -> Result<Buffer> {
        Err(Error::Unimplemented(
            "Metal create_buffer（newBufferWithLength:options:）",
        ))
    }

    fn destroy_buffer(&self, _buffer: Buffer) -> Result<()> {
        Err(Error::Unimplemented(
            "Metal destroy_buffer（ARC 释放，通常无需显式调用）",
        ))
    }

    fn upload(&self, _buffer: Buffer, _data: &[u8]) -> Result<()> {
        Err(Error::Unimplemented(
            "Metal upload（统一内存 memcpy 到 contents()）",
        ))
    }

    fn download(&self, _buffer: Buffer) -> Result<Vec<u8>> {
        Err(Error::Unimplemented(
            "Metal download（blit → shared buffer → memcpy）",
        ))
    }

    fn compile(&self, _kernel: &Kernel) -> Result<PipelineId> {
        Err(Error::Unimplemented(
            "Metal compile（newLibraryWithSource: + newComputePipelineStateWithFunction:）",
        ))
    }

    fn dispatch(&self, _pipeline: PipelineId, _buffers: &[Buffer], _groups: [u32; 3]) -> Result<()> {
        Err(Error::Unimplemented(
            "Metal dispatch（setBuffer:atIndex: + dispatchThreadgroups:）",
        ))
    }

    fn sync(&self) -> Result<()> {
        Err(Error::Unimplemented(
            "Metal sync（commit + waitUntilCompleted）",
        ))
    }
}
