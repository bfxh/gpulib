//! compute-only GPU 抽象层。
//!
//! 只定义 `Device` / `Buffer` / `Kernel` / `Pipeline` 四项抽象，不依赖任何图形栈。
//! 具体实现由各后端 crate 提供（Vulkan / Metal / CANN / CUDA）。

use std::fmt;

/// 后端无关的错误。
#[derive(Debug)]
pub enum Error {
    /// 该后端尚未实现这个能力。
    Unimplemented(&'static str),
    /// 后端返回的错误（驱动、API、验证失败）。
    Backend(String),
    /// 调用方给的参数非法。
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unimplemented(what) => write!(f, "后端未实现：{what}"),
            Error::Backend(msg) => write!(f, "后端错误：{msg}"),
            Error::Invalid(msg) => write!(f, "参数非法：{msg}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// 后端能力的统一描述。
///
/// 目的：调用方不再靠“猜”或硬编码决定 kernel 路径。后端只报告**当前已启用**
/// 的能力；设备支持但没在 `create_device` 启用的扩展，这里应为 `false`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caps {
    /// 设备名，例如 `NVIDIA GeForce RTX 4060 Ti`。
    pub device_name: String,
    /// Vulkan / Metal / CANN API 版本，后端自定义格式。
    pub api_version: String,
    /// subgroup 基本操作（ballot / broadcast / reduce）。
    pub subgroup_ops: bool,
    /// subgroup shuffle（`subgroupShuffle*`）。
    pub subgroup_shuffle: bool,
    /// cooperative matrix / tensor core 路径。
    pub cooperative_matrix: bool,
    /// timestamp query。
    pub timestamp: bool,
    /// push constant 是否可用（大小见 `max_push_constant_size`）。
    pub push_constants: bool,
    /// 单 workgroup 最大线程数 `(x, y, z)`。
    pub max_workgroup: [u32; 3],
    /// 单次 dispatch 最大 workgroup 数 `(x, y, z)`。
    pub max_dispatch: [u32; 3],
    /// 单个 storage buffer 最大字节数。
    pub max_storage_buffer_range: usize,
    /// push constant 最大字节数。
    pub max_push_constant_size: usize,
    /// f16 算术（不是“能存 f16”）。
    pub f16: bool,
    /// bf16 算术。
    pub bf16: bool,
    /// fp8 算术。
    pub fp8: bool,
    /// int8 dot（dp4a 一类）。
    pub int8_dot: bool,
    /// descriptor indexing / bindless。
    pub descriptor_indexing: bool,
    /// 队列族内是否有多个 compute queue。
    pub multi_queue: bool,
    /// timeline semaphore。
    pub timeline: bool,
    /// 是否支持 command graph（CUDA Graph / hipGraph / CANN graph 等）。
    pub graph: bool,
}

impl Default for Caps {
    fn default() -> Self {
        Self {
            device_name: String::new(),
            api_version: String::new(),
            subgroup_ops: false,
            subgroup_shuffle: false,
            cooperative_matrix: false,
            timestamp: false,
            push_constants: false,
            max_workgroup: [1, 1, 1],
            max_dispatch: [1, 1, 1],
            max_storage_buffer_range: 0,
            max_push_constant_size: 0,
            f16: false,
            bf16: false,
            fp8: false,
            int8_dot: false,
            descriptor_indexing: false,
            multi_queue: false,
            timeline: false,
            graph: false,
        }
    }
}

/// 缓冲区句柄（由后端分配并解释）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

/// 一个已分配的 GPU 缓冲区，`len` 以字节计。
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    pub id: BufferId,
    pub len: usize,
}

/// 计算内核的着色器来源。
#[derive(Clone, Debug)]
pub enum KernelSource {
    /// 预编译的 SPIR-V（Vulkan）。
    SpirV(Vec<u32>),
    /// GLSL 源码（由后端编译成 SPIR-V）。
    Glsl(String),
    /// 预编译 / 驱动 JIT 的 PTX（CUDA driver API）。
    Ptx(String),
    /// HIP C++ 源码（AMD ROCm，后端负责编译成 code object）。
    Hip(String),
    /// Metal Shading Language。
    Msl(String),
    /// AscendC 源码（昇腾）。
    AscendC(String),
}

/// 一个 binding 的用途（P0 只支持 storage buffer）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    /// storage buffer（只读或读写）。
    Storage,
    /// uniform buffer（内核参数，例如 stride/batch）。
    Uniform,
}

/// 一个待编译的计算内核。
#[derive(Clone, Debug)]
pub struct Kernel {
    pub source: KernelSource,
    /// 入口函数名。
    pub entry: String,
    /// workgroup 大小 (x, y, z)。
    pub workgroup: [u32; 3],
    /// 每个 binding 的用途，顺序必须与 `dispatch` 传入的 `buffers` 一致。
    pub bindings: Vec<BindingKind>,
}

/// 已编译的管线句柄。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineId(pub u64);

/// 一次 GPU 提交的完成事件（由 `Stream::submit` 返回）。
///
/// 事件句柄由后端解释；调用方只负责把它交回 `Stream::wait` 或 `Stream::sync`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EventId(pub u64);

/// 一条独立的命令流。
///
/// v0.2b 先只支持 compute dispatch：上传/回读仍走 `Device`，避免把 staging
/// 生命周期和 stream 提交顺序混在一起。后续版本再把 `upload` / `download`
/// 收进 stream。
pub trait Stream: Send + Sync {
    /// 把一次 dispatch 记录到这条流（不立即提交）。
    fn dispatch(&self, pipeline: PipelineId, buffers: &[Buffer], groups: [u32; 3]) -> Result<()>;

    /// 结束当前录制并提交，返回完成事件；没有待提交命令时也返回一个已提交事件。
    fn submit(&self) -> Result<EventId>;

    /// 等待某个事件完成。事件只能等待一次。
    fn wait(&self, event: EventId) -> Result<()>;

    /// 提交当前录制，并等待这条流的所有未完成事件。
    fn sync(&self) -> Result<()>;
}

/// 后端必须实现的设备接口。
///
/// 设计约束：只暴露 compute 需要的东西。没有纹理、没有渲染通道、没有 bind group 样板——
/// 绑定顺序就是 `dispatch` 里的 `buffers` 顺序，由后端映射到自己的描述符。
pub trait Device: Send + Sync {
    /// 后端名称，例如 `vulkan/nvidia`、`metal/apple`、`cann/ascend`。
    fn name(&self) -> &str;

    /// 当前设备已经启用的能力。默认返回保守的空能力集。
    fn caps(&self) -> Caps {
        Caps::default()
    }

    /// 创建一条独立命令流。默认未实现：只有真正支持独立命令缓冲的后端才覆盖。
    fn create_stream(&self) -> Result<Box<dyn Stream + '_>> {
        Err(Error::Unimplemented("create_stream：该后端未提供 Stream"))
    }

    /// 分配 `len` 字节的 device buffer（同时可作为读写目标）。
    ///
    /// buffer 的生命周期由调用方掌握：不会自动回收，用完必须 `destroy_buffer`。
    fn create_buffer(&self, len: usize) -> Result<Buffer>;

    /// 释放 buffer。常驻语义要求显式释放，否则训练循环会耗尽显存。
    fn destroy_buffer(&self, buffer: Buffer) -> Result<()>;

    /// 主机 → 设备。
    fn upload(&self, buffer: Buffer, data: &[u8]) -> Result<()>;

    /// 批量上传。后端可合并成一次 staging 写入 + 一次 submit；
    /// 默认实现退化为逐个 `upload`（语义正确，只是多几次 fence）。
    fn upload_many(&self, items: &[(Buffer, &[u8])]) -> Result<()> {
        for (buffer, data) in items {
            self.upload(*buffer, data)?;
        }
        Ok(())
    }

    /// 设备 → 主机。
    fn download(&self, buffer: Buffer) -> Result<Vec<u8>>;

    /// 把 f32 buffer 量化成 int8 并回读：**只回读 1/4 数据**（GPU 内量化）。
    ///
    /// 反量化：`value ≈ q as f32 * scale`。默认未实现；提供内置量化 kernel 的后端
    /// （Vulkan）会覆盖它。
    fn download_q8(&self, _buffer: Buffer, _scale: f32) -> Result<Vec<i8>> {
        Err(Error::Unimplemented("download_q8：该后端未提供内置量化"))
    }

    /// 把 f32 buffer 以 fp16 精度回读：**只回读 1/2 数据**（GPU 内打包）。
    ///
    /// 与 `download_q8` 的区别：不需要 `scale`、不做量化，保留 fp16 的 10 位尾数
    /// （相对误差约 5e-4），可以直接当近似 f32 用；代价是只省一半带宽而非四分之三。
    /// 默认未实现；提供内置打包 kernel 的后端（Vulkan）会覆盖它。
    fn download_f16(&self, _buffer: Buffer) -> Result<Vec<f32>> {
        Err(Error::Unimplemented(
            "download_f16：该后端未提供内置 fp16 打包",
        ))
    }

    /// 把 int8 数据上传并反量化到 f32 buffer：**只传 1/4 数据**（GPU 内反量化）。
    ///
    /// 还原：`buffer[i] = data[i] as f32 * scale`。默认未实现；提供内置反量化 kernel
    /// 的后端（Vulkan）会覆盖它。
    fn upload_q8(&self, _buffer: Buffer, _data: &[i8], _scale: f32) -> Result<()> {
        Err(Error::Unimplemented("upload_q8：该后端未提供内置反量化"))
    }

    /// 编译内核（着色器 + 入口 + workgroup），结果可复用。
    fn compile(&self, kernel: &Kernel) -> Result<PipelineId>;

    /// 按 `buffers` 的顺序绑定后派发 `groups` 个 workgroup。
    fn dispatch(&self, pipeline: PipelineId, buffers: &[Buffer], groups: [u32; 3]) -> Result<()>;

    /// 等待设备完成所有已提交的工作。
    fn sync(&self) -> Result<()>;
}

/// 把 f32 切片按字节上传的便捷封装。
pub fn upload_f32<D: Device + ?Sized>(dev: &D, buffer: Buffer, data: &[f32]) -> Result<()> {
    dev.upload(buffer, bytemuck::cast_slice(data))
}

/// 批量上传 f32 切片（后端会合并成一次提交）。
pub fn upload_many_f32<D: Device + ?Sized>(dev: &D, items: &[(Buffer, &[f32])]) -> Result<()> {
    let pairs: Vec<(Buffer, &[u8])> = items
        .iter()
        .map(|(buffer, data)| (*buffer, bytemuck::cast_slice(data)))
        .collect();
    dev.upload_many(&pairs)
}

/// 把缓冲区下载成 f32 向量。
pub fn download_f32<D: Device + ?Sized>(dev: &D, buffer: Buffer) -> Result<Vec<f32>> {
    let bytes = dev.download(buffer)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::Invalid(format!(
            "缓冲区长度 {} 不是 4 的倍数，无法按 f32 解释",
            bytes.len()
        )));
    }
    // 空 buffer 必须早退：`bytemuck::cast_slice` 会对空 slice 做对齐检查，
    // 而空 `Vec<u8>` 的指针是 dangling（对齐 1），会 panic
    // （`cast_slice>TargetAlignmentGreaterAndInputNotAligned`）。
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    Ok(bytemuck::cast_slice(&bytes).to_vec())
}
