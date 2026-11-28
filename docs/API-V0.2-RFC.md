# gpulib-core API v0.2 RFC

状态：草案（2026-11-28）
目标：把当前“全局单命令缓冲 + 手工 buffer 生命周期”的研究型接口，升级成可长期使用的 compute runtime API；不引入图形、不引入自动微分。

## 1. 为什么要改

当前 `Device` 的约束：

- `dispatch` 全局累积，`sync` 全局等待；没有 stream / event。
- `create_buffer` / `destroy_buffer` 手工管理，`Buffer` 是 `Copy`，容易悬垂或漏释放。
- `compile` 只接受 `KernelSource::SpirV`；绑定只有 `Storage` / `Uniform`。
- 没有 `Caps`，调用方不知道 f16 / subgroup / push constant / timestamp 是否可用。
- 没有 `PipelineCache`、timestamp、device loss 错误分类。

这些问题不影响现有 28 个 kernel 的正确性，但会阻止第二后端和生产接入。

## 2. 目标 / 非目标

**目标**

- 显式 `Stream` / `Event`，支持多 queue 与 frames-in-flight。
- RAII buffer + `BufferView`（offset/len），支持子区间绑定。
- `KernelDesc` 支持 push constant、specialization、read-only/read-write binding。
- `Caps` 统一能力查询；没有的能力明确 `false` / `Unimplemented`。
- `PipelineCache` 可 load/save；同 kernel 不重复编译。
- 旧 API 有兼容路径，不要求一次性改完全部 examples。

**非目标**

- 图形 / surface / swapchain / render pass。
- WebGPU / 浏览器。
- 自动微分 / 训练框架。
- 跨后端着色器翻译（继续每个后端写自己的 kernel）。

## 3. 提议的 API

```rust
pub trait Device: Send + Sync {
    fn name(&self) -> &str;
    fn caps(&self) -> Caps;
    fn create_stream(&self, priority: Priority) -> Result<Stream>;
    fn alloc(&self, desc: BufferDesc) -> Result<Buffer>;
    fn compile(&self, desc: &KernelDesc) -> Result<Pipeline>;
    fn pipeline_cache(&self) -> &PipelineCache;
    fn wait_idle(&self) -> Result<()>;
}
```

`Buffer` 改为 RAII 句柄（内部 `Arc` 或后端句柄 + generation），Drop 时归还内存池；`BufferView` 只是 `{ buffer, offset, len }`，不拥有。

```rust
pub struct BufferDesc {
    pub len: usize,
    pub usage: BufferUsage,   // StorageRead | StorageReadWrite | Uniform | Staging
    pub memory: MemoryHint,   // DeviceLocal | HostVisible | Readback
    pub label: Option<String>,
}

pub struct BufferView {
    pub buffer: Buffer,
    pub offset: usize,
    pub len: usize,
}
```

```rust
pub trait Stream {
    fn upload(&self, dst: BufferView, src: &[u8]) -> Result<()>;
    fn download(&self, src: BufferView, dst: &mut [u8]) -> Result<()>;
    fn dispatch(&self, pipe: &Pipeline, args: &[Arg], grid: Grid) -> Result<()>;
    fn record(&self, event: &Event) -> Result<()>;
    fn wait(&self, event: &Event) -> Result<()>;
    fn sync(&self) -> Result<()>;
}

pub enum Arg<'a> {
    Buffer(BufferView),
    PushConstants(&'a [u8]),
}

pub struct Grid { pub groups: [u32; 3] }
```

### Graph（v0.2 新增）

固定 buffer / 固定 grid 的重复序列，允许把 host 端 N 次提交压成一次 graph replay：

```rust
pub trait Stream {
    // 已有方法...
    fn begin_capture(&self) -> Result<()>;
    fn end_capture(&self) -> Result<Graph>;
    fn capture<F>(&self, f: F) -> Result<Graph>
    where F: FnOnce() -> Result<()>;
}

pub trait Graph {
    fn replay(&self, stream: &Stream) -> Result<()>;
}
```

约束：

- `Caps::graph` 为 `true` 才可用；false / 无驱动符号时返回 `Unimplemented`。
- graph 捕获的是**具体 buffer 地址和具体 grid**；换 buffer / 换 shape 要重新 capture。
- 单 kernel 不值得套 graph（CUDA 上实测 11.9 µs/replay 反而高于直接 launch）。
- 多后端各自实现：CUDA `cuGraph*`、HIP `hipGraph*`、CANN graph；不共享实现。

`KernelDesc`：

```rust
pub struct KernelDesc {
    pub source: KernelSource,
    pub entry: String,
    pub workgroup: [u32; 3],
    pub bindings: Vec<Binding>,
    pub push_constants: usize,
    pub specialization: Vec<Specialization>,
}

pub struct Binding {
    pub kind: BindingKind,      // StorageRead / StorageReadWrite / Uniform
    pub index: u32,
}
```

`Caps` 已在 `gpulib-core` 落地；v0.2 只扩展字段，不改语义：

```rust
pub struct Caps {
    pub device_name: String,
    pub api_version: String,
    pub subgroup_ops: bool,
    pub subgroup_shuffle: bool,
    pub cooperative_matrix: bool,
    pub timestamp: bool,
    pub push_constants: bool,
    pub max_workgroup: [u32; 3],
    pub max_dispatch: [u32; 3],
    pub max_storage_buffer_range: usize,
    pub max_push_constant_size: usize,
    pub f16: bool,
    pub bf16: bool,
    pub fp8: bool,
    pub int8_dot: bool,
    pub descriptor_indexing: bool,
    pub multi_queue: bool,
    pub timeline: bool,
    pub graph: bool,
}
```

## 4. 兼容策略

分两步，不一次性打断现有调用方：

1. **v0.2a（加法）**：保留现有 `Device`；新增 `caps`（已做）、`PipelineCache`、`destroy_pipeline`、`descriptor_cache_len`。现有 examples 不改。
2. **v0.2b（新 façade）**：新增 `Runtime` / `Stream`，内部包旧 `Device`；examples 分批迁。旧 API 标 `#[deprecated]`，但不删。
3. **v0.3**：`Buffer` 改 RAII，提供 `Buffer::from_raw` 兼容；旧 `create_buffer` 保留为 `alloc_raw`。

当前进展（2026-11-29）：Vulkan 已落地 **最小 `Stream` / `Event`**——`create_stream`
返回独立 command buffer，`dispatch` 录制，`submit` 返回 `EventId`，`wait` / `sync`
显式等待；设备创建 1–2 个 compute queue，stream 轮询绑定。`upload` / `download`
暂未收进 stream；双 stream 基准已跑（`examples/bench_stream_overlap.rs` 同 pipeline 0.93–1.00×，
`bench_stream_overlap_independent.rs` 独立 conv/gemm 0.99×，`bench_stream_overlap_two_devices.rs`
双 VkDevice 0.98×，`bench_stream_overlap_multiproc.rs` 双进程 0.33×）；CUDA driver 探针
`scripts/cuda_overlap_probe.ps1` 跑到 2.00×，证明硬件能重叠、Vulkan 路径拿不到。
CUDA 后端已落地 `CudaStream` / `CudaGraph`：PTX vector_add 正确；1000 节点 graph replay
5.547 ms → 0.770 ms（7.20×）；`Caps.graph=true`。`BufferView` / `KernelDesc` 还没做。

## 5. 验收

- 现有 63 项 Vulkan 测试全过（`scripts/conformance.ps1`）。
- 同 kernel 两次 `compile` 返回同一 pipeline id（已实现）。
- 10k 次 dispatch / create-destroy 压力测试，`pool_stats.chunks` 稳定。
- 多 stream 两个独立 kernel 重叠 ≥1.2×（当前 0.93–1.00×，未达标）。
- `Caps` 在无 Vulkan / 无 Metal 设备时返回保守默认，不 panic。
- 旧 examples 至少保留一条迁移路径，不因为 API 改动全部失效。

## 6. 待决问题

- `Stream` 是 `&self` 还是 `&mut self`？倾向 `&self` + 内部队列，便于多线程提交。
- `Buffer` RAII 用 `Arc` 还是 generation handle？倾向 generation handle，避免 `Arc` 原子开销。
- push constant 在 Metal 上用 `setBytes` 模拟，`Caps.push_constants` 是否应为 true？倾向 true，但注明上限 4 KB。
- `PipelineCache` 的磁盘格式：后端自定义 blob，core 只存 `Vec<u8>`。
- 是否引入 `Tensor` 元数据（shape/stride/dtype）？v0.2 不做，留给 `gpulib-trit`。
