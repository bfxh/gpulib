//! Vulkan 后端（ash）。
//!
//! 设计约束：只做 compute——不创建 surface、不涉及图形管线。
//!
//! 当前实现（P1/P2/P3）：
//! - 内存：DEVICE_LOCAL 内存池 + best-fit 子分配，`pool_stats` 可验收泄漏；
//! - 命令：`dispatch` 累积到一个 command buffer，`sync` 一次提交并等待；
//! - 描述符：按 `(buffer 组合, binding 类型)` 缓存，池按需扩容；
//! - 拷贝：`upload_many` 合并提交，staging 复用；
//! - 回读：内置 `download_q8` / `download_f16` 在 GPU 内压缩；
//! - 流：`create_stream` 提供独立 command buffer + fence 事件（轮询 1～2 个 compute queue）。
//!
//! 仍未做：多 queue 负载重叠（基准 0.93–1.00×，未达标）、timestamp、pipeline cache 持久化、device loss 恢复。

use ash::vk;
use gpulib_core::{
    BindingKind, Buffer, BufferId, Caps, Device, Error, EventId, Kernel, KernelSource, PipelineId,
    Result, Stream,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// 内置量化 kernel（f32 → int8），让 `download_q8` 不必让调用方自己拼 kernel。
const QUANT_SPV: &[u8] = include_bytes!("../../../kernels/quantize_q8.spv");
/// 内置反量化 kernel（int8 → f32），让 `upload_q8` 对称于 `download_q8`。
const DEQUANT_SPV: &[u8] = include_bytes!("../../../kernels/dequantize_q8.spv");
/// 内置 fp16 打包 kernel（2 个 f32 → 1 个 u32 装 2 个 f16），让 `download_f16` 只回读一半。
const F16_SPV: &[u8] = include_bytes!("../../../kernels/pack_f16.spv");

/// IEEE 754 binary16 → f32。手写解包，避免为一次转换引入 `half` 依赖。
///
/// 三个分支：零/次正规数、Inf/NaN、正规数。次正规数需要把尾数左移到隐藏位置，
/// 同时指数按左移次数下调（初始 `127 - 15 + 1`）。
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31 // ±0
        } else {
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | (e << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13) // Inf / NaN
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

struct GpuBuffer {
    buffer: vk::Buffer,
    /// 所属内存块索引与块内偏移（内存池子分配）。
    chunk: usize,
    offset: u64,
    /// 对齐后实际占用（归还到空闲列表时用）。
    alloc_size: u64,
    len: usize,
}

/// 一块预分配的显存，由多个 buffer 子分配：bump 分配 + 空闲列表回收。
struct MemoryChunk {
    memory: vk::DeviceMemory,
    size: u64,
    used: u64,
    mem_type: u32,
    /// 空闲区间 `(offset, size)`，按 offset 排序；分配时首次适配。
    free: Vec<(u64, u64)>,
}

/// 内存池统计（由 `VulkanDevice::pool_stats` 返回）。
///
/// 用途：验收「长时间循环下显存不增长」——`chunks` 是 `vkAllocateMemory`
/// 的累计次数，稳定负载下它必须是常数，否则训练会持续吃显存。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// 显存块数（= 累计 `vkAllocateMemory` 次数）。
    pub chunks: usize,
    /// 块总容量（字节）。
    pub total_bytes: u64,
    /// 各块 bump 指针之和（含已回收、待复用但还没被再次拿走的空间）。
    pub bump_used: u64,
    /// 空闲列表里可复用的字节数。
    pub free_bytes: u64,
    /// 空闲区间个数，反映碎片化程度。
    pub free_ranges: usize,
    /// 存活 buffer 数。
    pub live_buffers: usize,
    /// 存活 buffer 的对齐后占用之和（真实在用显存）。
    pub live_bytes: u64,
}

/// 一个 cooperative matrix 的尺寸与类型组合（`VK_KHR_cooperative_matrix`）。
///
/// `m`/`n`/`k` 是矩阵形状，`a_type`/`b_type` 是乘数类型，`c_type` 是累加器，
/// `result_type` 是输出。设备会返回若干条，覆盖它支持的全部组合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoopMatProps {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: String,
    pub b_type: String,
    pub c_type: String,
    pub result_type: String,
    pub saturating_accumulation: bool,
    pub scope: String,
}

impl CoopMatProps {
    /// 人类可读的一行摘要，例如 `16x16x16 a=f16 b=f16 c=f32 r=f32 subgroup`。
    pub fn summary(&self) -> String {
        format!(
            "{}x{}x{} a={} b={} c={} r={} {}{}",
            self.m,
            self.n,
            self.k,
            self.a_type,
            self.b_type,
            self.c_type,
            self.result_type,
            self.scope,
            if self.saturating_accumulation {
                " sat"
            } else {
                ""
            }
        )
    }
}

/// Vulkan `VkVersion` → `major.minor.patch`。
fn version_string(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

/// `vk::ComponentTypeKHR` → 短名（`f16` / `i8` / …）。
fn component_type_name(t: vk::ComponentTypeKHR) -> String {
    match t {
        vk::ComponentTypeKHR::FLOAT16 => "f16",
        vk::ComponentTypeKHR::FLOAT32 => "f32",
        vk::ComponentTypeKHR::FLOAT64 => "f64",
        vk::ComponentTypeKHR::SINT8 => "i8",
        vk::ComponentTypeKHR::SINT16 => "i16",
        vk::ComponentTypeKHR::SINT32 => "i32",
        vk::ComponentTypeKHR::SINT64 => "i64",
        vk::ComponentTypeKHR::UINT8 => "u8",
        vk::ComponentTypeKHR::UINT16 => "u16",
        vk::ComponentTypeKHR::UINT32 => "u32",
        vk::ComponentTypeKHR::UINT64 => "u64",
        // ash 0.38 尚未定义 FP8 常量（VK_EXT_shader_float8 的枚举值），按规范数值识别。
        other if other.as_raw() == 1000491002 => "fp8_e4m3",
        other if other.as_raw() == 1000491003 => "fp8_e5m2",
        // NV 扩展里的低精度类型（16×16×16 + f32 累加，疑似 FP6/FP4），保留原始值。
        other if other.as_raw() == 1000141000 => "nv_lowp_1000141000",
        other => return format!("unknown({})", other.as_raw()),
    }
    .to_string()
}

/// `vk::ScopeKHR` → 短名。
fn scope_name(s: vk::ScopeKHR) -> String {
    match s {
        vk::ScopeKHR::DEVICE => "device",
        vk::ScopeKHR::WORKGROUP => "workgroup",
        vk::ScopeKHR::SUBGROUP => "subgroup",
        vk::ScopeKHR::QUEUE_FAMILY => "queue_family",
        other => return format!("unknown({})", other.as_raw()),
    }
    .to_string()
}

struct Pipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    /// 每个 binding 的类型（按 binding 序号），dispatch 时据此选 descriptor 类型。
    bindings: Vec<BindingKind>,
}

/// descriptor set 缓存键。
///
/// 必须同时包含 buffer id 和 binding 类型：同一个 buffer 组合被不同 kernel
/// 以 Storage / Uniform 绑定时，descriptor 类型不同，不能共用同一个 set。
#[derive(Clone, PartialEq, Eq, Hash)]
struct SetKey {
    buffers: Vec<u64>,
    bindings: Vec<BindingKind>,
}

struct SetEntry {
    set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    last_used: u64,
}

/// pipeline 复用键：同一份 SPIR-V + 入口 + workgroup + bindings 只编译一次。
#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    spirv_hash: u64,
    spirv_len: usize,
    entry: String,
    workgroup: [u32; 3],
    bindings: Vec<BindingKind>,
}

/// 缓存上限。超过后只在 `flush`（命令已提交并等待）时淘汰，避免释放仍在
/// 未提交 command buffer 里引用的 descriptor set。
const SET_CACHE_CAP: usize = 1024;

/// 单个 descriptor pool 的容量；不够时按需新建下一个 pool。
const DESC_POOL_SETS: u32 = 256;

/// host-visible 中转缓冲区（按需增长，复用）。
struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    cap: usize,
    /// 持久映射的指针（创建时 map 一次）。
    /// 反复 map/unmap 大块内存要反复填 TLB：实测 67 MB 回读只有 1.5 GB/s。
    mapped: usize,
}

struct Inner {
    buffers: HashMap<u64, GpuBuffer>,
    pipelines: HashMap<u64, Pipeline>,
    /// 按 binding 数量/类型缓存 descriptor set layout。
    layouts: HashMap<Vec<BindingKind>, vk::DescriptorSetLayout>,
    /// descriptor pool：第一个在 `make_inner` 创建，耗尽后按需追加。
    desc_pools: Vec<vk::DescriptorPool>,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    /// 内置量化 kernel 的 pipeline（首次 `download_q8` 时编译并缓存）。
    quant_pipeline: Option<PipelineId>,
    /// 内置反量化 kernel 的 pipeline（首次 `upload_q8` 时编译并缓存）。
    dequant_pipeline: Option<PipelineId>,
    /// 内置 fp16 打包 kernel 的 pipeline（首次 `download_f16` 时编译并缓存）。
    f16_pipeline: Option<PipelineId>,
    /// 异步 dispatch 留下的临时 buffer：等 `sync` 提交并完成后统一释放。
    pending_free: Vec<Buffer>,
    /// 上传/回读用的 host-visible 中转（对应 gpu.rs 里的 staging 模式）。
    staging: Option<Staging>,
    /// descriptor set 按 (buffer 组合, binding 类型) 缓存。
    set_cache: HashMap<SetKey, SetEntry>,
    /// 单调递增的 LRU 时钟。
    set_clock: u64,
    /// 同 kernel 重复 `compile` 直接复用 pipeline。
    pipeline_cache: HashMap<PipelineKey, PipelineId>,
    /// 已提交但尚未等待的 stream 事件。
    events: HashMap<u64, vk::Fence>,
    /// 命令缓冲是否正在累积（P1 批处理：多次 dispatch 一次 submit）。
    cmd_open: bool,
    /// 预分配的显存块，buffer 从里面 bump 子分配（P2：常驻/复用）。
    chunks: Vec<MemoryChunk>,
    next_id: u64,
}

/// 一个 Vulkan 计算设备。
pub struct VulkanDevice {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    #[allow(dead_code)]
    physical: vk::PhysicalDevice,
    /// 默认队列（queue 0），旧 Device API 用它。
    queue: vk::Queue,
    /// 所有已创建的 compute queue；Stream 轮流绑定。
    queues: Vec<vk::Queue>,
    /// Stream 创建计数，用于轮询 queue。
    next_stream: AtomicUsize,
    #[allow(dead_code)]
    queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    inner: Mutex<Inner>,
    /// 串行化「写 staging → 提交拷贝」整段。
    ///
    /// staging 是所有 upload/download 复用的一块中转缓冲，而 `upload` 原本是
    /// 「锁内写 staging → 解锁 → `submit_copy` 重新加锁提交」——中间那段窗口里
    /// 另一个线程会覆盖 staging，导致数据串写。这把锁把整段串起来。
    /// 加锁顺序固定为 `staging_lock → inner`，不会与 `inner` 形成环。
    staging_lock: Mutex<()>,
    /// 设备是否支持 `VK_KHR_cooperative_matrix`（创建时据此决定是否启用扩展）。
    has_coopmat: bool,
    /// 当前已启用的能力快照。
    caps: Caps,
    name: String,
}

impl VulkanDevice {
    pub fn new() -> Result<Self> {
        // SAFETY: ash 的 FFI 调用；loader 由显卡驱动提供。
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| Error::Backend(format!("加载 Vulkan loader 失败：{e}")))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"gpulib")
            .api_version(vk::make_api_version(0, 1, 1, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| Error::Backend(format!("创建 instance 失败：{e}")))?;

        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| Error::Backend(format!("枚举物理设备失败：{e}")))?;
        if physicals.is_empty() {
            return Err(Error::Backend("没有可用的 Vulkan 物理设备".into()));
        }

        let mut chosen: Option<(vk::PhysicalDevice, u32, String, u32, u32)> = None;
        for &physical in &physicals {
            let props = unsafe { instance.get_physical_device_properties(physical) };
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            for (family_index, family) in families.iter().enumerate() {
                if std::env::var_os("GPULIB_DEBUG_QUEUES").is_some() {
                    eprintln!(
                        "[gpulib] queue family {family_index}: count={} flags={:?}",
                        family.queue_count, family.queue_flags
                    );
                }
                if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    // timestamp / 队列数量都按选中的队列族记录。
                    chosen = Some((
                        physical,
                        family_index as u32,
                        name,
                        family.timestamp_valid_bits,
                        family.queue_count,
                    ));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let Some((physical, queue_family, name, timestamp_bits, family_queues)) = chosen else {
            return Err(Error::Backend("没有带 compute 队列的 Vulkan 设备".into()));
        };
        // 创建 1～2 个 compute queue：stream 轮流绑定，默认 API 仍用 queue 0。
        let queue_count = (family_queues.min(2).max(1)) as usize;

        // 能力探测：设备支持 cooperative matrix 时才启用扩展（P0 张量核实验的前置）。
        let has_coopmat = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map(|exts| {
                exts.iter().any(|e| {
                    // SAFETY: 驱动返回的 extension_name 是以 NUL 结尾的字符串。
                    unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) }
                        .to_str()
                        .map(|s| s == "VK_KHR_cooperative_matrix")
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);

        let priorities = vec![1.0f32; queue_count];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let queue_infos = [queue_info];
        // ash 0.38 的 `enabled_extension_names` 收 `&[*const c_char]`。
        let mut device_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if has_coopmat {
            device_exts.push(c"VK_KHR_cooperative_matrix".as_ptr());
        }
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_exts);
        let device = unsafe { instance.create_device(physical, &device_info, None) }
            .map_err(|e| Error::Backend(format!("创建逻辑设备失败：{e}")))?;
        let queues: Vec<vk::Queue> = (0..queue_count)
            .map(|i| unsafe { device.get_device_queue(queue_family, i as u32) })
            .collect();
        let queue = queues[0];

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let inner = Self::make_inner(&device, queue_family)?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let limits = props.limits;
        // 只报告“当前已经启用”的能力。f16/bf16/fp8/int8_dot/descriptor_indexing/
        // timeline 的扩展没有在 create_device 启用，所以这里一律 false，避免调用方
        // 按 Caps 选到实际不可用的路径。
        let caps = Caps {
            device_name: name.clone(),
            api_version: version_string(props.api_version),
            subgroup_ops: true,
            subgroup_shuffle: false,
            cooperative_matrix: has_coopmat,
            timestamp: timestamp_bits > 0,
            push_constants: limits.max_push_constants_size > 0,
            max_workgroup: limits.max_compute_work_group_size,
            max_dispatch: limits.max_compute_work_group_count,
            max_storage_buffer_range: limits.max_storage_buffer_range as usize,
            max_push_constant_size: limits.max_push_constants_size as usize,
            f16: false,
            bf16: false,
            fp8: false,
            int8_dot: false,
            descriptor_indexing: false,
            // 实际创建了 1～2 个 compute queue；Stream 轮流绑定。
            multi_queue: queue_count > 1,
            timeline: false,
            graph: false,
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            physical,
            queue,
            queues,
            next_stream: AtomicUsize::new(0),
            queue_family,
            mem_props,
            inner: Mutex::new(inner),
            staging_lock: Mutex::new(()),
            has_coopmat,
            caps,
            name: format!("vulkan/{name}"),
        })
    }

    fn make_inner(device: &ash::Device, queue_family: u32) -> Result<Inner> {
        let desc_pool = Self::create_descriptor_pool(device)?;

        let cmd_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&cmd_pool_info, None) }
            .map_err(|e| Error::Backend(format!("创建命令池失败：{e}")))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_bufs = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| Error::Backend(format!("分配命令缓冲失败：{e}")))?;

        Ok(Inner {
            buffers: HashMap::new(),
            pipelines: HashMap::new(),
            layouts: HashMap::new(),
            desc_pools: vec![desc_pool],
            cmd_pool,
            cmd_buf: cmd_bufs[0],
            quant_pipeline: None,
            dequant_pipeline: None,
            f16_pipeline: None,
            pending_free: Vec::new(),
            staging: None,
            set_cache: HashMap::new(),
            set_clock: 0,
            pipeline_cache: HashMap::new(),
            events: HashMap::new(),
            cmd_open: false,
            chunks: Vec::new(),
            next_id: 1,
        })
    }

    /// 创建一个 descriptor pool。单个 pool 不够时由 `alloc_descriptor_set` 追加。
    fn create_descriptor_pool(device: &ash::Device) -> Result<vk::DescriptorPool> {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 4096,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1024,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&sizes)
            .max_sets(DESC_POOL_SETS)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| Error::Backend(format!("创建 descriptor pool 失败：{e}")))
    }

    /// 分配一个 descriptor set；当前 pool 满时自动追加新 pool 再重试。
    fn alloc_descriptor_set(
        &self,
        inner: &mut Inner,
        set_layout: vk::DescriptorSetLayout,
    ) -> Result<(vk::DescriptorPool, vk::DescriptorSet)> {
        let set_layouts = [set_layout];
        // 正常最多追加 1～2 个 pool；8 次兜底，避免驱动持续返回
        // OUT_OF_POOL_MEMORY 时无限建 pool。
        for _ in 0..8 {
            let pool = *inner
                .desc_pools
                .last()
                .ok_or_else(|| Error::Backend("descriptor pool 列表为空".into()))?;
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&set_layouts);
            match unsafe { self.device.allocate_descriptor_sets(&alloc) } {
                Ok(sets) => return Ok((pool, sets[0])),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY)
                | Err(vk::Result::ERROR_FRAGMENTED_POOL) => {
                    let new_pool = Self::create_descriptor_pool(&self.device)?;
                    inner.desc_pools.push(new_pool);
                    // 下一轮从新 pool 分配。
                }
                Err(e) => return Err(Error::Backend(format!("分配 descriptor set 失败：{e:?}"))),
            }
        }
        Err(Error::Backend("descriptor pool 扩容重试 8 次仍失败".into()))
    }

    fn find_memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Result<u32> {
        for i in 0..self.mem_props.memory_type_count {
            if bits & (1 << i) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(want)
            {
                return Ok(i);
            }
        }
        Err(Error::Backend("找不到满足要求的内存类型".into()))
    }

    /// 从内存池分配：先空闲列表 best-fit，再 bump，最后新建一整块（64 MB 起）。
    ///
    /// `destroy_buffer` 把空间归还到所属块的空闲列表并合并相邻区间（`pool_free`），
    /// 所以稳态训练循环下块数恒定（`bench_pool_recycle` 验收：200 轮恒为 1 块）。
    /// best-fit 挑「够用的最小空闲区间」，避免拿大块去切小请求——首次适配在形状抖动时
    /// 会切碎大块，导致后续大分配只能新建块（`bench_pool_bestfit` 验收：1 块 vs 2 块）。
    /// 返回 `(块索引, 块内偏移, 对齐后大小)`。
    fn pool_alloc(
        device: &ash::Device,
        chunks: &mut Vec<MemoryChunk>,
        size: u64,
        alignment: u64,
        mem_type: u32,
    ) -> Result<(usize, u64, u64)> {
        let align = alignment.max(256);
        let need = size.div_ceil(align) * align;

        // 1) 空闲列表 best-fit：在所有块里挑「够用的最小空闲区间」。
        //    代价是一次全扫描；空闲区间通常只有个位数，可忽略。
        let mut best: Option<(usize, usize, u64, u64)> = None; // (块, 区间下标, 偏移, 长度)
        for (idx, chunk) in chunks.iter().enumerate() {
            if chunk.mem_type != mem_type {
                continue;
            }
            for (pos, &(offset, len)) in chunk.free.iter().enumerate() {
                if len >= need && best.is_none_or(|(_, _, _, blen)| len < blen) {
                    best = Some((idx, pos, offset, len));
                }
            }
        }
        if let Some((idx, pos, offset, len)) = best {
            let chunk = &mut chunks[idx];
            chunk.free.remove(pos);
            let rest = len - need;
            if rest > 0 {
                chunk.free.push((offset + need, rest));
                chunk.free.sort_by_key(|(o, _)| *o);
            }
            return Ok((idx, offset, need));
        }

        // 2) 已有块 bump
        for (idx, chunk) in chunks.iter_mut().enumerate() {
            if chunk.mem_type == mem_type && chunk.size - chunk.used >= need {
                let offset = chunk.used;
                chunk.used += need;
                return Ok((idx, offset, need));
            }
        }

        // 3) 新建块
        let cap = need.max(64 << 20);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(cap)
            .memory_type_index(mem_type);
        // SAFETY: 块由 Inner 持有，Drop 时统一释放。
        let memory = unsafe { device.allocate_memory(&alloc, None) }
            .map_err(|e| Error::Backend(format!("分配显存块失败：{e}")))?;
        chunks.push(MemoryChunk {
            memory,
            size: cap,
            used: need,
            mem_type,
            free: Vec::new(),
        });
        Ok((chunks.len() - 1, 0, need))
    }

    /// 把一段空间归还到所属块的空闲列表，并合并相邻区间。
    fn pool_free(chunks: &mut [MemoryChunk], chunk: usize, offset: u64, size: u64) {
        let Some(c) = chunks.get_mut(chunk) else {
            return;
        };
        c.free.push((offset, size));
        c.free.sort_by_key(|(o, _)| *o);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(c.free.len());
        for (o, s) in c.free.drain(..) {
            if let Some((prev_o, prev_s)) = merged.last_mut() {
                if *prev_o + *prev_s == o {
                    *prev_s += s;
                    continue;
                }
            }
            merged.push((o, s));
        }
        c.free = merged;
    }

    /// 内存池统计：验收「长时间循环下显存不增长」。
    ///
    /// `bump_used` 含已回收、待复用的空间，所以真实占用看 `live_bytes`
    /// （存活 buffer 的对齐后占用之和）；`chunks` 则是 `vkAllocateMemory` 次数。
    pub fn pool_stats(&self) -> PoolStats {
        let inner = self.inner.lock().expect("锁被污染");
        let mut stats = PoolStats {
            chunks: inner.chunks.len(),
            live_buffers: inner.buffers.len(),
            ..PoolStats::default()
        };
        for chunk in &inner.chunks {
            stats.total_bytes += chunk.size;
            stats.bump_used += chunk.used;
            stats.free_ranges += chunk.free.len();
            stats.free_bytes += chunk.free.iter().map(|(_, len)| *len).sum::<u64>();
        }
        stats.live_bytes = inner.buffers.values().map(|b| b.alloc_size).sum();
        stats
    }

    /// 枚举设备支持的 cooperative matrix 组合。
    ///
    /// 返回空 `Vec` 表示设备/驱动没有 `VK_KHR_cooperative_matrix`
    /// （此时创建设备时也没有启用该扩展）。
    pub fn cooperative_matrix_properties(&self) -> Result<Vec<CoopMatProps>> {
        if !self.has_coopmat {
            return Ok(Vec::new());
        }
        let cm = ash::khr::cooperative_matrix::Instance::new(&self._entry, &self.instance);
        // SAFETY: 扩展已在创建设备时启用（`has_coopmat` 为真）。
        let raw = unsafe { cm.get_physical_device_cooperative_matrix_properties(self.physical) }
            .map_err(|e| Error::Backend(format!("枚举 cooperative matrix 属性失败：{e}")))?;
        Ok(raw
            .into_iter()
            .map(|p| CoopMatProps {
                m: p.m_size,
                n: p.n_size,
                k: p.k_size,
                a_type: component_type_name(p.a_type),
                b_type: component_type_name(p.b_type),
                c_type: component_type_name(p.c_type),
                result_type: component_type_name(p.result_type),
                saturating_accumulation: p.saturating_accumulation != 0,
                scope: scope_name(p.scope),
            })
            .collect())
    }

    /// 取 device buffer 的字节长度。
    fn buffer_len(&self, buffer: Buffer) -> Result<usize> {
        let inner = self.inner.lock().expect("锁被污染");
        let gpu = inner
            .buffers
            .get(&buffer.id.0)
            .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
        Ok(gpu.len)
    }

    /// 把 device buffer 拷到 staging，并在持锁期间以 `(只读指针, 字节数)` 交给闭包。
    ///
    /// staging 是复用的一块，闭包内**不得**再发起 `upload`/`download`（会覆写它），
    /// 也不得再锁 `inner`（会自锁）。用于「拷回来就地处理」，省掉一次中转 memcpy。
    fn with_staging<T>(&self, buffer: Buffer, f: impl FnOnce(*const u8, usize) -> T) -> Result<T> {
        // 持锁到函数结束（含闭包执行）：确保闭包读 staging 时没有别的线程覆写它。
        let _staging_guard = self.staging_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (src, len) = {
            let inner = self.inner.lock().expect("锁被污染");
            let gpu = inner
                .buffers
                .get(&buffer.id.0)
                .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
            (gpu.buffer, gpu.len)
        };
        let staging_buffer = {
            let mut inner = self.inner.lock().expect("锁被污染");
            Self::ensure_staging(&self.device, &self.mem_props, &mut inner.staging, len)?;
            inner.staging.as_ref().expect("刚建好").buffer
        };
        self.submit_copy(src, staging_buffer, len as u64)?;
        let inner = self.inner.lock().expect("锁被污染");
        let staging = inner.staging.as_ref().expect("刚建好");
        Ok(f(staging.mapped as *const u8, len))
    }

    /// 确保 staging 容量 ≥ need（不足则按 2 的幂重建），复用同一块中转。
    fn ensure_staging(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        staging: &mut Option<Staging>,
        need: usize,
    ) -> Result<()> {
        if let Some(s) = staging.as_ref() {
            if s.cap >= need {
                return Ok(());
            }
        }
        if let Some(old) = staging.take() {
            // SAFETY: 旧 staging 已不再被引用（submit_copy 同步完成）。
            unsafe {
                device.unmap_memory(old.memory);
                device.destroy_buffer(old.buffer, None);
                device.free_memory(old.memory, None);
            }
        }
        let cap = need.next_power_of_two().max(4096);
        let buffer_info = vk::BufferCreateInfo::default()
            .size(cap as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: 句柄由 Staging 持有，替换或销毁时释放。
        unsafe {
            let buffer = device
                .create_buffer(&buffer_info, None)
                .map_err(|e| Error::Backend(format!("创建 staging buffer 失败：{e}")))?;
            let req = device.get_buffer_memory_requirements(buffer);
            // staging 内存的优先级（Vulkan 经典陷阱）：
            //   1) HOST_VISIBLE | HOST_COHERENT | HOST_CACHED —— CPU 读回快
            //   2) HOST_VISIBLE | HOST_COHERENT（不可缓存，write-combined）—— CPU 读回极慢
            //   3) DEVICE_LOCAL | HOST_VISIBLE（reBAR/BAR）—— 兜底
            // 缺 HOST_CACHED 时实测 4 MB memcpy 要 33 ms（0.12 GB/s）。
            let mut cached: Option<u32> = None;
            let mut plain: Option<u32> = None;
            let mut fallback: Option<u32> = None;
            for i in 0..mem_props.memory_type_count {
                if req.memory_type_bits & (1 << i) == 0 {
                    continue;
                }
                let flags = mem_props.memory_types[i as usize].property_flags;
                if !flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ) {
                    continue;
                }
                if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    fallback = fallback.or(Some(i));
                } else if flags.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
                    cached = Some(i);
                    break;
                } else {
                    plain = plain.or(Some(i));
                }
            }
            let mem_type = cached.or(plain).or(fallback);
            let Some(mem_type) = mem_type else {
                return Err(Error::Backend("找不到 host-visible 内存类型".into()));
            };
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = device
                .allocate_memory(&alloc, None)
                .map_err(|e| Error::Backend(format!("分配 staging 内存失败：{e}")))?;
            device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| Error::Backend(format!("绑定 staging 内存失败：{e}")))?;
            // 持久映射：只 map 一次，后续读写直接用指针，避免反复 TLB 填充。
            let mapped = device
                .map_memory(memory, 0, cap as u64, vk::MemoryMapFlags::empty())
                .map_err(|e| Error::Backend(format!("持久 map staging 失败：{e}")))?
                as usize;
            *staging = Some(Staging {
                buffer,
                memory,
                cap,
                mapped,
            });
        }
        Ok(())
    }

    /// 提交一次 buffer→buffer 拷贝并等待完成（同步）。
    fn submit_copy(&self, src: vk::Buffer, dst: vk::Buffer, len: u64) -> Result<()> {
        self.submit_copies(&[(src, dst, 0, 0, len)])
    }

    /// 一次提交多条 buffer→buffer 拷贝并等待完成（P3：把 N 次 fence 压成 1 次）。
    fn submit_copies(&self, copies: &[(vk::Buffer, vk::Buffer, u64, u64, u64)]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        // 先提交累积的 dispatch，避免命令缓冲状态冲突。
        self.flush()?;
        let inner = self.inner.lock().expect("锁被污染");
        let cmd = inner.cmd_buf;
        // SAFETY: 命令缓冲复用前都已等待上一次提交完成。
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Backend(format!("重置命令缓冲失败：{e}")))?;
            let begin = vk::CommandBufferBeginInfo::default();
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| Error::Backend(format!("begin_command_buffer 失败：{e}")))?;
            for (src, dst, src_off, dst_off, len) in copies {
                let region = vk::BufferCopy {
                    src_offset: *src_off,
                    dst_offset: *dst_off,
                    size: *len,
                };
                self.device.cmd_copy_buffer(cmd, *src, *dst, &[region]);
            }
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Backend(format!("end_command_buffer 失败：{e}")))?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let fence_info = vk::FenceCreateInfo::default();
            let fence = self
                .device
                .create_fence(&fence_info, None)
                .map_err(|e| Error::Backend(format!("创建 fence 失败：{e}")))?;
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|e| Error::Backend(format!("queue_submit 失败：{e}")))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| Error::Backend(format!("等待 fence 失败：{e}")))?;
            self.device.destroy_fence(fence, None);
        }
        Ok(())
    }

    fn descriptor_set_layout(
        &self,
        device: &ash::Device,
        bindings: &[BindingKind],
    ) -> Result<vk::DescriptorSetLayout> {
        let entries: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(match kind {
                        BindingKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
                        BindingKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                    })
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries);
        // SAFETY: 创建后由调用方缓存并在 Drop 里销毁。
        unsafe { device.create_descriptor_set_layout(&info, None) }
            .map_err(|e| Error::Backend(format!("创建 descriptor set layout 失败：{e}")))
    }

    /// 把一次 dispatch 记录到指定 command buffer。调用方负责 begin/end。
    fn record_dispatch(
        &self,
        inner: &mut Inner,
        cmd: vk::CommandBuffer,
        pipeline: PipelineId,
        buffers: &[Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        let Some(pipe) = inner.pipelines.get(&pipeline.0) else {
            return Err(Error::Invalid(format!("未知 pipeline id {}", pipeline.0)));
        };
        if buffers.len() != pipe.bindings.len() {
            return Err(Error::Invalid(format!(
                "binding 数不匹配：kernel 需要 {}，传入 {}",
                pipe.bindings.len(),
                buffers.len()
            )));
        }
        let (vk_pipeline, vk_layout, set_layout) = (pipe.pipeline, pipe.layout, pipe.set_layout);
        let binding_kinds = pipe.bindings.clone();

        // 收集 buffer 句柄，并生成缓存键（buffer id + binding 类型）。
        let mut vk_buffers = Vec::with_capacity(buffers.len());
        let mut buffer_ids = Vec::with_capacity(buffers.len());
        for b in buffers {
            let gpu = inner
                .buffers
                .get(&b.id.0)
                .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", b.id.0)))?;
            vk_buffers.push(gpu.buffer);
            buffer_ids.push(b.id.0);
        }
        let key = SetKey {
            buffers: buffer_ids,
            bindings: binding_kinds.clone(),
        };

        // SAFETY: 句柄都来自本 device；命令由调用方在提交前保持 command buffer 打开。
        unsafe {
            // descriptor set 按 (buffer 组合, binding 类型) 缓存。
            let clock = inner.set_clock;
            inner.set_clock += 1;
            let set = match inner.set_cache.get_mut(&key) {
                Some(entry) => {
                    entry.last_used = clock;
                    entry.set
                }
                None => {
                    let (pool, set) = self.alloc_descriptor_set(inner, set_layout)?;
                    let infos: Vec<vk::DescriptorBufferInfo> = vk_buffers
                        .iter()
                        .map(|b| {
                            vk::DescriptorBufferInfo::default()
                                .buffer(*b)
                                .offset(0)
                                .range(vk::WHOLE_SIZE)
                        })
                        .collect();
                    let writes: Vec<vk::WriteDescriptorSet> = (0..vk_buffers.len())
                        .map(|i| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(i as u32)
                                .descriptor_type(match binding_kinds[i] {
                                    BindingKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
                                    BindingKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                                })
                                .buffer_info(&infos[i..i + 1])
                        })
                        .collect();
                    self.device.update_descriptor_sets(&writes, &[]);
                    inner.set_cache.insert(
                        key,
                        SetEntry {
                            set,
                            pool,
                            last_used: clock,
                        },
                    );
                    set
                }
            };

            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, vk_pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                vk_layout,
                0,
                &[set],
                &[],
            );
            self.device
                .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);

            // dispatch 之间加屏障，保证下一个 kernel 看到上一次的写入。
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// 等待一个 stream 事件，并从事件表移除。
    fn wait_event(&self, event: EventId) -> Result<()> {
        let mut inner = self.inner.lock().expect("锁被污染");
        let Some(fence) = inner.events.remove(&event.0) else {
            return Err(Error::Invalid(format!("未知 event id {}", event.0)));
        };
        // SAFETY: fence 由本 device 创建；等待后销毁。
        unsafe {
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| Error::Backend(format!("等待 stream event 失败：{e}")))?;
            self.device.destroy_fence(fence, None);
        }
        Ok(())
    }

    /// 等待所有已提交 stream 事件；设备 idle 或销毁前调用。
    ///
    /// 不在这里移除事件：`Stream::Sync` / `Drop` 之后还可能调用 `wait`，
    /// 事件表由 `wait_event` 负责销毁。设备 Drop 时 stream 已先 Drop，表应为空。
    fn wait_all_events(&self) -> Result<()> {
        let fences: Vec<vk::Fence> = {
            let inner = self.inner.lock().expect("锁被污染");
            inner.events.values().copied().collect()
        };
        if fences.is_empty() {
            return Ok(());
        }
        // SAFETY: fence 由本 device 创建；这里只等待，不销毁。
        unsafe {
            self.device
                .wait_for_fences(&fences, true, u64::MAX)
                .map_err(|e| Error::Backend(format!("等待全部 stream event 失败：{e}")))?;
        }
        Ok(())
    }
}

impl Device for VulkanDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn caps(&self) -> Caps {
        self.caps.clone()
    }

    fn create_stream(&self) -> Result<Box<dyn Stream + '_>> {
        let idx = self.next_stream.fetch_add(1, Ordering::Relaxed);
        let queue_idx = idx % self.queues.len();
        let queue = self.queues[queue_idx];
        if std::env::var_os("GPULIB_DEBUG_QUEUES").is_some() {
            eprintln!(
                "gpulib: stream {idx} -> queue {queue_idx}/{} ({queue:?})",
                self.queues.len()
            );
        }
        Ok(Box::new(VulkanStream::new(self, queue)?))
    }

    fn create_buffer(&self, len: usize) -> Result<Buffer> {
        let mut inner = self.inner.lock().expect("锁被污染");
        let buffer_info = vk::BufferCreateInfo::default()
            .size(len as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: 句柄在 destroy_buffer / Drop 时销毁。
        let buffer = unsafe { self.device.create_buffer(&buffer_info, None) }
            .map_err(|e| Error::Backend(format!("创建 buffer 失败：{e}")))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        // 计算用显存（DEVICE_LOCAL），对应 gpu.rs 里 STORAGE buffer 的用法；
        // 找不到时退回 host-visible（集成显卡/受限环境）。
        let mem_type = self
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|_| {
                self.find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            })?;
        // P2：从内存池子分配（有空闲先复用，否则 bump 或新建块）。
        let (chunk, offset, alloc_size) = Self::pool_alloc(
            &self.device,
            &mut inner.chunks,
            req.size,
            req.alignment,
            mem_type,
        )?;
        let memory = inner.chunks[chunk].memory;
        unsafe { self.device.bind_buffer_memory(buffer, memory, offset) }
            .map_err(|e| Error::Backend(format!("绑定 buffer 内存失败：{e}")))?;

        let id = inner.next_id;
        inner.next_id += 1;
        inner.buffers.insert(
            id,
            GpuBuffer {
                buffer,
                chunk,
                offset,
                alloc_size,
                len,
            },
        );
        Ok(Buffer {
            id: BufferId(id),
            len,
        })
    }

    fn destroy_buffer(&self, buffer: Buffer) -> Result<()> {
        // 先提交并等待已累积的命令，再等 stream 事件，避免销毁仍在 command buffer
        // 或仍在飞 command buffer 里引用的 buffer。
        self.flush()?;
        self.wait_all_events()?;
        let mut inner = self.inner.lock().expect("锁被污染");
        if let Some(gpu) = inner.buffers.remove(&buffer.id.0) {
            // SAFETY: 句柄由这个 buffer 独占；空间归还到内存池的空闲列表。
            unsafe { self.device.destroy_buffer(gpu.buffer, None) };
            Self::pool_free(&mut inner.chunks, gpu.chunk, gpu.offset, gpu.alloc_size);
        }
        // 引用该 buffer 的 descriptor set 必须失效，否则会悬垂。
        let mut stale = Vec::new();
        inner.set_cache.retain(|key, entry| {
            if key.buffers.contains(&buffer.id.0) {
                stale.push((entry.pool, entry.set));
                false
            } else {
                true
            }
        });
        for (pool, set) in stale {
            // SAFETY: 池带 FREE_DESCRIPTOR_SET，命令已等待完成。
            unsafe {
                let _ = self.device.free_descriptor_sets(pool, &[set]);
            }
        }
        Ok(())
    }

    fn upload(&self, buffer: Buffer, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        // 持锁到函数结束：保证「写 staging」与「提交拷贝」不被其他线程插入。
        let _staging_guard = self.staging_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dst = {
            let inner = self.inner.lock().expect("锁被污染");
            let gpu = inner
                .buffers
                .get(&buffer.id.0)
                .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
            if data.len() > gpu.len {
                return Err(Error::Invalid(format!(
                    "上传 {} 字节超过 buffer 容量 {}",
                    data.len(),
                    gpu.len
                )));
            }
            gpu.buffer
        };

        // 1) 写进 host-visible staging（对应 gpu.rs 的 staging 中转）。
        let staging_buffer = {
            let mut inner = self.inner.lock().expect("锁被污染");
            Self::ensure_staging(
                &self.device,
                &self.mem_props,
                &mut inner.staging,
                data.len(),
            )?;
            let staging = inner.staging.as_ref().expect("刚建好");
            // SAFETY: staging 是持久映射的 HOST_VISIBLE|HOST_COHERENT 内存。
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped as *mut u8, data.len());
            }
            staging.buffer
        };

        // 2) staging → 显存
        self.submit_copy(staging_buffer, dst, data.len() as u64)
    }

    fn upload_many(&self, items: &[(Buffer, &[u8])]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        // 同上：整段持 staging 锁，避免并发 upload 互相覆盖中转缓冲。
        let _staging_guard = self.staging_lock.lock().unwrap_or_else(|e| e.into_inner());
        // 1) 解析目标句柄 + 规划 staging 布局（连续排布）
        let mut plan: Vec<(vk::Buffer, u64, usize)> = Vec::with_capacity(items.len());
        let mut total = 0usize;
        {
            let inner = self.inner.lock().expect("锁被污染");
            for (buffer, data) in items {
                let gpu = inner
                    .buffers
                    .get(&buffer.id.0)
                    .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
                if data.len() > gpu.len {
                    return Err(Error::Invalid(format!(
                        "上传 {} 字节超过 buffer 容量 {}",
                        data.len(),
                        gpu.len
                    )));
                }
                plan.push((gpu.buffer, total as u64, data.len()));
                total += data.len();
            }
        }
        if total == 0 {
            return Ok(());
        }

        // 2) 一次性写进 staging（只 map/unmap 一次）
        let staging_buffer = {
            let mut inner = self.inner.lock().expect("锁被污染");
            Self::ensure_staging(&self.device, &self.mem_props, &mut inner.staging, total)?;
            let staging = inner.staging.as_ref().expect("刚建好");
            // SAFETY: staging 是持久映射的 HOST_VISIBLE|HOST_COHERENT 内存。
            unsafe {
                let base = staging.mapped as *mut u8;
                for ((_, data), (_, offset, _)) in items.iter().zip(&plan) {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        base.add(*offset as usize),
                        data.len(),
                    );
                }
            }
            staging.buffer
        };

        // 3) 一次提交多条 copy（P3：N 次 fence → 1 次）
        let copies: Vec<(vk::Buffer, vk::Buffer, u64, u64, u64)> = plan
            .iter()
            .map(|(dst, offset, len)| (staging_buffer, *dst, *offset, 0, *len as u64))
            .collect();
        self.submit_copies(&copies)
    }

    fn download(&self, buffer: Buffer) -> Result<Vec<u8>> {
        let len = self.buffer_len(buffer)?;
        let mut out = vec![0u8; len];
        if len == 0 {
            return Ok(out);
        }

        // 从 staging 读回：多线程 memcpy
        // 单线程对大块只有 ~3 GB/s（67 MB 需 22 ms），按 1 MB 粒度切给多条线程。
        self.with_staging(buffer, |src_addr, len| {
            let src = src_addr as usize;
            let out_addr = out.as_mut_ptr() as usize;
            let nthreads = (len / (1 << 20)).clamp(1, 4);
            let chunk = len.div_ceil(nthreads);
            // SAFETY: 各线程写 out 的不重叠区间；staging 是持久映射的只读源，提交已完成。
            unsafe {
                std::thread::scope(|scope| {
                    for t in 0..nthreads {
                        let off = t * chunk;
                        if off >= len {
                            break;
                        }
                        let size = (len - off).min(chunk);
                        scope.spawn(move || {
                            std::ptr::copy_nonoverlapping(
                                (src + off) as *const u8,
                                (out_addr + off) as *mut u8,
                                size,
                            );
                        });
                    }
                });
            }
        })?;
        Ok(out)
    }

    fn download_q8(&self, buffer: Buffer, scale: f32) -> Result<Vec<i8>> {
        // f32 元素数 = 字节数 / 4
        let n = {
            let inner = self.inner.lock().expect("锁被污染");
            let gpu = inner
                .buffers
                .get(&buffer.id.0)
                .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
            gpu.len / 4
        };
        if n == 0 {
            return Ok(Vec::new());
        }
        let qn = n.div_ceil(4); // 打包后的 u32 个数

        // 临时 buffer：int8 结果 + 参数（qn, scale）
        let qbuf = self.create_buffer(qn * 4)?;
        let pbuf = {
            let b = self.create_buffer(16)?;
            let mut bytes = Vec::with_capacity(16);
            bytes.extend_from_slice(&(qn as u32).to_le_bytes());
            bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
            bytes.resize(16, 0);
            self.upload(b, &bytes)?;
            b
        };

        // 取或建量化 pipeline（首次调用时编译，之后复用）
        let pipe = {
            let cached = {
                let inner = self.inner.lock().expect("锁被污染");
                inner.quant_pipeline
            };
            match cached {
                Some(p) => p,
                None => {
                    let spv: Vec<u32> = QUANT_SPV
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let kernel = Kernel {
                        source: KernelSource::SpirV(spv),
                        entry: "main".to_string(),
                        workgroup: [256, 1, 1],
                        bindings: vec![
                            BindingKind::Storage,
                            BindingKind::Storage,
                            BindingKind::Uniform,
                        ],
                    };
                    let p = self.compile(&kernel)?;
                    self.inner.lock().expect("锁被污染").quant_pipeline = Some(p);
                    p
                }
            }
        };

        let groups = [(qn as u32).div_ceil(256), 1, 1];
        let result = (|| -> Result<Vec<i8>> {
            self.dispatch(pipe, &[buffer, qbuf, pbuf], groups)?;
            self.sync()?;
            let raw = self.download(qbuf)?;
            let mut out = Vec::with_capacity(n);
            for word in raw.chunks_exact(4) {
                let packed = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                for j in 0..4usize {
                    if out.len() >= n {
                        break;
                    }
                    out.push(((packed >> (8 * j)) & 0xff) as u8 as i8);
                }
            }
            Ok(out)
        })();

        let _ = self.destroy_buffer(qbuf);
        let _ = self.destroy_buffer(pbuf);
        result
    }

    fn download_f16(&self, buffer: Buffer) -> Result<Vec<f32>> {
        let n = {
            let inner = self.inner.lock().expect("锁被污染");
            let gpu = inner
                .buffers
                .get(&buffer.id.0)
                .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
            gpu.len / 4
        };
        if n == 0 {
            return Ok(Vec::new());
        }
        let pn = n.div_ceil(2); // 打包后的 u32 个数（一个 word 装 2 个 f16）

        let pbuf = self.create_buffer(pn * 4)?;
        let param = {
            let b = self.create_buffer(16)?;
            let mut bytes = Vec::with_capacity(16);
            bytes.extend_from_slice(&(pn as u32).to_le_bytes());
            bytes.resize(16, 0);
            self.upload(b, &bytes)?;
            b
        };

        // 取或建 fp16 打包 pipeline（首次调用时编译，之后复用）
        let pipe = {
            let cached = {
                let inner = self.inner.lock().expect("锁被污染");
                inner.f16_pipeline
            };
            match cached {
                Some(p) => p,
                None => {
                    let spv: Vec<u32> = F16_SPV
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let kernel = Kernel {
                        source: KernelSource::SpirV(spv),
                        entry: "main".to_string(),
                        workgroup: [256, 1, 1],
                        bindings: vec![
                            BindingKind::Storage,
                            BindingKind::Storage,
                            BindingKind::Uniform,
                        ],
                    };
                    let p = self.compile(&kernel)?;
                    self.inner.lock().expect("锁被污染").f16_pipeline = Some(p);
                    p
                }
            }
        };

        let groups = [(pn as u32).div_ceil(256), 1, 1];
        let result = (|| -> Result<Vec<f32>> {
            self.dispatch(pipe, &[buffer, pbuf, param], groups)?;
            self.sync()?;
            let mut out = vec![0.0f32; n];
            // 直接从 staging 解包：省掉 download() 里那次中转 memcpy（32 MB 约 10 ms），
            // 并且按 word 区间切给多条线程（CPU 解包 16M 元素约 10 ms，单线程）。
            self.with_staging(pbuf, |src_addr, byte_len| {
                let words = byte_len / 4;
                let out_addr = out.as_mut_ptr() as usize;
                let src = src_addr as usize;
                let nthreads = (words / (1 << 20)).clamp(1, 4);
                let chunk = words.div_ceil(nthreads);
                // SAFETY: 各线程写 out 的不重叠区间；`f16_to_f32` 是纯函数；
                // staging 只读且 copy 已提交完成。
                unsafe {
                    std::thread::scope(|scope| {
                        for t in 0..nthreads {
                            let w0 = t * chunk;
                            if w0 >= words {
                                break;
                            }
                            let wn = (words - w0).min(chunk);
                            scope.spawn(move || {
                                let sp = src as *const u32;
                                let op = out_addr as *mut f32;
                                for i in 0..wn {
                                    let w = *sp.add(w0 + i);
                                    let idx = (w0 + i) * 2;
                                    *op.add(idx) = f16_to_f32((w & 0xffff) as u16);
                                    if idx + 1 < n {
                                        *op.add(idx + 1) = f16_to_f32((w >> 16) as u16);
                                    }
                                }
                            });
                        }
                    });
                }
            })?;
            Ok(out)
        })();

        let _ = self.destroy_buffer(pbuf);
        let _ = self.destroy_buffer(param);
        result
    }

    fn upload_q8(&self, buffer: Buffer, data: &[i8], scale: f32) -> Result<()> {
        let n = data.len();
        if n == 0 {
            return Ok(());
        }
        // 目标 buffer 必须能装下 n 个 f32
        let dst_len = {
            let inner = self.inner.lock().expect("锁被污染");
            let gpu = inner
                .buffers
                .get(&buffer.id.0)
                .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
            gpu.len
        };
        if dst_len < n * 4 {
            return Err(Error::Invalid(format!(
                "upload_q8：目标 buffer {dst_len} 字节 < 需要 {}",
                n * 4
            )));
        }

        // 1) 打包 int8 → u32（每 4 个一组）
        let qn = n.div_ceil(4);
        let mut packed = vec![0u32; qn];
        for (i, &v) in data.iter().enumerate() {
            packed[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
        }

        // 2) 上传打包数据 + 参数
        let raw: Vec<u8> = packed.iter().flat_map(|x| x.to_le_bytes()).collect();
        let qbuf = self.create_buffer(qn * 4)?;
        self.upload(qbuf, &raw)?;
        let pbuf = {
            let b = self.create_buffer(16)?;
            let mut bytes = Vec::with_capacity(16);
            bytes.extend_from_slice(&(qn as u32).to_le_bytes());
            bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
            bytes.resize(16, 0);
            self.upload(b, &bytes)?;
            b
        };

        // 3) 取或建反量化 pipeline
        let pipe = {
            let cached = {
                let inner = self.inner.lock().expect("锁被污染");
                inner.dequant_pipeline
            };
            match cached {
                Some(p) => p,
                None => {
                    let spv: Vec<u32> = DEQUANT_SPV
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let kernel = Kernel {
                        source: KernelSource::SpirV(spv),
                        entry: "main".to_string(),
                        workgroup: [256, 1, 1],
                        bindings: vec![
                            BindingKind::Storage,
                            BindingKind::Storage,
                            BindingKind::Uniform,
                        ],
                    };
                    let p = self.compile(&kernel)?;
                    self.inner.lock().expect("锁被污染").dequant_pipeline = Some(p);
                    p
                }
            }
        };

        // 4) 反量化进目标 buffer——只累积命令，**不 sync**：
        //    同 queue 顺序保证后续 dispatch / download 之前它已执行完。
        let groups = [(qn as u32).div_ceil(256), 1, 1];
        self.dispatch(pipe, &[qbuf, buffer, pbuf], groups)?;
        // 临时 buffer 延迟到 sync 之后释放，避免与未提交的命令冲突。
        {
            let mut inner = self.inner.lock().expect("锁被污染");
            inner.pending_free.push(qbuf);
            inner.pending_free.push(pbuf);
        }
        Ok(())
    }

    fn compile(&self, kernel: &Kernel) -> Result<PipelineId> {
        let words = match &kernel.source {
            KernelSource::SpirV(words) => words.clone(),
            _ => {
                return Err(Error::Unimplemented(
                    "P0 只支持预编译 SPIR-V（其他来源在各自后端实现）",
                ))
            }
        };
        let bindings = kernel.bindings.clone();
        let mut hasher = DefaultHasher::new();
        words.hash(&mut hasher);
        let spirv_hash = hasher.finish();
        let key = PipelineKey {
            spirv_hash,
            spirv_len: words.len(),
            entry: kernel.entry.clone(),
            workgroup: kernel.workgroup,
            bindings: bindings.clone(),
        };

        let mut inner = self.inner.lock().expect("锁被污染");
        if let Some(&id) = inner.pipeline_cache.get(&key) {
            return Ok(id);
        }
        let set_layout = match inner.layouts.get(&bindings) {
            Some(layout) => *layout,
            None => {
                let layout = self.descriptor_set_layout(&self.device, &bindings)?;
                inner.layouts.insert(bindings.clone(), layout);
                layout
            }
        };

        let entry = std::ffi::CString::new(kernel.entry.clone())
            .map_err(|e| Error::Invalid(format!("入口名含 NUL：{e}")))?;
        // SAFETY: SPIR-V 由 gen_spirv 生成并随仓库固化。
        unsafe {
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            let module = self
                .device
                .create_shader_module(&module_info, None)
                .map_err(|e| Error::Backend(format!("创建 shader module 失败：{e}")))?;

            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&entry);
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            let layout = self
                .device
                .create_pipeline_layout(&layout_info, None)
                .map_err(|e| Error::Backend(format!("创建 pipeline layout 失败：{e}")))?;

            let stages = [stage];
            let pipeline_info = vk::ComputePipelineCreateInfo::default()
                .stage(stages[0])
                .layout(layout);
            let pipelines = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                .map_err(|(_, e)| Error::Backend(format!("创建 compute pipeline 失败：{e}")))?;

            self.device.destroy_shader_module(module, None);

            let id = inner.next_id;
            inner.next_id += 1;
            inner.pipelines.insert(
                id,
                Pipeline {
                    pipeline: pipelines[0],
                    layout,
                    set_layout,
                    bindings,
                },
            );
            inner.pipeline_cache.insert(key, PipelineId(id));
            Ok(PipelineId(id))
        }
    }

    fn dispatch(&self, pipeline: PipelineId, buffers: &[Buffer], groups: [u32; 3]) -> Result<()> {
        let mut inner = self.inner.lock().expect("锁被污染");
        let cmd = inner.cmd_buf;
        // P1：命令批处理——第一次 dispatch 时 begin，之后持续累积。
        if !inner.cmd_open {
            // SAFETY: 命令缓冲复用前都已等待上一次提交完成。
            unsafe {
                self.device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| Error::Backend(format!("重置命令缓冲失败：{e}")))?;
                let begin = vk::CommandBufferBeginInfo::default();
                self.device
                    .begin_command_buffer(cmd, &begin)
                    .map_err(|e| Error::Backend(format!("begin_command_buffer 失败：{e}")))?;
            }
            inner.cmd_open = true;
        }
        self.record_dispatch(&mut inner, cmd, pipeline, buffers, groups)
    }

    fn sync(&self) -> Result<()> {
        self.flush()?;
        // stream 可能还在飞；必须等完全部事件，才能释放 pending buffer。
        self.wait_all_events()?;
        // 异步 dispatch 留下的临时 buffer 现在可以安全释放了。
        let pending = {
            let mut inner = self.inner.lock().expect("锁被污染");
            std::mem::take(&mut inner.pending_free)
        };
        for b in pending {
            let _ = self.destroy_buffer(b);
        }
        Ok(())
    }
}

/// 一条独立的 Vulkan 命令流：自己的 command pool / command buffer，共用设备的
/// buffer、pipeline 和 descriptor 缓存；提交到创建时轮询到的 compute queue。
///
/// 说明：`submit` 返回的 event 能保证“提交到完成”的显式等待。创建两条 stream 时
/// 会轮流绑定 queue 0/1；硬件是否真正重叠取决于驱动和 kernel 占用，当前没有
/// 做双 stream 重叠性能门。
struct StreamState {
    open: bool,
    pending: Vec<EventId>,
}

pub struct VulkanStream<'a> {
    dev: &'a VulkanDevice,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    state: Mutex<StreamState>,
}

impl<'a> VulkanStream<'a> {
    fn new(dev: &'a VulkanDevice, queue: vk::Queue) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(dev.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: pool 由本 stream 持有，Drop 时销毁。
        let cmd_pool = unsafe { dev.device.create_command_pool(&pool_info, None) }
            .map_err(|e| Error::Backend(format!("创建 stream command pool 失败：{e}")))?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmds = unsafe { dev.device.allocate_command_buffers(&alloc) }
            .map_err(|e| Error::Backend(format!("分配 stream command buffer 失败：{e}")))?;
        Ok(Self {
            dev,
            queue,
            cmd_pool,
            cmd_buf: cmds[0],
            state: Mutex::new(StreamState {
                open: false,
                pending: Vec::new(),
            }),
        })
    }

    fn begin(&self, state: &mut StreamState) -> Result<()> {
        if state.open {
            return Ok(());
        }
        // SAFETY: command buffer 上一次提交已经由 submit/sync 等待完成。
        unsafe {
            self.dev
                .device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Error::Backend(format!("重置 stream command buffer 失败：{e}")))?;
            let begin = vk::CommandBufferBeginInfo::default();
            self.dev
                .device
                .begin_command_buffer(self.cmd_buf, &begin)
                .map_err(|e| Error::Backend(format!("begin stream command buffer 失败：{e}")))?;
        }
        state.open = true;
        Ok(())
    }

    fn submit_locked(&self, state: &mut StreamState) -> Result<EventId> {
        // 没有 dispatch 时也提交一个空 command buffer：调用方拿到 event 后可以
        // 用统一的 wait/sync 语义，不必区分“有没有工作”。
        self.begin(state)?;
        // SAFETY: command buffer 处于 recording 状态。
        unsafe {
            self.dev
                .device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| Error::Backend(format!("end stream command buffer 失败：{e}")))?;
        }
        state.open = false;

        let fence_info = vk::FenceCreateInfo::default();
        let fence = unsafe { self.dev.device.create_fence(&fence_info, None) }
            .map_err(|e| Error::Backend(format!("创建 stream fence 失败：{e}")))?;
        let cmds = [self.cmd_buf];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        // 持 inner 锁完成“提交 + 登记事件”，避免 Device::sync 的 wait_all 在
        // queue_submit 与 events.insert 之间看到空表而提前返回。
        let id = {
            let mut inner = self.dev.inner.lock().expect("锁被污染");
            // SAFETY: fence 在提交成功后登记到 inner.events，wait 时销毁。
            unsafe {
                if let Err(e) = self
                    .dev
                    .device
                    .queue_submit(self.queue, &[submit], fence)
                {
                    self.dev.device.destroy_fence(fence, None);
                    return Err(Error::Backend(format!("stream queue_submit 失败：{e}")));
                }
            }
            let id = inner.next_id;
            inner.next_id += 1;
            inner.events.insert(id, fence);
            id
        };
        let event = EventId(id);
        state.pending.push(event);
        Ok(event)
    }
}

impl<'a> Stream for VulkanStream<'a> {
    fn dispatch(&self, pipeline: PipelineId, buffers: &[Buffer], groups: [u32; 3]) -> Result<()> {
        let mut state = self.state.lock().expect("stream 锁被污染");
        self.begin(&mut state)?;
        let mut inner = self.dev.inner.lock().expect("锁被污染");
        self.dev
            .record_dispatch(&mut inner, self.cmd_buf, pipeline, buffers, groups)
    }

    fn submit(&self) -> Result<EventId> {
        let mut state = self.state.lock().expect("stream 锁被污染");
        self.submit_locked(&mut state)
    }

    fn wait(&self, event: EventId) -> Result<()> {
        {
            let mut state = self.state.lock().expect("stream 锁被污染");
            if let Some(pos) = state.pending.iter().position(|&e| e == event) {
                state.pending.remove(pos);
            }
        }
        self.dev.wait_event(event)
    }

    fn sync(&self) -> Result<()> {
        let pending = {
            let mut state = self.state.lock().expect("stream 锁被污染");
            if state.open {
                self.submit_locked(&mut state)?;
            }
            std::mem::take(&mut state.pending)
        };
        for event in pending {
            self.dev.wait_event(event)?;
        }
        Ok(())
    }
}

impl Drop for VulkanStream<'_> {
    fn drop(&mut self) {
        let _ = self.sync();
        // SAFETY: sync 已等待本 stream 的全部提交。
        unsafe {
            self.dev.device.destroy_command_pool(self.cmd_pool, None);
        }
    }
}

impl VulkanDevice {
    /// 显式销毁一个 pipeline，释放 pipeline / layout。调用前会先把已累积的命令
    /// 提交并等待，避免销毁仍在 command buffer 里引用的对象。
    pub fn destroy_pipeline(&self, id: PipelineId) -> Result<()> {
        self.flush()?;
        self.wait_all_events()?;
        let mut inner = self.inner.lock().expect("锁被污染");
        let Some(pipe) = inner.pipelines.remove(&id.0) else {
            return Err(Error::Invalid(format!("未知 pipeline id {}", id.0)));
        };
        inner.pipeline_cache.retain(|_, cached| cached.0 != id.0);
        // SAFETY: pipeline / layout 由本 device 创建，且命令已等待完成。
        unsafe {
            self.device.destroy_pipeline(pipe.pipeline, None);
            self.device.destroy_pipeline_layout(pipe.layout, None);
        }
        Ok(())
    }

    /// 当前存活的 pipeline 数（调试/压力测试用）。
    pub fn pipeline_count(&self) -> usize {
        self.inner.lock().expect("锁被污染").pipelines.len()
    }

    /// 当前 descriptor set 缓存条目数（调试/压力测试用）。
    pub fn descriptor_cache_len(&self) -> usize {
        self.inner.lock().expect("锁被污染").set_cache.len()
    }

    /// 提交并等待累积的命令（P1：多次 dispatch 一次 submit）。
    fn flush(&self) -> Result<()> {
        let mut inner = self.inner.lock().expect("锁被污染");
        if !inner.cmd_open {
            return Ok(());
        }
        let cmd = inner.cmd_buf;
        // SAFETY: 命令缓冲处于 recording 状态，end 后提交并等待。
        unsafe {
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| Error::Backend(format!("end_command_buffer 失败：{e}")))?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let fence_info = vk::FenceCreateInfo::default();
            let fence = self
                .device
                .create_fence(&fence_info, None)
                .map_err(|e| Error::Backend(format!("创建 fence 失败：{e}")))?;
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|e| Error::Backend(format!("queue_submit 失败：{e}")))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| Error::Backend(format!("等待 fence 失败：{e}")))?;
            self.device.destroy_fence(fence, None);
        }
        inner.cmd_open = false;
        // 命令已执行完；但如果有 stream event 在飞，descriptor set 可能仍被
        // 那些 command buffer 引用，不能淘汰。
        if inner.events.is_empty() {
            self.trim_set_cache(&mut inner);
        }
        Ok(())
    }

    /// 把 descriptor set 缓存压回上限；只在命令提交并等待完成后调用。
    fn trim_set_cache(&self, inner: &mut Inner) {
        while inner.set_cache.len() > SET_CACHE_CAP {
            let oldest = inner
                .set_cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone());
            let Some(key) = oldest else { break };
            let Some(entry) = inner.set_cache.remove(&key) else {
                break;
            };
            // SAFETY: pool 由本 device 创建，set 来自该 pool；命令已等待完成。
            unsafe {
                let _ = self.device.free_descriptor_sets(entry.pool, &[entry.set]);
            }
        }
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        let _ = self.flush();
        let _ = self.wait_all_events();
        // SAFETY: 先等设备空闲，再按创建的反序销毁全部对象。
        unsafe {
            let _ = self.device.device_wait_idle();
            let inner = self.inner.get_mut().expect("锁被污染");
            for (_, pipe) in inner.pipelines.drain() {
                self.device.destroy_pipeline(pipe.pipeline, None);
                self.device.destroy_pipeline_layout(pipe.layout, None);
            }
            for (_, layout) in inner.layouts.drain() {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
            for (_, gpu) in inner.buffers.drain() {
                // 只销毁 VkBuffer；显存由 chunk 持有（多个 buffer 可能共享同一块）。
                self.device.destroy_buffer(gpu.buffer, None);
            }
            for chunk in inner.chunks.drain(..) {
                self.device.free_memory(chunk.memory, None);
            }
            if let Some(staging) = inner.staging.take() {
                self.device.unmap_memory(staging.memory);
                self.device.destroy_buffer(staging.buffer, None);
                self.device.free_memory(staging.memory, None);
            }
            for pool in inner.desc_pools.drain(..) {
                self.device.destroy_descriptor_pool(pool, None);
            }
            self.device.destroy_command_pool(inner.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
