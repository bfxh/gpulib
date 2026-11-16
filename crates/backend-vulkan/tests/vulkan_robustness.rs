//! Vulkan 后端的鲁棒性测试：错误路径、非法输入、生命周期边界。
//!
//! 与 `acceptance.rs` 互补——那个文件验证"算得对"，这个文件验证"用错时报得清楚、
//! 不 panic、不静默失败"。
//!
//! 已确认的实现行为（断言据此写）：
//!   - `download`/`upload`/`dispatch` 遇到未知 id → `Error::Invalid`
//!   - `destroy_buffer` 对未知 id **幂等**（返回 `Ok`，不报错）
//!   - `upload` 空数据早退 `Ok`；超过 buffer 容量 → `Invalid`
//!   - `compile` 只接受 `KernelSource::SpirV`，其余变体 → `Unimplemented`
//!   - `dispatch` 的 `buffers.len()` 必须等于 kernel 的 `bindings.len()`

use std::sync::Mutex;

use gpulib_core::{
    BindingKind, Buffer, BufferId, Device, Error, Kernel, KernelSource, PipelineId, download_f32,
    upload_f32,
};
use gpulib_vulkan::VulkanDevice;

const VECTOR_ADD_SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn dev() -> VulkanDevice {
    VulkanDevice::new().expect("创建 Vulkan 设备")
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn vector_add_kernel() -> Kernel {
    Kernel {
        source: KernelSource::SpirV(spv_words(VECTOR_ADD_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    }
}

/// 构造一个不存在的 buffer 句柄。
fn bogus_buffer() -> Buffer {
    Buffer {
        id: BufferId(u64::MAX),
        len: 16,
    }
}

// ---------------------------------------------------------------- 未知 id

#[test]
fn download_unknown_buffer_id_errors() {
    let _g = gpu();
    let dev = dev();
    match dev.download(bogus_buffer()) {
        Err(Error::Invalid(msg)) => assert!(msg.contains("buffer"), "信息：{msg}"),
        other => panic!("应返回 Invalid，实际：{other:?}"),
    }
}

#[test]
fn upload_unknown_buffer_id_errors() {
    let _g = gpu();
    let dev = dev();
    match dev.upload(bogus_buffer(), &[0u8; 16]) {
        Err(Error::Invalid(msg)) => assert!(msg.contains("buffer"), "信息：{msg}"),
        other => panic!("应返回 Invalid，实际：{other:?}"),
    }
}

#[test]
fn destroy_unknown_buffer_is_idempotent() {
    let _g = gpu();
    let dev = dev();
    // 实现刻意对未知 id 静默返回 Ok（`if let Some(...)` 无 else 分支）。
    dev.destroy_buffer(bogus_buffer())
        .expect("释放未知 buffer 应幂等成功");
}

#[test]
fn dispatch_unknown_pipeline_errors() {
    let _g = gpu();
    let dev = dev();
    let b = dev.create_buffer(16).expect("分配");
    match dev.dispatch(PipelineId(u64::MAX), &[b], [1, 1, 1]) {
        Err(Error::Invalid(msg)) => assert!(msg.contains("pipeline"), "信息：{msg}"),
        other => panic!("应返回 Invalid，实际：{other:?}"),
    }
}

// ---------------------------------------------------------------- 上传参数

#[test]
fn upload_oversize_errors() {
    let _g = gpu();
    let dev = dev();
    let b = dev.create_buffer(16).expect("分配 16 字节");
    // 比容量多 1 字节。
    match dev.upload(b, &[0u8; 17]) {
        Err(Error::Invalid(msg)) => assert!(msg.contains("超过"), "信息：{msg}"),
        other => panic!("应返回 Invalid，实际：{other:?}"),
    }
}

#[test]
fn upload_empty_data_is_noop() {
    let _g = gpu();
    let dev = dev();
    let b = dev.create_buffer(16).expect("分配");
    // 显存新建后内容未定义，先写 0 初始化，才能断言「空上传不改内容」。
    dev.upload(b, &[0u8; 16]).expect("初始化");
    dev.upload(b, &[]).expect("空数据上传应为 no-op");
    let got = dev.download(b).expect("回读");
    assert_eq!(got, vec![0u8; 16]);
}

#[test]
fn upload_smaller_than_capacity_is_allowed() {
    let _g = gpu();
    let dev = dev();
    let b = dev.create_buffer(32).expect("分配 32 字节");
    // 只写前 8 字节：实现允许 data.len() <= gpu.len。
    dev.upload(b, &[7u8; 8]).expect("部分上传应允许");
    let got = dev.download(b).expect("回读");
    assert_eq!(&got[..8], &[7u8; 8], "前 8 字节应被写入");
}

// ---------------------------------------------------------------- 生命周期

#[test]
fn download_after_destroy_errors() {
    let _g = gpu();
    let dev = dev();
    let b = dev.create_buffer(16).expect("分配");
    dev.destroy_buffer(b).expect("释放");
    match dev.download(b) {
        Err(Error::Invalid(msg)) => assert!(msg.contains("buffer"), "信息：{msg}"),
        other => panic!("释放后回读应返回 Invalid，实际：{other:?}"),
    }
}

#[test]
fn destroy_twice_is_idempotent() {
    let _g = gpu();
    let dev = dev();
    let b = dev.create_buffer(16).expect("分配");
    dev.destroy_buffer(b).expect("第一次释放");
    dev.destroy_buffer(b).expect("重复释放应幂等");
}

#[test]
fn dispatch_binding_count_mismatch_errors() {
    let _g = gpu();
    let dev = dev();
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let a = dev.create_buffer(16).expect("分配");
    // kernel 需要 3 个 binding，只传 2 个。
    match dev.dispatch(pipe, &[a, a], [1, 1, 1]) {
        Err(Error::Invalid(msg)) => assert!(msg.contains("binding"), "信息：{msg}"),
        other => panic!("应返回 Invalid，实际：{other:?}"),
    }
}

// ---------------------------------------------------------------- compile 拒绝

#[test]
fn compile_rejects_glsl_source() {
    let _g = gpu();
    let dev = dev();
    let k = Kernel {
        source: KernelSource::Glsl("void main() {}".to_string()),
        entry: "main".to_string(),
        workgroup: [1, 1, 1],
        bindings: vec![],
    };
    match dev.compile(&k) {
        Err(Error::Unimplemented(_)) => {}
        other => panic!("Glsl 源应返回 Unimplemented，实际：{other:?}"),
    }
}

#[test]
fn compile_rejects_msl_source() {
    let _g = gpu();
    let dev = dev();
    let k = Kernel {
        source: KernelSource::Msl("kernel void main() {}".to_string()),
        entry: "main".to_string(),
        workgroup: [1, 1, 1],
        bindings: vec![],
    };
    match dev.compile(&k) {
        Err(Error::Unimplemented(_)) => {}
        other => panic!("Msl 源应返回 Unimplemented，实际：{other:?}"),
    }
}

#[test]
fn compile_rejects_ascendc_source() {
    let _g = gpu();
    let dev = dev();
    let k = Kernel {
        source: KernelSource::AscendC("__global__ void main() {}".to_string()),
        entry: "main".to_string(),
        workgroup: [1, 1, 1],
        bindings: vec![],
    };
    match dev.compile(&k) {
        Err(Error::Unimplemented(_)) => {}
        other => panic!("AscendC 源应返回 Unimplemented，实际：{other:?}"),
    }
}

// ---------------------------------------------------------------- 重复编译 / 缓存

#[test]
fn compile_same_bindings_twice_succeeds() {
    let _g = gpu();
    let dev = dev();
    let k = vector_add_kernel();
    let p1 = dev.compile(&k).expect("第一次编译");
    let p2 = dev.compile(&k).expect("第二次编译应复用 layout 并成功");
    // 两个 pipeline id 应当不同（每次 compile 新建 pipeline 对象）。
    assert_ne!(p1.0, p2.0, "两次 compile 应产生不同的 pipeline id");
}

#[test]
fn compile_many_pipelines_ok() {
    let _g = gpu();
    let dev = dev();
    // 连续编译同一 kernel 10 次：验证 pipeline/layout 缓存不会因重复创建而崩溃。
    //
    // 注意：**不要**在这里尝试「binding 数与 SPIR-V 不匹配」的编译。
    // 实测（2026-11-17）把只有 3 个 storage binding 的 SPIR-V 配上 1/2 个 binding 的
    // descriptor layout，NVIDIA 驱动在 `vkCreateComputePipelines` 里直接
    // STATUS_ACCESS_VIOLATION（段错误），而不是返回 VK_ERROR_*。
    // gpulib 目前不解析 SPIR-V 做 binding 一致性校验，所以这是调用方的责任。
    for _ in 0..10 {
        dev.compile(&vector_add_kernel()).expect("重复编译应成功");
    }
}

// ---------------------------------------------------------------- 数据完整性

#[test]
fn upload_then_download_preserves_bytes() {
    let _g = gpu();
    let dev = dev();
    let data: Vec<u8> = (0..64u8).collect();
    let b = dev.create_buffer(data.len()).expect("分配");
    dev.upload(b, &data).expect("上传");
    let got = dev.download(b).expect("回读");
    assert_eq!(got, data, "字节应原样往返");
}

#[test]
fn multiple_buffers_are_independent() {
    let _g = gpu();
    let dev = dev();
    let a = dev.create_buffer(16).expect("分配 a");
    let b = dev.create_buffer(16).expect("分配 b");
    dev.upload(a, &[1u8; 16]).expect("上传 a");
    dev.upload(b, &[2u8; 16]).expect("上传 b");
    assert_eq!(dev.download(a).expect("回读 a"), vec![1u8; 16]);
    assert_eq!(dev.download(b).expect("回读 b"), vec![2u8; 16]);
}

#[test]
fn f32_roundtrip_through_device() {
    let _g = gpu();
    let dev = dev();
    let data = vec![1.5f32, -2.25, 0.0, f32::MAX, f32::MIN];
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    upload_f32(&dev, b, &data).expect("上传");
    let back = download_f32(&dev, b).expect("回读");
    for (a, b) in data.iter().zip(&back) {
        assert_eq!(a.to_bits(), b.to_bits(), "f32 位级往返");
    }
}

// ---------------------------------------------------------------- 池统计一致性

#[test]
fn pool_stats_are_internally_consistent() {
    let _g = gpu();
    let dev = dev();
    let a = dev.create_buffer(1_000_000).expect("分配");
    let b = dev.create_buffer(2_000_000).expect("分配");
    dev.sync().expect("同步");

    let s = dev.pool_stats();
    assert!(s.chunks >= 1, "至少一块");
    assert!(s.total_bytes >= 3_000_000, "总容量应覆盖两个 buffer");
    assert_eq!(s.live_buffers, 2, "存活 buffer 数");
    assert!(s.live_bytes >= 3_000_000, "在用字节应覆盖两个 buffer");
    assert!(
        s.free_bytes + s.live_bytes <= s.total_bytes,
        "空闲 + 在用不应超过总容量：free={} live={} total={}",
        s.free_bytes,
        s.live_bytes,
        s.total_bytes
    );

    dev.destroy_buffer(a).expect("释放 a");
    dev.destroy_buffer(b).expect("释放 b");
    let after = dev.pool_stats();
    assert_eq!(after.live_buffers, 0, "全部释放后不应有存活 buffer");
    assert!(after.free_bytes > 0, "释放后应有可复用空闲空间");
}
