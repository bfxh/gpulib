//! 数据流测试：int8 量化往返、fp16 往返、异步 dispatch 的同步与**顺序语义**。
//!
//! 异步那组最关键：`dispatch` 只累积命令，靠「同一 queue 的提交顺序」保证依赖。
//! 如果顺序语义错了，链式 kernel（`mid = a+b` 再 `out = mid+b`）会读到旧值。

use std::sync::Mutex;

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource, download_f32, upload_f32};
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

fn buf_f32(dev: &VulkanDevice, data: &[f32]) -> Buffer {
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    upload_f32(dev, b, data).expect("上传");
    b
}

fn vector_add_kernel() -> Kernel {
    Kernel {
        source: KernelSource::SpirV(spv_words(VECTOR_ADD_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    }
}

// ---------------------------------------------------------------- int8 量化往返

#[test]
fn q8_download_quantizes_within_half_scale() {
    let _g = gpu();
    let dev = dev();
    let scale = 0.01f32;
    // 数据取 x = (i-127)*scale，使 x/scale 落在 [-127,127] 的整数点上：
    // 既在 int8 量程内，又避开 round 的 .5 边界。
    let data: Vec<f32> = (0..255).map(|i| (i as f32 - 127.0) * scale).collect();
    let b = buf_f32(&dev, &data);

    let q = dev.download_q8(b, scale).expect("量化回读");
    assert_eq!(q.len(), data.len(), "量化元素数");

    for (i, (&x, &qi)) in data.iter().zip(q.iter()).enumerate() {
        let expect = (x / scale).round().clamp(-127.0, 127.0) as i8;
        assert_eq!(qi, expect, "第 {i} 个量化值：x={x} scale={scale}");
        let back = qi as f32 * scale;
        assert!(
            (back - x).abs() <= scale / 2.0 + 1e-6,
            "第 {i} 个反量化误差过大：x={x} back={back}"
        );
    }
}

#[test]
fn q8_download_clamps_out_of_range() {
    let _g = gpu();
    let dev = dev();
    let scale = 0.01f32;
    // ±1.27 是 int8 的满量程边界；±100 应被夹到 ±127。
    let data = vec![-100.0f32, -1.27, 0.0, 1.27, 100.0];
    let b = buf_f32(&dev, &data);
    let q = dev.download_q8(b, scale).expect("量化");
    assert_eq!(q, vec![-127i8, -127, 0, 127, 127]);
}

#[test]
fn q8_upload_dequantizes_exactly() {
    let _g = gpu();
    let dev = dev();
    let scale = 0.02f32;
    let q: Vec<i8> = (0..256).map(|i| (i as i32 - 128) as i8).collect();
    let b = dev.create_buffer(q.len() * 4).expect("分配");

    dev.upload_q8(b, &q, scale).expect("反量化上传");
    let got = download_f32(&dev, b).expect("回读");
    assert_eq!(got.len(), q.len(), "反量化元素数");
    for (i, (&qi, &x)) in q.iter().zip(got.iter()).enumerate() {
        let expect = qi as f32 * scale;
        assert!(
            (x - expect).abs() < 1e-6,
            "第 {i} 个：期望 {expect}，实际 {x}"
        );
    }
}

#[test]
fn q8_roundtrip_error_bounded_by_scale() {
    let _g = gpu();
    let dev = dev();
    let scale = 0.005f32;
    // 范围必须落在 int8 量程内：|x| ≤ 127*scale ≈ 0.635，否则 clamp 会破坏往返。
    // 用 scale*0.25 的步长，使 x/scale 落在 .25 的整数倍上，避开 round 的 .5 边界。
    let original: Vec<f32> = (0..255)
        .map(|i| (i as f32 - 127.0) * scale * 0.25)
        .collect();

    // f32 → q8
    let b = buf_f32(&dev, &original);
    let q = dev.download_q8(b, scale).expect("量化");

    // q8 → f32（写回同一个 buffer）
    dev.upload_q8(b, &q, scale).expect("反量化");
    let back = download_f32(&dev, b).expect("回读");

    let mut max_err = 0.0f32;
    for (a, b) in original.iter().zip(&back) {
        max_err = max_err.max((a - b).abs());
    }
    assert!(
        max_err <= scale / 2.0 + 1e-6,
        "往返最大误差 {max_err} 应 ≤ scale/2 = {}",
        scale / 2.0
    );
}

// ---------------------------------------------------------------- fp16 往返

#[test]
fn f16_roundtrip_typical_values() {
    let _g = gpu();
    let dev = dev();
    let data: Vec<f32> = vec![0.0, 1.0, -1.0, 0.5, 100.0, -0.001, 1234.5, -65_504.0];
    let b = buf_f32(&dev, &data);
    let got = dev.download_f16(b).expect("fp16 回读");
    assert_eq!(got.len(), data.len());
    for (i, (&x, &y)) in data.iter().zip(got.iter()).enumerate() {
        let tol = x.abs() * 5.0e-4 + 6e-8;
        assert!((x - y).abs() <= tol, "第 {i} 个：x={x} y={y} tol={tol}");
    }
}

#[test]
fn f16_keeps_sign_of_negative_zero() {
    let _g = gpu();
    let dev = dev();
    let b = buf_f32(&dev, &[-0.0f32]);
    let got = dev.download_f16(b).expect("fp16 回读");
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].to_bits(), (-0.0f32).to_bits(), "负零应保持符号位");
}

// ---------------------------------------------------------------- 异步语义

#[test]
fn async_multiple_dispatches_single_sync() {
    let _g = gpu();
    let dev = dev();
    let n = 4096usize;
    let a = vec![1.0f32; n];
    let b = vec![2.0f32; n];
    let ba = buf_f32(&dev, &a);
    let bb = buf_f32(&dev, &b);
    let o1 = dev.create_buffer(n * 4).expect("分配");
    let o2 = dev.create_buffer(n * 4).expect("分配");
    let o3 = dev.create_buffer(n * 4).expect("分配");

    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    // 三次 dispatch 都不 sync，最后一次统一提交。
    dev.dispatch(pipe, &[ba, bb, o1], groups).expect("派发 1");
    dev.dispatch(pipe, &[bb, ba, o2], groups).expect("派发 2");
    dev.dispatch(pipe, &[ba, bb, o3], groups).expect("派发 3");
    dev.sync().expect("统一同步");

    for (i, buf) in [o1, o2, o3].into_iter().enumerate() {
        let got = download_f32(&dev, buf).expect("回读");
        assert!(
            got.iter().all(|&v| (v - 3.0).abs() < 1e-6),
            "第 {i} 个输出应全为 3.0"
        );
    }
}

#[test]
fn async_sequential_dependency_without_intermediate_sync() {
    let _g = gpu();
    let dev = dev();
    let n = 1024usize;
    let a = vec![1.0f32; n];
    let b = vec![2.0f32; n];
    let ba = buf_f32(&dev, &a);
    let bb = buf_f32(&dev, &b);
    let mid = dev.create_buffer(n * 4).expect("分配 mid");
    let out = dev.create_buffer(n * 4).expect("分配 out");

    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    // 链式：mid = a+b；out = mid+b。中间**不** sync，靠同 queue 顺序保证依赖。
    dev.dispatch(pipe, &[ba, bb, mid], groups).expect("派发 1");
    dev.dispatch(pipe, &[mid, bb, out], groups).expect("派发 2");
    dev.sync().expect("同步");

    let got = download_f32(&dev, out).expect("回读");
    assert!(
        got.iter().all(|&v| (v - 5.0).abs() < 1e-6),
        "应为 (1+2)+2 = 5；顺序语义错了会读到旧值"
    );
}

#[test]
fn async_many_dispatches_to_same_target() {
    let _g = gpu();
    let dev = dev();
    let n = 256usize;
    let a = vec![1.0f32; n];
    let ba = buf_f32(&dev, &a);
    let out = dev.create_buffer(n * 4).expect("分配");
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    // 10 次派发到同一输出，最后一次写入生效（每个都算 a+a）。
    for _ in 0..10 {
        dev.dispatch(pipe, &[ba, ba, out], groups).expect("派发");
    }
    dev.sync().expect("同步");

    let got = download_f32(&dev, out).expect("回读");
    assert!(got.iter().all(|&v| (v - 2.0).abs() < 1e-6), "应为 2.0");
}

#[test]
fn sync_twice_is_idempotent() {
    let _g = gpu();
    let dev = dev();
    dev.sync().expect("第一次 sync");
    dev.sync().expect("第二次 sync 应幂等");
}

#[test]
fn dispatch_then_upload_then_dispatch_keeps_order() {
    let _g = gpu();
    let dev = dev();
    let n = 256usize;
    let a = vec![1.0f32; n];
    let b = vec![2.0f32; n];
    let ba = buf_f32(&dev, &a);
    let bb = buf_f32(&dev, &b);
    let out = dev.create_buffer(n * 4).expect("分配");
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    dev.dispatch(pipe, &[ba, bb, out], groups).expect("派发");
    // dispatch 之后再上传新内容：应当排在 dispatch 之后执行（不破坏已累积的命令）。
    upload_f32(&dev, bb, &vec![10.0f32; n]).expect("重新上传 b");
    dev.sync().expect("同步");

    // 由于 upload 在 dispatch 之后提交，out 里应是**旧**的 b（2.0），
    // 这验证了「命令与传输共享同一提交顺序」的语义。
    let got = download_f32(&dev, out).expect("回读");
    assert!(
        got.iter().all(|&v| (v - 3.0).abs() < 1e-6),
        "应基于旧的 b=2.0 算出 3.0"
    );
    // 而 bb 现在应是 10.0。
    let bb_now = download_f32(&dev, bb).expect("回读 b");
    assert!(bb_now.iter().all(|&v| (v - 10.0).abs() < 1e-6));
}
