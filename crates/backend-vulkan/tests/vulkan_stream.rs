//! Stream / Event 最小闭环：独立 command buffer → submit → event → wait → 回读。

use std::sync::Mutex;

use gpulib_core::{download_f32, upload_f32, BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const VECTOR_ADD_SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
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

fn upload(dev: &VulkanDevice, data: &[f32]) -> Buffer {
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    upload_f32(dev, b, data).expect("上传");
    b
}

#[test]
fn stream_submit_event_wait() {
    let _g = gpu();
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    let n = 4096usize;
    let a = upload(&dev, &vec![1.0f32; n]);
    let b = upload(&dev, &vec![2.0f32; n]);
    let out = dev.create_buffer(n * 4).expect("分配输出");
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");

    let stream = dev.create_stream().expect("创建 stream");
    stream
        .dispatch(pipe, &[a, b, out], [(n as u32).div_ceil(256), 1, 1])
        .expect("记录 dispatch");
    let event = stream.submit().expect("提交");
    stream.wait(event).expect("等待事件");

    let got = download_f32(&dev, out).expect("回读");
    assert!(
        got.iter().all(|&v| (v - 3.0).abs() < 1e-6),
        "stream 计算结果不是 3.0"
    );
    drop(stream);
    dev.sync().expect("设备同步");
}

#[test]
fn two_streams_submit_independently() {
    let _g = gpu();
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    let n = 4096usize;
    let a = upload(&dev, &vec![1.0f32; n]);
    let b = upload(&dev, &vec![2.0f32; n]);
    let out1 = dev.create_buffer(n * 4).expect("分配输出 1");
    let out2 = dev.create_buffer(n * 4).expect("分配输出 2");
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    let s1 = dev.create_stream().expect("创建 stream 1");
    let s2 = dev.create_stream().expect("创建 stream 2");
    s1.dispatch(pipe, &[a, b, out1], groups)
        .expect("s1 dispatch");
    s2.dispatch(pipe, &[a, b, out2], groups)
        .expect("s2 dispatch");
    let e1 = s1.submit().expect("s1 submit");
    let e2 = s2.submit().expect("s2 submit");
    // Device::sync 也应等待 stream 事件；事件表不能在这里被清空，
    // 否则随后 Stream::wait 会报 unknown event。
    dev.sync().expect("设备同步");
    s1.wait(e1).expect("s1 wait");
    s2.wait(e2).expect("s2 wait");

    for (i, out) in [out1, out2].into_iter().enumerate() {
        let got = download_f32(&dev, out).expect("回读");
        assert!(
            got.iter().all(|&v| (v - 3.0).abs() < 1e-6),
            "stream {i} 的结果不是 3.0"
        );
    }
}

#[test]
fn stream_sync_submits_open_recording() {
    let _g = gpu();
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    let n = 1024usize;
    let a = upload(&dev, &vec![4.0f32; n]);
    let b = upload(&dev, &vec![5.0f32; n]);
    let out = dev.create_buffer(n * 4).expect("分配输出");
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");

    let stream = dev.create_stream().expect("创建 stream");
    stream
        .dispatch(pipe, &[a, b, out], [(n as u32).div_ceil(256), 1, 1])
        .expect("记录 dispatch");
    // 不显式 submit，直接 sync：应自动提交并等待。
    stream.sync().expect("stream sync");

    let got = download_f32(&dev, out).expect("回读");
    assert!(
        got.iter().all(|&v| (v - 9.0).abs() < 1e-6),
        "stream sync 计算结果不是 9.0"
    );
}
