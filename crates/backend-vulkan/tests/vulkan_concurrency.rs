//! 并发测试：多线程共享同一个 `VulkanDevice`（trait 要求 `Send + Sync`）。
//!
//! 重点验证 **staging 中转缓冲的隔离**：`upload`/`download` 复用同一块 staging，
//! 如果「写 staging」与「提交拷贝」之间没有串行化，两个线程会互相覆盖数据。
//! 这类竞态是概率性的，所以用较多线程 + 较大块提高触发概率。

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

// ---------------------------------------------------------------- 并发上传

#[test]
fn concurrent_uploads_are_isolated() {
    let _g = gpu();
    let dev = dev();
    // 256 KB × 8 个 buffer：块够大，让「写 staging → 提交」窗口更容易撞上。
    let n = 256 * 1024;
    let bufs: Vec<Buffer> = (0..8)
        .map(|_| dev.create_buffer(n).expect("分配"))
        .collect();

    let dev_ref = &dev;
    std::thread::scope(|s| {
        for (i, &b) in bufs.iter().enumerate() {
            s.spawn(move || {
                let data = vec![i as u8 + 1; n];
                dev_ref.upload(b, &data).expect("并发上传");
            });
        }
    });
    dev.sync().expect("同步");

    for (i, &b) in bufs.iter().enumerate() {
        let got = dev.download(b).expect("回读");
        let want = vec![i as u8 + 1; n];
        assert_eq!(got, want, "第 {i} 个 buffer 的数据被其他线程串写");
    }
}

// ---------------------------------------------------------------- 并发回读

#[test]
fn concurrent_downloads_are_isolated() {
    let _g = gpu();
    let dev = dev();
    let n = 256 * 1024;
    // 每个 buffer 写入不同内容，并发回读时不应互相串。
    let bufs: Vec<(Buffer, u8)> = (0..8)
        .map(|i| {
            let b = dev.create_buffer(n).expect("分配");
            let v = i as u8 + 1;
            dev.upload(b, &vec![v; n]).expect("上传");
            (b, v)
        })
        .collect();
    dev.sync().expect("同步");

    let dev_ref = &dev;
    std::thread::scope(|s| {
        for &(b, v) in &bufs {
            s.spawn(move || {
                let got = dev_ref.download(b).expect("并发回读");
                assert_eq!(got, vec![v; n], "并发回读读到了别的 buffer 的数据");
            });
        }
    });
}

// ---------------------------------------------------------------- 并发分配/释放

#[test]
fn concurrent_create_and_destroy() {
    let _g = gpu();
    let dev = dev();
    let dev_ref = &dev;
    std::thread::scope(|s| {
        for t in 0..8usize {
            s.spawn(move || {
                let mut mine = Vec::new();
                for k in 0..32usize {
                    let b = dev_ref
                        .create_buffer((t + 1) * 1024 * (k + 1))
                        .expect("并发分配");
                    mine.push(b);
                }
                for b in mine {
                    dev_ref.destroy_buffer(b).expect("并发释放");
                }
            });
        }
    });
    let s = dev.pool_stats();
    assert_eq!(s.live_buffers, 0, "并发分配/释放后不应有存活 buffer");
}

// ---------------------------------------------------------------- 并发 dispatch

#[test]
fn concurrent_dispatches_on_separate_buffers() {
    let _g = gpu();
    let dev = dev();
    let n = 4096usize;
    let a = vec![1.0f32; n];
    let b = vec![2.0f32; n];
    let ba = buf_f32(&dev, &a);
    let bb = buf_f32(&dev, &b);
    let outs: Vec<Buffer> = (0..4)
        .map(|_| dev.create_buffer(n * 4).expect("分配"))
        .collect();
    let pipe = dev.compile(&vector_add_kernel()).expect("编译");
    let groups = [(n as u32).div_ceil(256), 1, 1];

    let dev_ref = &dev;
    std::thread::scope(|s| {
        for &o in &outs {
            s.spawn(move || {
                dev_ref
                    .dispatch(pipe, &[ba, bb, o], groups)
                    .expect("并发派发");
            });
        }
    });
    dev.sync().expect("同步");

    for (i, &o) in outs.iter().enumerate() {
        let got = download_f32(&dev, o).expect("回读");
        assert!(
            got.iter().all(|&v| (v - 3.0).abs() < 1e-6),
            "第 {i} 个并发 dispatch 的结果不是 3.0"
        );
    }
}

// ---------------------------------------------------------------- 混合读写

#[test]
fn concurrent_mixed_upload_download() {
    let _g = gpu();
    let dev = dev();
    let n = 64 * 1024;
    // 一半线程上传、一半线程回读，作用在不同 buffer 上。
    let bufs: Vec<Buffer> = (0..8)
        .map(|_| dev.create_buffer(n).expect("分配"))
        .collect();
    let dev_ref = &dev;
    std::thread::scope(|s| {
        for (i, &b) in bufs.iter().enumerate() {
            if i % 2 == 0 {
                s.spawn(move || {
                    dev_ref.upload(b, &vec![i as u8 + 1; n]).expect("上传");
                });
            } else {
                s.spawn(move || {
                    // 读的是尚未写入的 buffer：只验证不 panic、不串数据。
                    let got = dev_ref.download(b).expect("回读");
                    assert_eq!(got.len(), n, "长度应一致");
                });
            }
        }
    });
    dev.sync().expect("同步");
}
