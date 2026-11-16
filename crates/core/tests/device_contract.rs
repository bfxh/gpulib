//! `gpulib-core` 的契约测试：不依赖任何 GPU，用 `MockDevice` 验证
//! trait 默认实现、便捷封装（`upload_f32`/`download_f32`）的错误路径与类型语义。
//!
//! 这些测试跑在纯 CPU 上，所以 `cargo test -p gpulib-core` 在没有 Vulkan 的机器上也该全绿。

use std::collections::HashMap;
use std::sync::Mutex;

use gpulib_core::{
    BindingKind, Buffer, BufferId, Device, Error, Kernel, KernelSource, PipelineId, Result,
    download_f32, upload_f32, upload_many_f32,
};

/// 只记录调用、不做真实 GPU 工作的假设备。
///
/// 刻意**不覆盖** `upload_many` / `download_q8` / `download_f16` / `upload_q8`，
/// 这样测试打到的正是 trait 的默认实现。
#[derive(Default)]
struct MockDevice {
    name: String,
    next_id: Mutex<u64>,
    buffers: Mutex<HashMap<u64, Vec<u8>>>,
    uploads: Mutex<Vec<(u64, usize)>>,
    dispatches: Mutex<usize>,
}

impl MockDevice {
    fn new() -> Self {
        Self {
            name: "mock/test".to_string(),
            ..Default::default()
        }
    }

    fn upload_count(&self) -> usize {
        self.uploads.lock().unwrap().len()
    }

    fn dispatch_count(&self) -> usize {
        *self.dispatches.lock().unwrap()
    }
}

impl Device for MockDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn create_buffer(&self, len: usize) -> Result<Buffer> {
        let mut next = self.next_id.lock().unwrap();
        *next += 1;
        let id = *next;
        self.buffers.lock().unwrap().insert(id, vec![0u8; len]);
        Ok(Buffer {
            id: BufferId(id),
            len,
        })
    }

    fn destroy_buffer(&self, buffer: Buffer) -> Result<()> {
        if self.buffers.lock().unwrap().remove(&buffer.id.0).is_none() {
            return Err(Error::Invalid(format!("未知 buffer id {}", buffer.id.0)));
        }
        Ok(())
    }

    fn upload(&self, buffer: Buffer, data: &[u8]) -> Result<()> {
        let mut buffers = self.buffers.lock().unwrap();
        let slot = buffers
            .get_mut(&buffer.id.0)
            .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))?;
        if data.len() != slot.len() {
            return Err(Error::Invalid(format!(
                "上传 {} 字节 != buffer {} 字节",
                data.len(),
                slot.len()
            )));
        }
        slot.copy_from_slice(data);
        self.uploads.lock().unwrap().push((buffer.id.0, data.len()));
        Ok(())
    }

    fn download(&self, buffer: Buffer) -> Result<Vec<u8>> {
        self.buffers
            .lock()
            .unwrap()
            .get(&buffer.id.0)
            .cloned()
            .ok_or_else(|| Error::Invalid(format!("未知 buffer id {}", buffer.id.0)))
    }

    fn compile(&self, _kernel: &Kernel) -> Result<PipelineId> {
        Ok(PipelineId(1))
    }

    fn dispatch(
        &self,
        _pipeline: PipelineId,
        _buffers: &[Buffer],
        _groups: [u32; 3],
    ) -> Result<()> {
        *self.dispatches.lock().unwrap() += 1;
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

fn kernel() -> Kernel {
    Kernel {
        source: KernelSource::SpirV(vec![0x0723_0203]),
        entry: "main".to_string(),
        workgroup: [64, 1, 1],
        bindings: vec![BindingKind::Storage],
    }
}

// ---------------------------------------------------------------- Error 语义

#[test]
fn error_display_unimplemented() {
    let e = Error::Unimplemented("某能力");
    assert!(e.to_string().contains("某能力"), "实际：{e}");
}

#[test]
fn error_display_backend() {
    let e = Error::Backend("驱动挂了".to_string());
    assert!(e.to_string().contains("驱动挂了"), "实际：{e}");
}

#[test]
fn error_display_invalid() {
    let e = Error::Invalid("参数不对".to_string());
    assert!(e.to_string().contains("参数不对"), "实际：{e}");
}

#[test]
fn error_implements_std_error() {
    // 能被当作标准错误向上传播（`?` 转 Box<dyn Error>）。
    let boxed: Box<dyn std::error::Error> = Box::new(Error::Invalid("x".to_string()));
    assert!(boxed.to_string().contains('x'));
}

// ---------------------------------------------------------------- 默认实现

#[test]
fn default_download_q8_is_unimplemented() {
    let dev = MockDevice::new();
    let b = dev.create_buffer(4).unwrap();
    match dev.download_q8(b, 1.0) {
        Err(Error::Unimplemented(_)) => {}
        other => panic!("默认 download_q8 应返回 Unimplemented，实际：{other:?}"),
    }
}

#[test]
fn default_download_f16_is_unimplemented() {
    let dev = MockDevice::new();
    let b = dev.create_buffer(4).unwrap();
    match dev.download_f16(b) {
        Err(Error::Unimplemented(_)) => {}
        other => panic!("默认 download_f16 应返回 Unimplemented，实际：{other:?}"),
    }
}

#[test]
fn default_upload_q8_is_unimplemented() {
    let dev = MockDevice::new();
    let b = dev.create_buffer(4).unwrap();
    match dev.upload_q8(b, &[1i8], 1.0) {
        Err(Error::Unimplemented(_)) => {}
        other => panic!("默认 upload_q8 应返回 Unimplemented，实际：{other:?}"),
    }
}

#[test]
fn upload_many_default_delegates_to_upload() {
    let dev = MockDevice::new();
    let a = dev.create_buffer(8).unwrap();
    let b = dev.create_buffer(8).unwrap();
    let c = dev.create_buffer(8).unwrap();
    dev.upload_many(&[(a, &[1u8; 8][..]), (b, &[2u8; 8][..]), (c, &[3u8; 8][..])])
        .expect("批量上传应成功");
    // 默认实现逐个调用 upload，所以计数应为 3。
    assert_eq!(dev.upload_count(), 3);
    assert_eq!(dev.download(a).unwrap(), vec![1u8; 8]);
    assert_eq!(dev.download(b).unwrap(), vec![2u8; 8]);
    assert_eq!(dev.download(c).unwrap(), vec![3u8; 8]);
}

#[test]
fn upload_many_default_propagates_first_error() {
    let dev = MockDevice::new();
    let good = dev.create_buffer(4).unwrap();
    let bad = dev.create_buffer(8).unwrap();
    // 第二个条目长度不匹配 → 应该报错且不再继续。
    let err = dev.upload_many(&[(good, &[0u8; 4][..]), (bad, &[0u8; 3][..])]);
    assert!(err.is_err(), "长度不匹配应失败");
}

// ---------------------------------------------------------------- f32 便捷封装

#[test]
fn upload_f32_casts_to_bytes() {
    let dev = MockDevice::new();
    let data = vec![1.0f32, -2.5, 3.25];
    let b = dev.create_buffer(data.len() * 4).unwrap();
    upload_f32(&dev, b, &data).expect("上传 f32");
    let raw = dev.download(b).unwrap();
    assert_eq!(raw.len(), 12);
    let back: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // f32 往返无损（位相等）。
    for (a, b) in data.iter().zip(&back) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn upload_many_f32_batch_casts() {
    let dev = MockDevice::new();
    let x = vec![1.0f32, 2.0];
    let y = vec![3.0f32, 4.0, 5.0];
    let bx = dev.create_buffer(x.len() * 4).unwrap();
    let by = dev.create_buffer(y.len() * 4).unwrap();
    upload_many_f32(&dev, &[(bx, x.as_slice()), (by, y.as_slice())]).expect("批量上传");
    assert_eq!(dev.upload_count(), 2);
    assert_eq!(dev.download(bx).unwrap().len(), 8);
    assert_eq!(dev.download(by).unwrap().len(), 12);
}

#[test]
fn download_f32_rejects_unaligned_length() {
    let dev = MockDevice::new();
    let b = dev.create_buffer(3).unwrap(); // 不是 4 的倍数
    match download_f32(&dev, b) {
        Err(Error::Invalid(msg)) => assert!(msg.contains('3'), "错误信息应提到长度：{msg}"),
        other => panic!("非 4 倍数应返回 Invalid，实际：{other:?}"),
    }
}

#[test]
fn download_f32_empty_buffer() {
    let dev = MockDevice::new();
    let b = dev.create_buffer(0).unwrap();
    let out = download_f32(&dev, b).expect("空 buffer 应返回空 Vec");
    assert!(out.is_empty());
}

#[test]
fn download_f32_roundtrip_values() {
    let dev = MockDevice::new();
    let data = vec![0.0f32, -0.0, 1e-30, 1e30, f32::MIN, f32::MAX, 0.1];
    let b = dev.create_buffer(data.len() * 4).unwrap();
    upload_f32(&dev, b, &data).unwrap();
    let back = download_f32(&dev, b).unwrap();
    for (a, b) in data.iter().zip(&back) {
        assert_eq!(a.to_bits(), b.to_bits(), "f32 往返应逐位相同");
    }
}

// ---------------------------------------------------------------- 类型语义

#[test]
fn buffer_is_copy_and_eq() {
    let a = Buffer {
        id: BufferId(7),
        len: 16,
    };
    let b = a; // Copy
    assert_eq!(a.id, b.id);
    assert_eq!(a.len, b.len);
    // `Buffer` 只有 `Clone, Copy, Debug`（没有 PartialEq），所以按字段比较。
}

#[test]
fn buffer_id_hashable() {
    let mut map = HashMap::new();
    map.insert(BufferId(1), "one");
    map.insert(BufferId(2), "two");
    assert_eq!(map.get(&BufferId(2)), Some(&"two"));
}

#[test]
fn binding_kind_hashable_and_distinct() {
    let mut map = HashMap::new();
    map.insert(BindingKind::Storage, 0);
    map.insert(BindingKind::Uniform, 1);
    assert_eq!(map.len(), 2);
    assert_eq!(map.get(&BindingKind::Storage), Some(&0));
}

#[test]
fn kernel_source_variants_constructible() {
    let all = [
        KernelSource::SpirV(vec![1, 2, 3]),
        KernelSource::Glsl("void main(){}".to_string()),
        KernelSource::Msl("kernel void main(){}".to_string()),
        KernelSource::AscendC("extern \"C\" __global__ void main(){}".to_string()),
    ];
    assert_eq!(all.len(), 4);
    // Clone 应保留变体
    for src in &all {
        let cloned = src.clone();
        assert_eq!(std::mem::discriminant(src), std::mem::discriminant(&cloned));
    }
}

#[test]
fn kernel_carries_binding_order() {
    let k = Kernel {
        source: KernelSource::SpirV(vec![]),
        entry: "cs".to_string(),
        workgroup: [128, 2, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Uniform,
            BindingKind::Storage,
        ],
    };
    assert_eq!(k.entry, "cs");
    assert_eq!(k.workgroup, [128, 2, 1]);
    assert_eq!(k.bindings.len(), 3);
    assert_eq!(k.bindings[1], BindingKind::Uniform);
}

#[test]
fn device_is_send_and_sync() {
    // trait 约束 Device: Send + Sync，这里做编译期确认。
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MockDevice>();
}

#[test]
fn dispatch_and_sync_reach_backend() {
    let dev = MockDevice::new();
    let a = dev.create_buffer(4).unwrap();
    let k = kernel();
    let pipe = dev.compile(&k).unwrap();
    dev.dispatch(pipe, &[a], [1, 1, 1]).unwrap();
    dev.dispatch(pipe, &[a], [1, 1, 1]).unwrap();
    dev.sync().unwrap();
    assert_eq!(dev.dispatch_count(), 2);
}

#[test]
fn destroy_unknown_buffer_errors() {
    let dev = MockDevice::new();
    let b = dev.create_buffer(4).unwrap();
    dev.destroy_buffer(b).unwrap();
    // 再释放一次应报错（语义上 buffer 已失效）。
    assert!(dev.destroy_buffer(b).is_err(), "重复释放应报错");
}
