//! P0 验收：Vulkan 后端跑通 vector add，与 CPU 参考逐元素比对。
//!
//! 覆盖整条链路：建设备 → 分配 buffer → 上传 → 编译内核 → dispatch → 回读 → 比对。

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
    let expect: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bo = dev.create_buffer(n * 4).expect("分配 out");
    upload_f32(&dev, ba, &a).expect("上传 a");
    upload_f32(&dev, bb, &b).expect("上传 b");

    let words: Vec<u32> = SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let kernel = Kernel {
        source: KernelSource::SpirV(words),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译内核");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let got = download_f32(&dev, bo).expect("回读");
    let mut diff = 0usize;
    for (g, e) in got.iter().zip(&expect) {
        if (g - e).abs() > 1e-6 {
            diff += 1;
        }
    }
    println!("n={n}｜workgroup=256｜groups={groups:?}｜不一致 {diff} 个");
    assert_eq!(diff, 0, "vector add 与 CPU 参考不一致");
    println!("P0 验收通过：Vulkan 后端 vector add DIFF = 0");
}
