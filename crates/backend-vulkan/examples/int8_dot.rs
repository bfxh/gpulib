//! 验收：int8 定点路径——硬件 dot4I8Packed（每 u32 打包 4 个 int8），与 CPU 参考比对。
//!
//! 对齐 driftnet/src/dp4a.rs 的做法：激活 int8、权重三值/小整数量化，
//! NVIDIA 上走 dp4a 指令，不碰浮点单元。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SPV: &[u8] = include_bytes!("../../../kernels/int8_dot.spv");

/// 把 int8 向量按 4 个一组打包进 u32（与 dp4a 的布局一致）。
fn pack4(v: &[i8]) -> Vec<u32> {
    v.chunks_exact(4)
        .map(|c| {
            (c[0] as u8 as u32)
                | ((c[1] as u8 as u32) << 8)
                | ((c[2] as u8 as u32) << 16)
                | ((c[3] as u8 as u32) << 24)
        })
        .collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    let words = 4096usize; // 4096 个 u32 = 16384 个 int8
    let n = words * 4;
    let mut state = 0xDEAD_BEEF_CAFE_1234u64;
    let mut next_i8 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (((state >> 33) % 255) as i32 - 127) as i8
    };
    let a: Vec<i8> = (0..n).map(|_| next_i8()).collect();
    let b: Vec<i8> = (0..n).map(|_| next_i8()).collect();

    let expect: i32 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i32) * (*y as i32))
        .sum();

    let pa = pack4(&a);
    let pb = pack4(&b);

    let ba = dev.create_buffer(words * 4).expect("分配 a");
    let bb = dev.create_buffer(words * 4).expect("分配 b");
    let bo = dev.create_buffer(words * 4).expect("分配 out");
    dev.upload(ba, &u32_bytes(&pa)).expect("上传 a");
    dev.upload(bb, &u32_bytes(&pb)).expect("上传 b");

    let spv: Vec<u32> = SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let kernel = Kernel {
        source: KernelSource::SpirV(spv),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译 int8_dot");

    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(bo).expect("回读");
    let got: i32 = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .sum();

    println!(
        "int8 数 {n}｜u32 字 {words}｜CPU 点积 {expect}｜GPU {got}｜{}",
        if got == expect { "一致" } else { "不一致" }
    );
    assert_eq!(got, expect, "int8 点积与 CPU 参考不一致");
    println!("验收通过：int8 定点路径（dot4I8Packed）正确");
}
