//! 验收：纯二进制路径（1 bit/元素）——逐字汉明距离 popc(a ^ b)，与 CPU 参考比对。
//!
//! 这条路径覆盖「位掩码 / 集合运算 / 汉明距离」这一族：全部走 LOP3 + POPC，
//! 不碰浮点单元，也不做任何整数乘加。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SPV: &[u8] = include_bytes!("../../../kernels/bit_hamming.spv");

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    let words = 4096usize; // 4096 个 u32 = 131072 个 bit（16 KB）
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let a: Vec<u32> = (0..words).map(|_| next()).collect();
    let b: Vec<u32> = (0..words).map(|_| next()).collect();

    let expect: u32 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x ^ y).count_ones())
        .sum();

    let ba = dev.create_buffer(words * 4).expect("分配 a");
    let bb = dev.create_buffer(words * 4).expect("分配 b");
    let bo = dev.create_buffer(words * 4).expect("分配 out");
    dev.upload(ba, &u32_bytes(&a)).expect("上传 a");
    dev.upload(bb, &u32_bytes(&b)).expect("上传 b");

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
    let pipe = dev.compile(&kernel).expect("编译 bit_hamming");

    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(bo).expect("回读");
    let got: u32 = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .sum();

    println!(
        "bit 数 {}｜u32 字 {words}｜CPU 汉明距离 {expect}｜GPU {got}｜{}",
        words * 32,
        if got == expect { "一致" } else { "不一致" }
    );
    assert_eq!(got, expect, "汉明距离与 CPU 参考不一致");
    println!("验收通过：纯二进制路径（popc(a^b)）正确");
}
