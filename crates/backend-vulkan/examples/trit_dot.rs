//! 验收：三值点积走二进制位运算（pos/neg 双位平面 + popcount），与 CPU 参考比对。
//!
//! 这条路径验证「三进制交给二进制」是否在 Vulkan 上正确且高效：
//! 每次 dispatch 处理 32 个 trit/线程，无任何浮点乘加。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SPV: &[u8] = include_bytes!("../../../kernels/trit_dot.spv");

/// 把 trit 向量（-1/0/1）打包成 pos/neg 双位平面，每 32 个 trit 一个 u32。
fn pack(trits: &[i8]) -> (Vec<u32>, Vec<u32>) {
    let words = trits.len().div_ceil(32);
    let mut pos = vec![0u32; words];
    let mut neg = vec![0u32; words];
    for (k, &t) in trits.iter().enumerate() {
        let word = k / 32;
        let bit = 1u32 << (k % 32);
        if t > 0 {
            pos[word] |= bit;
        } else if t < 0 {
            neg[word] |= bit;
        }
    }
    (pos, neg)
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    // 32K 个 trit = 1024 个 u32
    let n = 32 * 1024;
    let mut state = 0x1234_5678u64;
    let mut next_trit = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        match (state >> 33) % 3 {
            0 => 1i8,
            1 => -1,
            _ => 0,
        }
    };
    let a: Vec<i8> = (0..n).map(|_| next_trit()).collect();
    let b: Vec<i8> = (0..n).map(|_| next_trit()).collect();

    let expect: i32 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i32) * (*y as i32))
        .sum();

    let (ap, an) = pack(&a);
    let (bp, bn) = pack(&b);
    let words = ap.len();

    let buf = |bytes: Vec<u8>| {
        let b = dev.create_buffer(bytes.len()).expect("分配");
        dev.upload(b, &bytes).expect("上传");
        b
    };
    let b_ap = buf(u32_bytes(&ap));
    let b_an = buf(u32_bytes(&an));
    let b_bp = buf(u32_bytes(&bp));
    let b_bn = buf(u32_bytes(&bn));
    let b_out = dev.create_buffer(words * 4).expect("分配 out");

    let spv: Vec<u32> = SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let kernel = Kernel {
        source: KernelSource::SpirV(spv),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 5],
    };
    let pipe = dev.compile(&kernel).expect("编译 trit_dot");

    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[b_ap, b_an, b_bp, b_bn, b_out], groups)
        .expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(b_out).expect("回读");
    let got: i32 = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .sum();

    println!(
        "trit 数 {n}｜u32 字 {words}｜CPU 点积 {expect}｜GPU 点积 {got}｜{}",
        if got == expect { "一致" } else { "不一致" }
    );
    assert_eq!(got, expect, "三值点积与 CPU 参考不一致");
    println!("验收通过：三值 → 二进制位运算（popcount）路径正确");
}
