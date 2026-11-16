//! 纯带宽微基准（`bench_trit_bw`）所用归约 kernel 的正确性测试。
//!
//! 这两个 kernel 是证据链第 1 级「6.86× 纯带宽上界」的唯一来源，但基准里
//! 长期用构造数据（`pos=0x5555_5555`、`neg=0xAAAA_AAAA`）且从不回读——
//! 两者 `popc` 都是 16，差值恒为 0，等于用全零输出在测带宽。
//!
//! 语义说明：
//! - `sum_trit`：每 word 32 个 trit，输出 `popc(pos) - popc(neg)`，
//!   以 `u32` 写出，负值按二进制补码回绕。
//! - `sum_i8`：每 word 4 个字节，按**无符号** `& 0xff` 求和（纯带宽基线，
//!   不承担 int8 数值语义）。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SUM_I8_SPV: &[u8] = include_bytes!("../../../kernels/sum_i8.spv");
const SUM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/sum_trit.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// P { n, pad0, pad1, pad2 }
fn params_buf(dev: &VulkanDevice, n: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&n.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    let buf = dev.create_buffer(16).expect("params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn get_u32(dev: &VulkanDevice, buf: Buffer) -> Vec<u32> {
    dev.download(buf)
        .expect("下载")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dev_or_skip() -> Option<VulkanDevice> {
    VulkanDevice::new().ok()
}

fn lcg(seed0: u64) -> impl FnMut() -> u32 {
    let mut seed = seed0;
    move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    }
}

#[test]
fn sum_trit_matches_popcount_difference() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    let n = 4096usize;
    let mut next = lcg(0xA5A5_1234_5678_9ABC);
    let pos: Vec<u32> = (0..n).map(|_| next()).collect();
    let neg: Vec<u32> = (0..n).map(|_| next()).collect();

    // 参考：注意负值按 u32 回绕，与 kernel 的写法一致
    let expected: Vec<u32> = pos
        .iter()
        .zip(&neg)
        .map(|(p, q)| (p.count_ones() as i32 - q.count_ones() as i32) as u32)
        .collect();

    let b_pos = dev.create_buffer(n * 4).expect("pos");
    let b_neg = dev.create_buffer(n * 4).expect("neg");
    dev.upload(b_pos, &u32s_bytes(&pos)).expect("上传 pos");
    dev.upload(b_neg, &u32s_bytes(&neg)).expect("上传 neg");
    let b_out = dev.create_buffer(n * 4).expect("out");
    let b_p = params_buf(&dev, n as u32);

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SUM_TRIT_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 sum_trit");
    dev.dispatch(
        pipe,
        &[b_pos, b_neg, b_out, b_p],
        [(n as u32).div_ceil(256), 1, 1],
    )
    .expect("派发");
    dev.sync().expect("同步");

    let got = get_u32(&dev, b_out);
    let bad = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
    // 随机数据下差值必须覆盖正、负两侧，否则说明等价于全零输入
    let nonzero = expected.iter().filter(|&&v| v != 0).count();
    println!("sum_trit：{n} 个输出，{bad} 个不匹配，{nonzero} 个非零");
    assert_eq!(bad, 0, "sum_trit 与 popc 差值参考不一致：{bad} 个");
    assert!(
        nonzero > n / 2,
        "参考值大部分为 0，说明测试数据没有区分度（非零 {nonzero}/{n}）"
    );
}

#[test]
fn sum_i8_matches_unsigned_byte_sum() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    let n = 4096usize;
    let mut next = lcg(0x5A5A_0F0F_2468_1357);
    let words: Vec<u32> = (0..n).map(|_| next()).collect();

    // kernel 语义：每个字节按无符号求和
    let expected: Vec<u32> = words
        .iter()
        .map(|w| (0..4).map(|j| (w >> (j * 8)) & 0xff).sum::<u32>())
        .collect();

    let b_w = dev.create_buffer(n * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&words)).expect("上传 w");
    let b_out = dev.create_buffer(n * 4).expect("out");
    let b_p = params_buf(&dev, n as u32);

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SUM_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 sum_i8");
    dev.dispatch(pipe, &[b_w, b_out, b_p], [(n as u32).div_ceil(256), 1, 1])
        .expect("派发");
    dev.sync().expect("同步");

    let got = get_u32(&dev, b_out);
    let bad = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
    println!("sum_i8：{n} 个输出，{bad} 个不匹配");
    assert_eq!(bad, 0, "sum_i8 与无符号字节和参考不一致：{bad} 个");
}
