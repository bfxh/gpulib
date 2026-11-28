//! `TritTensor` 的 CPU/GPU 对照。没有 Vulkan 设备时明确跳过，不伪装通过。

use gpulib_trit::{dot_gpu, TritTensor};
use gpulib_vulkan::VulkanDevice;

fn random_trits(n: usize, seed0: u64) -> Vec<i8> {
    let mut seed = seed0;
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match (seed >> 33) % 3 {
                0 => 1,
                1 => -1,
                _ => 0,
            }
        })
        .collect()
}

#[test]
fn pack_roundtrip() {
    let trits = random_trits(32 * 1024 + 7, 0x1234_5678);
    let t = TritTensor::from_trits(&trits).expect("打包");
    assert_eq!(t.len, trits.len());
    assert_eq!(t.to_trits(), trits);
}

#[test]
fn rejects_out_of_range() {
    assert!(TritTensor::from_trits(&[1, 0, 2]).is_err());
    assert!(TritTensor::from_trits(&[1, 0, -2]).is_err());
}

#[test]
fn dot_matches_cpu_reference() {
    let n = 32 * 1024;
    let a = random_trits(n, 0x1234_5678);
    let b = random_trits(n, 0x9abc_def0);
    let ta = TritTensor::from_trits(&a).expect("打包 a");
    let tb = TritTensor::from_trits(&b).expect("打包 b");

    let expect: i64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i64) * (*y as i64))
        .sum();
    assert_eq!(ta.dot_cpu(&tb).expect("CPU 参考"), expect);

    let Some(dev) = VulkanDevice::new().ok() else {
        eprintln!("跳过 GPU 对照：没有可用的 Vulkan 设备");
        return;
    };
    let got = dot_gpu(&dev, &ta, &tb).expect("GPU 点积");
    assert_eq!(got, expect, "GPU 点积与 CPU 参考不一致");
}
