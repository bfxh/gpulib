//! int8 基线的正确性测试。
//!
//! 证据链里所有三进制加速比都是「相对 int8」的比值，int8 是分母。而 int8 的两个
//! kernel 在基准里长期用 `0x0101_0101` 构造权重（每个 int8 恒为 1）且从不回读，
//! 符号扩展一旦写错也不会暴露。本测试用随机 int8 权重 + 随机 f32 激活校验。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const GEMV_I8_SPV: &[u8] = include_bytes!("../../../kernels/gemv_i8.spv");
const GEMM_I8_SPV: &[u8] = include_bytes!("../../../kernels/gemm_i8_batch.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, m: u32, k: u32, batch: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&m.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&batch.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    let buf = dev.create_buffer(16).expect("params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

fn f32s_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn get_f32(dev: &VulkanDevice, buf: Buffer) -> Vec<f32> {
    dev.download(buf)
        .expect("下载")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dev_or_skip() -> Option<VulkanDevice> {
    VulkanDevice::new().ok()
}

struct Fixture {
    w: Vec<i8>,
    x: Vec<f32>,
    m: usize,
    k: usize,
    batch: usize,
}

fn make(m: usize, k: usize, batch: usize, seed0: u64) -> Fixture {
    let mut seed = seed0;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    // 覆盖整个 int8 值域，包含 -128 / 127 边界
    let w: Vec<i8> = (0..m * k).map(|_| (next() as i32 - 128) as i8).collect();
    let x: Vec<f32> = (0..batch * k)
        .map(|_| (next() as f32 / u32::MAX as f32) * 2.0 - 1.0)
        .collect();
    Fixture { w, x, m, k, batch }
}

impl Fixture {
    /// 每 word 装 4 个 int8，低字节是 k 方向第一个
    fn packed(&self) -> Vec<u32> {
        let words = self.k / 4;
        let mut w = vec![0u32; self.m * words];
        for r in 0..self.m {
            for c in 0..self.k {
                let byte = (self.w[r * self.k + c] as u8) as u32;
                w[r * words + c / 4] |= byte << ((c % 4) * 8);
            }
        }
        w
    }

    fn reference(&self) -> Vec<f32> {
        let mut r = vec![0f32; self.m * self.batch];
        for row in 0..self.m {
            for b in 0..self.batch {
                let mut s = 0f32;
                for c in 0..self.k {
                    s += (self.w[row * self.k + c] as f32) * self.x[b * self.k + c];
                }
                r[row * self.batch + b] = s;
            }
        }
        r
    }
}

fn max_rel_err(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| {
            let denom = b.abs().max(1.0);
            (a - b).abs() / denom
        })
        .fold(0f32, f32::max)
}

#[test]
fn int8_gemv_matches_reference() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    let f = make(64, 256, 1, 0x1122_3344_5566_7788u64);
    let wpack = f.packed();
    let reference = f.reference();
    let groups = [(f.m as u32).div_ceil(256), 1, 1];

    let b_w = dev.create_buffer(wpack.len() * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&wpack)).expect("上传 w");
    let b_x = dev.create_buffer(f.k * 4).expect("x");
    dev.upload(b_x, &f32s_bytes(&f.x)).expect("上传 x");
    let b_y = dev.create_buffer(f.m * 4).expect("y");
    let b_p = params_buf(&dev, f.m as u32, f.k as u32, 1);

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_i8");
    dev.dispatch(pipe, &[b_w, b_x, b_y, b_p], groups)
        .expect("派发");
    dev.sync().expect("同步");

    let got = get_f32(&dev, b_y);
    let err = max_rel_err(&got, &reference);
    println!("gemv_i8：最大相对误差 {err:.3e}");
    assert!(err < 1e-4, "gemv_i8 与参考不一致，最大相对误差 {err:.3e}");
}

#[test]
fn int8_gemm_batch_matches_reference() {
    let Some(dev) = dev_or_skip() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    let f = make(64, 256, 4, 0x99AA_BBCC_DDEE_FF00u64);
    let wpack = f.packed();
    let reference = f.reference();
    let groups = [(f.m as u32).div_ceil(256), 1, 1];

    let b_w = dev.create_buffer(wpack.len() * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&wpack)).expect("上传 w");
    let b_x = dev.create_buffer(f.batch * f.k * 4).expect("x");
    dev.upload(b_x, &f32s_bytes(&f.x)).expect("上传 x");
    let b_y = dev.create_buffer(f.m * f.batch * 4).expect("y");
    let b_p = params_buf(&dev, f.m as u32, f.k as u32, f.batch as u32);

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemm_i8_batch");
    dev.dispatch(pipe, &[b_w, b_x, b_y, b_p], groups)
        .expect("派发");
    dev.sync().expect("同步");

    let got = get_f32(&dev, b_y);
    let err = max_rel_err(&got, &reference);
    println!("gemm_i8_batch：最大相对误差 {err:.3e}");
    assert!(
        err < 1e-4,
        "gemm_i8_batch 与参考不一致，最大相对误差 {err:.3e}"
    );
}
