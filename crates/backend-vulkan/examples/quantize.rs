//! 减少传输量：f32 → int8 量化，把回读量压到 1/4。
//!
//! 场景：conv 的 f32 输出留在显存 → 量化 kernel（GPU 内）→ 只回读 int8。
//! 验收：反量化误差 ≤ scale/2；性能：对比回读 f32（67 MB）与 int8（16.75 MB）。

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const QUANT_SPV: &[u8] = include_bytes!("../../../kernels/quantize_q8.spv");

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    // 形状与 bench_conv_full 一致：conv 输出 256×256×256 = 16.7M 个 f32（67 MB）
    let n = 256 * 256 * 256;
    let scale = 0.01f32; // 量化步长：输出值域约 [0, 1.27]

    // 用一维量化验证正确性（不跑完整 conv，省时间；conv 与量化解耦）
    let inp: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0001).sin() * 0.5 + 0.5).collect();
    let b_in = {
        let b = dev.create_buffer(n * 4).expect("分配 inp");
        upload_f32(&dev, b, &inp).expect("上传");
        b
    };
    let qn = n / 4;
    let b_q = dev.create_buffer(qn * 4).expect("分配 int8 out");

    let params: Vec<u32> = vec![qn as u32, scale.to_bits()];
    let b_params = {
        let b = dev.create_buffer(16).expect("分配 P");
        let mut bytes = u32_bytes(&params);
        bytes.resize(16, 0);
        dev.upload(b, &bytes).expect("上传 P");
        b
    };

    let quant = Kernel {
        source: KernelSource::SpirV(
            QUANT_SPV
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    };
    let qpipe = dev.compile(&quant).expect("编译 quantize");
    let qgroups = [(qn as u32).div_ceil(256), 1, 1];

    // ---- 正确性：量化后反解，误差应 ≤ scale/2 ----
    dev.dispatch(qpipe, &[b_in, b_q, b_params], qgroups)
        .expect("量化");
    dev.sync().expect("同步");
    let raw = dev.download(b_q).expect("回读 int8");
    let mut max_err = 0.0f32;
    for (w, word) in raw.chunks_exact(4).enumerate() {
        let packed = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        for j in 0..4usize {
            let q = ((packed >> (8 * j)) & 0xff) as u8 as i8 as f32;
            let orig = inp[w * 4 + j];
            max_err = max_err.max((q * scale - orig).abs());
        }
    }
    println!(
        "量化验收：{} 个元素｜最大误差 {max_err:.4e}（阈值 scale/2 = {:.4e}）｜{}",
        n,
        scale / 2.0,
        if max_err <= scale / 2.0 + 1e-6 { "通过" } else { "超标" }
    );
    assert!(
        max_err <= scale / 2.0 + 1e-6,
        "量化误差超标：{max_err} > {}",
        scale / 2.0
    );

    // ---- 性能：回读 f32 vs int8 ----
    let iters = 5usize;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = download_f32(&dev, b_in).expect("回读 f32");
    }
    let t_f32 = start.elapsed().as_secs_f64() / iters as f64;

    let start = Instant::now();
    for _ in 0..iters {
        let _ = dev.download(b_q).expect("回读 int8");
    }
    let t_i8 = start.elapsed().as_secs_f64() / iters as f64;

    println!(
        "回读 {:.1} MB（f32）{:.2} ms｜回读 {:.1} MB（int8）{:.2} ms｜减少 {:.1}%",
        (n * 4) as f64 / 1e6,
        t_f32 * 1e3,
        qn as f64 * 4.0 / 1e6,
        t_i8 * 1e3,
        (1.0 - t_i8 / t_f32) * 100.0
    );
    println!("验收通过：int8 量化把回读量压到 1/4，误差在半个量化步长内");
}
