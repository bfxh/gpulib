//! 端到端：CONV_TILED → int8 量化 → 只回读 int8。
//!
//! 对比两条路径的完整流程耗时：
//!   A) conv 输出 f32 → 回读 67 MB
//!   B) conv 输出 f32（留显存）→ 量化 kernel → 回读 16.8 MB int8
//!
//! 这是「减少传输量」的端到端验证，不是单点对比。

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const CONV_SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");
const QUANT_SPV: &[u8] = include_bytes!("../../../kernels/quantize_q8.spv");

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    let (cin, cout, h, w, batch) = (256usize, 256usize, 256usize, 256usize, 1usize);
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9;
    let n_out = batch * cout * h * w; // 16.7M 个 f32 = 67 MB
    let qn = n_out / 4; // 16.8 MB int8（打包成 u32）

    let inp = vec![0.01f32; batch * cin * ih * iw];
    let wgt = vec![0x0101_0101u32; cout * words];
    let scale = vec![0.5f32; cout];
    let bias = vec![0.0f32; cout];
    let ga = vec![1.0f32; cout];
    let gb = vec![0.0f32; cout];

    let buf_f32 = |data: &[f32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        upload_f32(&dev, b, data).expect("上传");
        b
    };
    let b_inp = buf_f32(&inp);
    let b_wgt = {
        let b = dev.create_buffer(wgt.len() * 4).expect("分配 wgt");
        dev.upload(b, &u32_bytes(&wgt)).expect("上传 wgt");
        b
    };
    let b_scale = buf_f32(&scale);
    let b_bias = buf_f32(&bias);
    let b_ga = buf_f32(&ga);
    let b_gb = buf_f32(&gb);
    let b_out = dev.create_buffer(n_out * 4).expect("分配 conv out");
    let params: Vec<u32> = vec![
        cout as u32, cin as u32, h as u32, w as u32, words as u32, batch as u32,
    ];
    let b_params = {
        let b = dev.create_buffer(params.len() * 4).expect("分配 P");
        dev.upload(b, &u32_bytes(&params)).expect("上传 P");
        b
    };

    let conv = Kernel {
        source: KernelSource::SpirV(
            CONV_SPV
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        entry: "main".to_string(),
        workgroup: [128, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    };
    let conv_pipe = dev.compile(&conv).expect("编译 conv");
    let bufs = [
        b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params,
    ];
    let blocks = cout / 32;
    let per_img = (w / 16) * (h / 16) * blocks;
    let conv_groups = [(per_img * batch) as u32, 1, 1];

    // 量化 kernel：f32 → int8（4 个打包进 u32）
    let qscale = 0.05f32; // conv 输出量级较大，步长取 0.05
    let b_q = dev.create_buffer(qn * 4).expect("分配 int8 out");
    let qparams: Vec<u32> = vec![qn as u32, qscale.to_bits()];
    let b_qparams = {
        let b = dev.create_buffer(16).expect("分配 qP");
        let mut bytes = u32_bytes(&qparams);
        bytes.resize(16, 0);
        dev.upload(b, &bytes).expect("上传 qP");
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
    let quant_pipe = dev.compile(&quant).expect("编译 quant");
    let quant_groups = [(qn as u32).div_ceil(256), 1, 1];

    let iters = 5usize;

    // A) conv → 回读 f32（67 MB）
    let start = Instant::now();
    for _ in 0..iters {
        dev.dispatch(conv_pipe, &bufs, conv_groups).expect("conv");
        dev.sync().expect("同步");
        let _ = download_f32(&dev, b_out).expect("回读 f32");
    }
    let t_a = start.elapsed().as_secs_f64() / iters as f64;

    // B) conv → 量化 → 回读 int8（16.8 MB）
    let start = Instant::now();
    for _ in 0..iters {
        dev.dispatch(conv_pipe, &bufs, conv_groups).expect("conv");
        dev.dispatch(quant_pipe, &[b_out, b_q, b_qparams], quant_groups)
            .expect("quant");
        dev.sync().expect("同步");
        let _ = dev.download(b_q).expect("回读 int8");
    }
    let t_b = start.elapsed().as_secs_f64() / iters as f64;

    println!(
        "A) conv → 回读 f32 67 MB ：{:.2} ms",
        t_a * 1e3
    );
    println!(
        "B) conv → 量化 → 回读 int8 16.8 MB：{:.2} ms",
        t_b * 1e3
    );
    println!(
        "端到端收益：{:.1}%（{:.2} → {:.2} ms）",
        (1.0 - t_b / t_a) * 100.0,
        t_a * 1e3,
        t_b * 1e3
    );
}
