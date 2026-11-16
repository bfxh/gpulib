//! 端到端组合验收：三层 conv 链 + 激活驻留 + fp16 回读。
//!
//! 三条路径跑**同一条** conv_tiled 链路（64→128→256，cin=cout=64，batch=1）：
//!
//!   A  逐层 f32 round-trip   每层算完回读再上传（最坏情况，也是"朴素实现"）
//!   B  激活驻留 + f32 回读    中间激活留在显存，只有最终结果回读
//!   C  激活驻留 + fp16 回读   在 B 基础上把最终回读改成 fp16（量再减半）
//!
//! 正确性：A 与 B 必须**逐位相同**（f32 往返无损）；C 与 B 在 fp16 容差内
//! （`|x|·4.9e-4 + 6e-8`）。若输出超出 fp16 量程（65504），示例会明确告警而不是静默失败。

use gpulib_core::{
    BindingKind, Buffer, Device, Kernel, KernelSource, PipelineId, download_f32, upload_f32,
};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");

fn buf_f32(dev: &VulkanDevice, data: &[f32]) -> Buffer {
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    upload_f32(dev, b, data).expect("上传");
    b
}

fn buf_u32(dev: &VulkanDevice, data: &[u32]) -> Buffer {
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    dev.upload(b, &bytes).expect("上传");
    b
}

/// 一层 conv_tiled 的权重与参数。
struct Layer {
    b_wgt: Buffer,
    b_scale: Buffer,
    b_bias: Buffer,
    b_ga: Buffer,
    b_gb: Buffer,
    b_params: Buffer,
    groups: [u32; 3],
    out_elems: usize,
}

fn make_layer(
    dev: &VulkanDevice,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    batch: usize,
) -> Layer {
    let words = (cin / 16) * 36;
    let wgt: Vec<u32> = (0..cout * words)
        .map(|i| {
            let mut word = 0u32;
            for c in 0..4usize {
                let v = ((i * 7 + c * 13) % 32) as i32 - 16;
                word |= ((v as i8 as u8) as u32) << (8 * c);
            }
            word
        })
        .collect();
    let scale: Vec<f32> = (0..cout).map(|i| 0.01 + (i % 5) as f32 * 0.002).collect();
    let bias: Vec<f32> = (0..cout).map(|i| (i % 3) as f32 * 0.1).collect();
    let ga: Vec<f32> = (0..cout).map(|i| 0.5 + (i % 4) as f32 * 0.1).collect();
    let gb: Vec<f32> = (0..cout).map(|i| (i % 2) as f32 * 0.05).collect();

    let tn = h.min(16);
    let ppr = tn / 8;
    let pxy = tn * ppr;
    let ocg = 128 / pxy;
    let oc_per = ocg * 8;
    let blocks = cout / oc_per;
    let tpr = w / tn;
    let per_img = tpr * (h / tn) * blocks;

    let params: Vec<u32> = vec![
        cout as u32,
        cin as u32,
        h as u32,
        w as u32,
        words as u32,
        batch as u32,
    ];

    Layer {
        b_wgt: buf_u32(dev, &wgt),
        b_scale: buf_f32(dev, &scale),
        b_bias: buf_f32(dev, &bias),
        b_ga: buf_f32(dev, &ga),
        b_gb: buf_f32(dev, &gb),
        b_params: buf_u32(dev, &params),
        groups: [(per_img * batch) as u32, 1, 1],
        out_elems: batch * cout * h * w,
    }
}

fn dispatch_layer(dev: &VulkanDevice, pipe: PipelineId, l: &Layer, inp: Buffer, out: Buffer) {
    dev.dispatch(
        pipe,
        &[
            inp, l.b_wgt, l.b_scale, l.b_bias, l.b_ga, l.b_gb, out, l.b_params,
        ],
        l.groups,
    )
    .expect("派发");
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let (cin, cout, batch) = (64usize, 64usize, 1usize);
    let l1 = make_layer(&dev, cin, cout, 64, 64, batch);
    let l2 = make_layer(&dev, cin, cout, 128, 128, batch);
    let l3 = make_layer(&dev, cin, cout, 256, 256, batch);

    let spv: Vec<u32> = SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let kernel = Kernel {
        source: KernelSource::SpirV(spv),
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
    let pipe = dev.compile(&kernel).expect("编译 conv_tiled");

    // 输入 32×32（2x 上采样后得到 64×64）。用很小的值避免三层累积后溢出 fp16。
    let in_elems = batch * cin * 32 * 32;
    let inp: Vec<f32> = (0..in_elems)
        .map(|i| (i as f32 * 0.017).sin() * 0.05)
        .collect();
    let b_in = buf_f32(&dev, &inp);

    let b_mid1 = dev.create_buffer(l1.out_elems * 4).expect("分配 mid1");
    let b_mid2 = dev.create_buffer(l2.out_elems * 4).expect("分配 mid2");
    let b_out = dev.create_buffer(l3.out_elems * 4).expect("分配 out");
    dev.sync().expect("同步");

    let t_in = in_elems * 4;
    let t_mid1 = l1.out_elems * 4;
    let t_mid2 = l2.out_elems * 4;
    let t_out = l3.out_elems * 4;
    let iters = 5usize;

    // ---- A：逐层 f32 round-trip ----
    let mut out_a = Vec::new();
    let mut t_a = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        upload_f32(&dev, b_in, &inp).expect("上传");
        dispatch_layer(&dev, pipe, &l1, b_in, b_mid1);
        dev.sync().expect("同步 1");
        let d1 = download_f32(&dev, b_mid1).expect("回读 mid1");
        upload_f32(&dev, b_mid1, &d1).expect("重传 mid1");
        dispatch_layer(&dev, pipe, &l2, b_mid1, b_mid2);
        dev.sync().expect("同步 2");
        let d2 = download_f32(&dev, b_mid2).expect("回读 mid2");
        upload_f32(&dev, b_mid2, &d2).expect("重传 mid2");
        dispatch_layer(&dev, pipe, &l3, b_mid2, b_out);
        dev.sync().expect("同步 3");
        out_a = download_f32(&dev, b_out).expect("回读 out");
        t_a = t_a.min(start.elapsed().as_secs_f64());
    }

    // ---- B：激活驻留 + f32 回读 ----
    let mut out_b = Vec::new();
    let mut t_b = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        upload_f32(&dev, b_in, &inp).expect("上传");
        dispatch_layer(&dev, pipe, &l1, b_in, b_mid1);
        dispatch_layer(&dev, pipe, &l2, b_mid1, b_mid2);
        dispatch_layer(&dev, pipe, &l3, b_mid2, b_out);
        dev.sync().expect("同步");
        out_b = download_f32(&dev, b_out).expect("回读");
        t_b = t_b.min(start.elapsed().as_secs_f64());
    }

    // ---- C：激活驻留 + fp16 回读 ----
    let mut out_c = Vec::new();
    let mut t_c = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        upload_f32(&dev, b_in, &inp).expect("上传");
        dispatch_layer(&dev, pipe, &l1, b_in, b_mid1);
        dispatch_layer(&dev, pipe, &l2, b_mid1, b_mid2);
        dispatch_layer(&dev, pipe, &l3, b_mid2, b_out);
        dev.sync().expect("同步");
        out_c = dev.download_f16(b_out).expect("fp16 回读");
        t_c = t_c.min(start.elapsed().as_secs_f64());
    }

    // ---- 正确性 ----
    assert_eq!(out_a.len(), out_b.len(), "输出元素数不一致");
    let mut bit_diff = 0usize;
    for (a, b) in out_a.iter().zip(out_b.iter()) {
        if a.to_bits() != b.to_bits() {
            bit_diff += 1;
        }
    }
    let max_abs = out_b.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let mut max_err = 0.0f32;
    let mut worst_eps = 0.0f32;
    for (c, b) in out_c.iter().zip(out_b.iter()) {
        let err = (c - b).abs();
        max_err = max_err.max(err);
        // fp16 正规数最坏相对舍入是 2^-11 ≈ 4.8828e-4；这里给 5.0e-4 留约 2% 余量，
        // 避免最坏舍入点刚好贴边导致重跑时抖动。
        let tol = b.abs() * 5.0e-4 + 6.0e-8;
        worst_eps = worst_eps.max(err / tol);
    }
    println!(
        "正确性：A vs B 位不一致 {bit_diff}（应 0）｜输出最大绝对值 {max_abs:.1}（fp16 上界 65504）"
    );
    println!("        C vs B 最大误差 {max_err:.3e}｜ε = {worst_eps:.2}（1.0 = 容差临界）");
    assert_eq!(bit_diff, 0, "驻留路径与 round-trip 路径结果不一致");
    assert!(
        max_abs <= 65_000.0,
        "输出 {max_abs} 超出 fp16 量程，C 路径会变 Inf——请调小输入"
    );
    assert!(worst_eps <= 1.0, "fp16 回读超出容差：ε = {worst_eps}");

    // ---- 读数 ----
    let tx_a = t_in + 2 * t_mid1 + 2 * t_mid2 + t_out;
    let tx_b = t_in + t_out;
    let tx_c = t_in + t_out / 2;
    println!();
    println!("三层 conv 链（64→128→256，cin=cout=64，batch=1）：");
    println!(
        "  A 逐层 f32 round-trip   {:>7.2} ms｜传输 {:>5.1} MB",
        t_a * 1e3,
        tx_a as f64 / 1e6
    );
    println!(
        "  B 激活驻留 + f32 回读   {:>7.2} ms｜传输 {:>5.1} MB（传输 -{:.1}%）",
        t_b * 1e3,
        tx_b as f64 / 1e6,
        (1.0 - tx_b as f64 / tx_a as f64) * 100.0
    );
    println!(
        "  C 激活驻留 + fp16 回读  {:>7.2} ms｜传输 {:>5.1} MB（传输 -{:.1}%）",
        t_c * 1e3,
        tx_c as f64 / 1e6,
        (1.0 - tx_c as f64 / tx_a as f64) * 100.0
    );
    println!();
    println!(
        "  A→B（只做驻留）：耗时 -{:.1}%｜A→C（驻留 + fp16）：耗时 -{:.1}%",
        (1.0 - t_b / t_a) * 100.0,
        (1.0 - t_c / t_a) * 100.0
    );
}
