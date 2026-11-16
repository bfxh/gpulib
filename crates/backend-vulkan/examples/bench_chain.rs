//! 「让激活留在显存」验收：三层 conv 链，对比逐层 round-trip 与全显存链路。
//!
//! BENCH 里回读占完整流程 70.9%，`download_f16`/`download_q8` 只是「少传」。
//! 这一版验证「不传」：中间激活直接在显存里交给下一层，整条链只有一次上传 + 一次回读。
//!
//! 正确性判据：两条路径的最终输出必须**逐位相同**——它们跑同一个 kernel、同一份输入，
//! 只是中间结果有没有绕一圈 CPU。f32 上传/回读是无损的，所以位相等是强判据。
//!
//! 三层都用 conv_tiled（2x 上采样融合），所以尺寸逐层翻倍：64 → 128 → 256。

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

/// 一层 conv_tiled 的权重与参数（形状 + 量化权重 + 后处理系数）。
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
    // 量化权重：每 word 装 4 个 int8，取值范围 −16..15（够让结果非零且不平庸）。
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

    // groups 必须与 kernel 内部划分一致（见 conv_tiled.wgsl 开头）。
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
            BindingKind::Storage, // inp
            BindingKind::Storage, // wgt
            BindingKind::Storage, // scale
            BindingKind::Storage, // bias
            BindingKind::Storage, // ga
            BindingKind::Storage, // gb
            BindingKind::Storage, // out
            BindingKind::Uniform, // P
        ],
    };
    let pipe = dev.compile(&kernel).expect("编译 conv_tiled");

    // 第一层输入是 32×32（2x 上采样后得到 64×64）。
    let in_elems = batch * cin * 32 * 32;
    let inp: Vec<f32> = (0..in_elems)
        .map(|i| (i as f32 * 0.017).sin() * 0.5)
        .collect();
    let b_in = buf_f32(&dev, &inp);

    // 全显存链路要 3 个中间/结果 buffer。
    let b_mid1 = dev.create_buffer(l1.out_elems * 4).expect("分配 mid1");
    let b_mid2 = dev.create_buffer(l2.out_elems * 4).expect("分配 mid2");
    let b_out = dev.create_buffer(l3.out_elems * 4).expect("分配 out");
    dev.sync().expect("同步");

    let t_in = in_elems * 4;
    let t_mid1 = l1.out_elems * 4;
    let t_mid2 = l2.out_elems * 4;
    let t_out = l3.out_elems * 4;

    let iters = 5usize;

    // ---- 路径 B：全显存（中间激活不离开显存）----
    let mut last_b = Vec::new();
    let mut t_resident = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        upload_f32(&dev, b_in, &inp).expect("上传");
        dispatch_layer(&dev, pipe, &l1, b_in, b_mid1);
        dispatch_layer(&dev, pipe, &l2, b_mid1, b_mid2);
        dispatch_layer(&dev, pipe, &l3, b_mid2, b_out);
        dev.sync().expect("同步");
        last_b = download_f32(&dev, b_out).expect("回读");
        t_resident = t_resident.min(start.elapsed().as_secs_f64());
    }

    // ---- 路径 A：逐层 round-trip（每层算完都回读再上传）----
    let mut last_a = Vec::new();
    let mut t_roundtrip = f64::INFINITY;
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
        last_a = download_f32(&dev, b_out).expect("回读 out");
        t_roundtrip = t_roundtrip.min(start.elapsed().as_secs_f64());
    }

    // ---- 正确性：两条路径必须逐位相同 ----
    assert_eq!(last_a.len(), last_b.len(), "输出元素数不一致");
    let mut bit_diff = 0usize;
    for (a, b) in last_a.iter().zip(last_b.iter()) {
        if a.to_bits() != b.to_bits() {
            bit_diff += 1;
        }
    }
    println!(
        "正确性：输出 {} 个｜逐层 round-trip 与全显存链路位不一致 {bit_diff}（应为 0）",
        last_a.len()
    );
    assert_eq!(bit_diff, 0, "两条路径结果不一致");

    // ---- 报告 ----
    let t_total = t_in + t_out;
    let t_extra = 2 * (t_mid1 + t_mid2);
    println!();
    println!("三层 conv 链（cin=cout=64，64→128→256，batch=1）：");
    println!(
        "  全显存链路   {:>7.2} ms｜传输 {:.1} MB（仅输入 + 输出）",
        t_resident * 1e3,
        t_total as f64 / 1e6
    );
    println!(
        "  逐层 round-trip {:>7.2} ms｜传输 {:.1} MB（多出中间层来回 {:.1} MB）",
        t_roundtrip * 1e3,
        (t_total + t_extra) as f64 / 1e6,
        t_extra as f64 / 1e6
    );
    println!(
        "  → 省掉 {:.1}% 耗时｜省掉 {:.1} MB 传输（{:.1}%）",
        (1.0 - t_resident / t_roundtrip) * 100.0,
        t_extra as f64 / 1e6,
        t_extra as f64 / (t_total + t_extra) as f64 * 100.0
    );
    println!("验收通过：让激活留在显存，结果逐位一致且省掉中间层的往返");
}
