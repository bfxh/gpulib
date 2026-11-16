//! CONV_TILED 完整流程：上传 → 计算 → 回读，测传输占比。
//!
//! 用来判断「传输与计算重叠」值不值得做：
//! 传输占比小 → 重叠无意义，应优化计算；占比大 → 双 queue 重叠收益可观。

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    let (cin, cout, h, w, batch) = (256usize, 256usize, 256usize, 256usize, 1usize);
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9;

    let inp = vec![0.01f32; batch * cin * ih * iw];
    let wgt = vec![0x0101_0101u32; cout * words];
    let scale = vec![0.5f32; cout];
    let bias = vec![0.0f32; cout];
    let ga = vec![1.0f32; cout];
    let gb = vec![0.0f32; cout];
    let params: Vec<u32> = vec![
        cout as u32, cin as u32, h as u32, w as u32, words as u32, batch as u32,
    ];

    let buf_f32 = |data: &[f32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        upload_f32(&dev, b, data).expect("上传");
        b
    };
    let b_inp = buf_f32(&inp);
    let b_wgt = {
        let b = dev.create_buffer(wgt.len() * 4).expect("分配");
        dev.upload(b, &u32_bytes(&wgt)).expect("上传");
        b
    };
    let b_scale = buf_f32(&scale);
    let b_bias = buf_f32(&bias);
    let b_ga = buf_f32(&ga);
    let b_gb = buf_f32(&gb);
    let b_out = dev
        .create_buffer(batch * cout * h * w * 4)
        .expect("分配 out");
    let b_params = {
        let b = dev.create_buffer(params.len() * 4).expect("分配");
        dev.upload(b, &u32_bytes(&params)).expect("上传");
        b
    };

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
    let pipe = dev.compile(&kernel).expect("编译");
    let bufs = [b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params];
    let blocks = cout / 32;
    let per_img = (w / 16) * (h / 16) * blocks;
    let groups = [(per_img * batch) as u32, 1, 1];

    // 预热
    dev.dispatch(pipe, &bufs, groups).expect("预热");
    dev.sync().expect("同步");

    let iters = 5usize;

    // ① 纯计算
    let start = Instant::now();
    for _ in 0..iters {
        dev.dispatch(pipe, &bufs, groups).expect("派发");
    }
    dev.sync().expect("同步");
    let t_compute = start.elapsed().as_secs_f64() / iters as f64;

    // ② 纯上传（8 个 buffer）
    let start = Instant::now();
    for _ in 0..iters {
        upload_f32(&dev, b_inp, &inp).expect("上传 inp");
        dev.upload(b_wgt, &u32_bytes(&wgt)).expect("上传 wgt");
    }
    let t_upload = start.elapsed().as_secs_f64() / iters as f64;

    // ③ 纯回读（67 MB）
    let start = Instant::now();
    for _ in 0..iters {
        let _ = download_f32(&dev, b_out).expect("回读");
    }
    let t_download = start.elapsed().as_secs_f64() / iters as f64;

    // ④ 完整流程：上传 + 计算 + 回读
    let start = Instant::now();
    for _ in 0..iters {
        upload_f32(&dev, b_inp, &inp).expect("上传");
        dev.upload(b_wgt, &u32_bytes(&wgt)).expect("上传");
        dev.dispatch(pipe, &bufs, groups).expect("派发");
        dev.sync().expect("同步");
        let _ = download_f32(&dev, b_out).expect("回读");
    }
    let t_full = start.elapsed().as_secs_f64() / iters as f64;

    let ms = |v: f64| v * 1e3;
    println!(
        "纯计算 {:.2} ms｜纯上传 {:.2} ms｜纯回读 {:.2} ms｜完整流程 {:.2} ms",
        ms(t_compute),
        ms(t_upload),
        ms(t_download),
        ms(t_full)
    );
    println!(
        "传输占比：上传 {:.1}%｜回读 {:.1}%｜合计 {:.1}%（相对完整流程）",
        ms(t_upload) / ms(t_full) * 100.0,
        ms(t_download) / ms(t_full) * 100.0,
        (ms(t_upload) + ms(t_download)) / ms(t_full) * 100.0
    );
    let overlap_gain = (ms(t_upload) + ms(t_download)).min(ms(t_compute));
    println!(
        "若完全重叠（传输藏进计算）：{:.2} → {:.2} ms，理论收益 {:.1}%",
        ms(t_full),
        ms(t_full) - overlap_gain,
        overlap_gain / ms(t_full) * 100.0
    );
}
