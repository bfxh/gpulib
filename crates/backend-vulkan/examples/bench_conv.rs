//! CONV_TILED 大尺寸性能基线：实测 GFLOPS 与理论峰值对比。
//!
//! 正确性已由 conv_tiled.rs 在最小尺寸上验证（DIFF=0），这里只测吞吐。
//! 规模：cin=cout=256、h=w=256、batch=1 → 每次 2·cout·h·w·cin·9 = 77.3 GFLOP。

use gpulib_core::{upload_f32, BindingKind, Device, Kernel, KernelSource};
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
    let wgt = vec![0x0101_0101u32; cout * words]; // 每字节 1，避免全 0 被优化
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
    let b_out = dev
        .create_buffer(batch * cout * h * w * 4)
        .expect("分配 out");
    let params: Vec<u32> = vec![
        cout as u32, cin as u32, h as u32, w as u32, words as u32, batch as u32,
    ];
    let b_params = {
        let b = dev.create_buffer(params.len() * 4).expect("分配 P");
        dev.upload(b, &u32_bytes(&params)).expect("上传 P");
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
    let bufs = [
        b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params,
    ];

    // per_img = (w/tn) * (h/tn) * blocks；tn=16, oc_per=32 → blocks=cout/32, tpr=w/16
    let blocks = cout / 32;
    let per_img = (w / 16) * (h / 16) * blocks;
    let groups = [(per_img * batch) as u32, 1, 1];

    for _ in 0..3 {
        dev.dispatch(pipe, &bufs, groups).expect("预热");
    }
    dev.sync().expect("同步");

    let iters = 10usize;
    let start = Instant::now();
    for _ in 0..iters {
        dev.dispatch(pipe, &bufs, groups).expect("派发");
    }
    dev.sync().expect("同步");
    let secs = start.elapsed().as_secs_f64();

    // 2·cout·h·w·cin·9 FLOP / 次
    let flops = 2.0 * cout as f64 * h as f64 * w as f64 * cin as f64 * 9.0 * iters as f64;
    let gflops = flops / secs / 1e9;
    let per_conv_ms = secs / iters as f64 * 1e3;
    println!(
        "CONV_TILED cin={cin} cout={cout} h={h} w={w}｜workgroups {}｜{} 次｜{:.1} GFLOP/次",
        per_img * batch,
        iters,
        flops / iters as f64 / 1e9
    );
    println!(
        "  {:.3} s 总｜{:.2} ms/次｜**{:.1} GFLOPS**（理论 FP32 峰值约 22 TFLOPS → {:.1}%）",
        secs,
        per_conv_ms,
        gflops,
        gflops / 22000.0 * 100.0
    );
}
