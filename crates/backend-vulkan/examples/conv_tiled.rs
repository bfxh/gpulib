//! 验收：driftnet 的核心卷积 CONV_TILED（tiled + 2x 上采样融合 + 量化权重）。
//!
//! kernel 的 WGSL 原样取自 driftnet/crates/driftnet/src/gpu.rs，binding 顺序保持一致：
//!   0 inp, 1 wgt, 2 scale, 3 bias, 4 ga, 5 gb, 6 out, 7 uniform P
//!
//! 语义（从 kernel 反推）：
//!   out[b][oc][oy][ox] = max((acc·scale[oc] + bias[oc])·ga[oc] + gb[oc], 0)
//!   acc = Σ_{c,tap} inp[b][c][iy][ix] · w[oc][c][tap]
//!   2x 上采样融合：iy = (oy + ky + 1)/2 - 1, ix = (ox + kx + 1)/2 - 1（越界补 0）
//!   权重为量化 int8：wgt[oc][ck*36 + k/4] 的第 (k%4) 个字节，k = c*9 + tap

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[allow(clippy::too_many_arguments)]
fn cpu_conv(
    inp: &[f32],
    wgt: &[u32],
    scale: &[f32],
    bias: &[f32],
    ga: &[f32],
    gb: &[f32],
    cout: usize,
    cin: usize,
    h: usize,
    w: usize,
    words: usize,
    batch: usize,
) -> Vec<f32> {
    let ih = h / 2;
    let iw = w / 2;
    let mut out = vec![0.0f32; batch * cout * h * w];
    for b in 0..batch {
        for oc in 0..cout {
            for oy in 0..h {
                for ox in 0..w {
                    let mut acc = 0.0f32;
                    for c in 0..cin {
                        for tap in 0..9 {
                            let ky = tap / 3;
                            let kx = tap % 3;
                            let iy = (oy + ky + 1) / 2;
                            let ix = (ox + kx + 1) / 2;
                            if iy >= 1 && iy - 1 < ih && ix >= 1 && ix - 1 < iw {
                                let v = inp[((b * cin + c) * ih + (iy - 1)) * iw + (ix - 1)];
                                let k = c * 9 + tap;
                                let wb = (c / 16) * 36 + k / 4;
                                let word = wgt[oc * words + wb];
                                let comp = k % 4;
                                let wv = ((word >> (8 * comp)) & 0xff) as u8 as i8 as f32;
                                acc += v * wv;
                            }
                        }
                    }
                    let s = ((acc * scale[oc] + bias[oc]) * ga[oc] + gb[oc]).max(0.0);
                    out[(b * cout + oc) * h * w + oy * w + ox] = s;
                }
            }
        }
    }
    out
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    // 最小可比尺寸：cin 一个 CH chunk、cout 一个 oc 组（oc_per=32）、h/w 一个 tile。
    let (cin, cout, h, w, batch) = (16usize, 32usize, 16usize, 16usize, 1usize);
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9; // 36

    let mut state = 0xC0FF_EE12_3456_789Au64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    // 量化权重：每个 u32 装 4 个 int8（避开 -128，保证 unpack4x8snorm*127 精确还原）
    let mut next_i8 = || (((next_u32() % 255) as i32) - 127) as i8;
    let wgt: Vec<u32> = (0..cout * words)
        .map(|_| {
            let a = next_i8() as u8 as u32;
            let b = next_i8() as u8 as u32;
            let c = next_i8() as u8 as u32;
            let d = next_i8() as u8 as u32;
            a | (b << 8) | (c << 16) | (d << 24)
        })
        .collect();

    let inp: Vec<f32> = (0..batch * cin * ih * iw)
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let scale: Vec<f32> = (0..cout).map(|i| 0.01 + (i % 5) as f32 * 0.002).collect();
    let bias: Vec<f32> = (0..cout).map(|i| (i % 3) as f32 * 0.1).collect();
    let ga: Vec<f32> = (0..cout).map(|i| 0.5 + (i % 4) as f32 * 0.1).collect();
    let gb: Vec<f32> = (0..cout).map(|i| (i % 2) as f32 * 0.05).collect();

    let expect = cpu_conv(
        &inp, &wgt, &scale, &bias, &ga, &gb, cout, cin, h, w, words, batch,
    );

    let buf_f32 = |data: &[f32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        upload_f32(&dev, b, data).expect("上传");
        b
    };
    let buf_u32 = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        dev.upload(b, &u32_bytes(data)).expect("上传");
        b
    };
    let b_inp = buf_f32(&inp);
    let b_wgt = buf_u32(&wgt);
    let b_scale = buf_f32(&scale);
    let b_bias = buf_f32(&bias);
    let b_ga = buf_f32(&ga);
    let b_gb = buf_f32(&gb);
    let b_out = dev.create_buffer(batch * cout * h * w * 4).expect("分配 out");
    let params: Vec<u32> = vec![
        cout as u32, cin as u32, h as u32, w as u32, words as u32, batch as u32,
    ];
    let b_params = buf_u32(&params);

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
    let pipe = dev.compile(&kernel).expect("编译 CONV_TILED");

    // per_img = (w/tn) * (h/tn) * blocks；本例 = 1
    let groups = [1u32, 1, 1];
    dev.dispatch(
        pipe,
        &[b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params],
        groups,
    )
    .expect("派发");
    dev.sync().expect("同步");

    let got = download_f32(&dev, b_out).expect("回读");
    let mut diff = 0usize;
    let mut max_err = 0.0f32;
    for (g, e) in got.iter().zip(&expect) {
        let err = (g - e).abs();
        if err > 1e-4 {
            diff += 1;
        }
        max_err = max_err.max(err);
    }
    println!(
        "CONV_TILED cin={cin} cout={cout} h={h} w={w} batch={batch}｜输出 {} 个｜不一致 {diff}｜最大误差 {max_err:.3e}",
        got.len()
    );
    if diff > 0 {
        // 打印前几个不一致，便于定位
        let mut shown = 0;
        for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
            if (g - e).abs() > 1e-4 {
                println!("  [{i}] GPU {g:.6} vs CPU {e:.6}");
                shown += 1;
                if shown >= 5 {
                    break;
                }
            }
        }
    }
    assert_eq!(diff, 0, "CONV_TILED 与 CPU 参考不一致");
    println!("验收通过：driftnet 的 CONV_TILED 在 gpulib 上跑出 DIFF = 0");
}
