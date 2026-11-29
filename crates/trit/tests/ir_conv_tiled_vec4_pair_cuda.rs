//! IR + shared tile + pair 的 2x 上采样 3×3 conv：8 oc/block，条带跨两个 oc 复用。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::conv::Conv2xFusedSpec;
use gpulib_trit::programs::conv2x_tiled_vec4_pair;

#[test]
fn ir_conv2x_pair_matches_cpu() {
    let spec = Conv2xFusedSpec {
        cout: 16,
        cin: 4,
        h: 16,
        w: 16,
    };
    let (cout, cin, h, w) = (spec.cout, spec.cin, spec.h, spec.w);
    let ih = h / 2;
    let iw = w / 2;
    let words = spec.words();

    let mut seed = 0xc2b2_ae35u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let input: Vec<f32> = (0..cin * ih * iw)
        .map(|i| (i as f32 * 0.29).sin() + 0.2)
        .collect();
    let weights: Vec<i8> = (0..cout * cin * 9)
        .map(|_| match (next() >> 33) % 3 {
            0 => 1,
            1 => -1,
            _ => 0,
        })
        .collect();
    let scale: Vec<f32> = (0..cout).map(|c| 0.35 + c as f32 * 0.05).collect();
    let bias: Vec<f32> = (0..cout).map(|c| 0.1 - c as f32 * 0.02).collect();
    let ga: Vec<f32> = (0..cout).map(|c| 1.0 + c as f32 * 0.1).collect();
    let gb: Vec<f32> = (0..cout).map(|c| -0.1 + c as f32 * 0.05).collect();

    let mut wpos = vec![0u32; cout * words];
    for oc in 0..cout {
        for word in 0..words {
            let mut v = 0u32;
            for byte in 0..4 {
                let k = word * 4 + byte;
                let t = weights[oc * cin * 9 + k] as i32 & 0xff;
                v |= (t as u32) << (byte * 8);
            }
            wpos[oc * words + word] = v;
        }
    }

    let mut expect = vec![0f32; cout * h * w];
    for oc in 0..cout {
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = 0f32;
                for c in 0..cin {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let iy = ((oy + ky + 1) / 2) as isize - 1;
                            let ix = ((ox + kx + 1) / 2) as isize - 1;
                            if iy < 0 || iy >= ih as isize || ix < 0 || ix >= iw as isize {
                                continue;
                            }
                            let iv = input[c * ih * iw + iy as usize * iw + ix as usize];
                            let wt = weights[oc * cin * 9 + c * 9 + ky * 3 + kx] as f32;
                            acc += iv * wt;
                        }
                    }
                }
                let v = (acc * scale[oc] + bias[oc]) * ga[oc] + gb[oc];
                expect[oc * h * w + oy * w + ox] = v.max(0.0);
            }
        }
    }

    let ptx = conv2x_tiled_vec4_pair("ir_conv2x_pair", spec)
        .to_ptx()
        .expect("IR -> PTX");
    assert!(
        ptx.matches("st.global.v4.f32").count() >= 2,
        "pair 应有两条 v4 store"
    );
    assert!(
        ptx.matches("ld.shared.v2.f32").count() >= 2,
        "pair 应有两条 v2 shared load"
    );

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip IR pair conv：{e}");
            return;
        }
    };

    let bin = dev.create_buffer(input.len() * 4).expect("inp");
    let bw = dev.create_buffer(wpos.len() * 4).expect("wgt");
    let bs = dev.create_buffer(cout * 4).expect("scale");
    let bb = dev.create_buffer(cout * 4).expect("bias");
    let bga = dev.create_buffer(cout * 4).expect("ga");
    let bgb = dev.create_buffer(cout * 4).expect("gb");
    let bo = dev.create_buffer(cout * h * w * 4).expect("out");

    dev.upload(bin, bytemuck::cast_slice(&input)).expect("inp");
    dev.upload(bw, bytemuck::cast_slice(&wpos)).expect("wgt");
    dev.upload(bs, bytemuck::cast_slice(&scale)).expect("scale");
    dev.upload(bb, bytemuck::cast_slice(&bias)).expect("bias");
    dev.upload(bga, bytemuck::cast_slice(&ga)).expect("ga");
    dev.upload(bgb, bytemuck::cast_slice(&gb)).expect("gb");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_conv2x_pair".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 7],
        })
        .expect("compile IR pair conv");

    dev.dispatch(
        pipe,
        &[bin, bw, bs, bb, bga, bgb, bo],
        [1, 1, (cout / 8) as u32],
    )
    .expect("dispatch");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    assert_eq!(got.len(), cout * h * w);
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-4, "index {i}: got {g}, expect {e}");
    }
    println!("IR pair conv OK: {cout}×{cin}×{h}×{w}");

    for b in [bin, bw, bs, bb, bga, bgb, bo] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
