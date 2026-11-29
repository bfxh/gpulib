//! 用通用 IR 生成 warp-per-row 三值 GEMV，与 CPU 参考对照。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::programs::ternary_gemv;
use gpulib_trit::programs::ternary_gemv_epilogue;
use gpulib_trit::TritTensor;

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

fn pack_rows(trits: &[i8], rows: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let words = k / 32;
    let mut pos = vec![0u32; rows * words];
    let mut neg = vec![0u32; rows * words];
    for r in 0..rows {
        for w in 0..words {
            let mut p = 0u32;
            let mut n = 0u32;
            for bit in 0..32 {
                let t = trits[r * k + w * 32 + bit];
                if t > 0 {
                    p |= 1u32 << bit;
                } else if t < 0 {
                    n |= 1u32 << bit;
                }
            }
            pos[r * words + w] = p;
            neg[r * words + w] = n;
        }
    }
    (pos, neg)
}

#[test]
fn ir_gemv_matches_cpu() {
    let (m, k) = (67usize, 4096usize);
    let words = k / 32;

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let xt = TritTensor::from_trits(&x).expect("pack x");

    let expect: Vec<i32> = (0..m)
        .map(|r| {
            let mut acc = 0i32;
            for c in 0..k {
                acc += w[r * k + c] as i32 * x[c] as i32;
            }
            acc
        })
        .collect();

    let ptx = ternary_gemv("ir_gemv").to_ptx().expect("IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip IR GEMV：{e}");
            return;
        }
    };

    let bwpos = dev.create_buffer(m * words * 4).expect("wpos");
    let bwneg = dev.create_buffer(m * words * 4).expect("wneg");
    let bxpos = dev.create_buffer(words * 4).expect("xpos");
    let bxneg = dev.create_buffer(words * 4).expect("xneg");
    let bp = dev.create_buffer(8).expect("params");
    let by = dev.create_buffer(m * 4).expect("y");

    dev.upload(bwpos, bytemuck::cast_slice(&wpos))
        .expect("wpos");
    dev.upload(bwneg, bytemuck::cast_slice(&wneg))
        .expect("wneg");
    dev.upload(bxpos, bytemuck::cast_slice(&xt.pos))
        .expect("xpos");
    dev.upload(bxneg, bytemuck::cast_slice(&xt.neg))
        .expect("xneg");
    dev.upload(bp, bytemuck::cast_slice(&[m as u32, words as u32]))
        .expect("params");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_gemv".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile IR GEMV");

    let groups = [(m as u32).div_ceil(8), 1, 1];
    dev.dispatch(pipe, &[bwpos, bwneg, bxpos, bxneg, bp, by], groups)
        .expect("dispatch IR GEMV");
    dev.sync().expect("sync");

    let got: Vec<i32> = bytemuck::cast_slice(&dev.download(by).expect("download y")).to_vec();
    assert_eq!(got.len(), m);
    for r in 0..m {
        assert_eq!(got[r], expect[r], "row {r}");
    }
    println!("IR GEMV OK: {m}×{k}");

    for b in [bwpos, bwneg, bxpos, bxneg, bp, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
}

#[test]
fn ir_gemv_epilogue_matches_cpu() {
    let (m, k) = (67usize, 4096usize);
    let words = k / 32;

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let xt = TritTensor::from_trits(&x).expect("pack x");

    let scale: Vec<f32> = (0..m).map(|r| 0.5 + r as f32 * 0.01).collect();
    let bias: Vec<f32> = (0..m).map(|r| r as f32 * 0.1 - 1.0).collect();

    let expect: Vec<f32> = (0..m)
        .map(|r| {
            let mut acc = 0i32;
            for c in 0..k {
                acc += w[r * k + c] as i32 * x[c] as i32;
            }
            (acc as f32 * scale[r] + bias[r]).max(0.0)
        })
        .collect();

    let ptx = ternary_gemv_epilogue("ir_gemv_epi")
        .to_ptx()
        .expect("IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip IR GEMV epilogue：{e}");
            return;
        }
    };

    let bwpos = dev.create_buffer(m * words * 4).expect("wpos");
    let bwneg = dev.create_buffer(m * words * 4).expect("wneg");
    let bxpos = dev.create_buffer(words * 4).expect("xpos");
    let bxneg = dev.create_buffer(words * 4).expect("xneg");
    let bp = dev.create_buffer(8).expect("params");
    let bs = dev.create_buffer(m * 4).expect("scale");
    let bb = dev.create_buffer(m * 4).expect("bias");
    let by = dev.create_buffer(m * 4).expect("y");

    dev.upload(bwpos, bytemuck::cast_slice(&wpos))
        .expect("wpos");
    dev.upload(bwneg, bytemuck::cast_slice(&wneg))
        .expect("wneg");
    dev.upload(bxpos, bytemuck::cast_slice(&xt.pos))
        .expect("xpos");
    dev.upload(bxneg, bytemuck::cast_slice(&xt.neg))
        .expect("xneg");
    dev.upload(bp, bytemuck::cast_slice(&[m as u32, words as u32]))
        .expect("params");
    dev.upload(bs, bytemuck::cast_slice(&scale)).expect("scale");
    dev.upload(bb, bytemuck::cast_slice(&bias)).expect("bias");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_gemv_epi".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 8],
        })
        .expect("compile IR GEMV epilogue");

    let groups = [(m as u32).div_ceil(8), 1, 1];
    dev.dispatch(pipe, &[bwpos, bwneg, bxpos, bxneg, bp, bs, bb, by], groups)
        .expect("dispatch IR GEMV epilogue");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(by).expect("download y")).to_vec();
    assert_eq!(got.len(), m);
    for r in 0..m {
        let tol = 1e-3f32.max(expect[r].abs() * 1e-5);
        assert!(
            (got[r] - expect[r]).abs() <= tol,
            "row {r}: got {}, expected {} (tol {tol})",
            got[r],
            expect[r]
        );
    }
    println!("IR GEMV epilogue OK: {m}×{k}");

    for b in [bwpos, bwneg, bxpos, bxneg, bp, bs, bb, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
