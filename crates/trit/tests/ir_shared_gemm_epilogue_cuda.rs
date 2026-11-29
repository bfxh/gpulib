//! 通用 IR 生成的 shared GEMM + f32 scale/bias/ReLU epilogue。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::programs::ternary_gemm_shared_epilogue;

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

fn pack_cols(trits: &[i8], cols: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let words = k / 32;
    let mut pos = vec![0u32; cols * words];
    let mut neg = vec![0u32; cols * words];
    for c in 0..cols {
        for w in 0..words {
            let mut p = 0u32;
            let mut n = 0u32;
            for bit in 0..32 {
                let t = trits[c * k + w * 32 + bit];
                if t > 0 {
                    p |= 1u32 << bit;
                } else if t < 0 {
                    n |= 1u32 << bit;
                }
            }
            pos[c * words + w] = p;
            neg[c * words + w] = n;
        }
    }
    (pos, neg)
}

#[test]
fn ir_shared_gemm_epilogue_matches_cpu() {
    let (m, n, k) = (33usize, 27usize, 2048usize);
    let words = k / 32;

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(n * k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let (xpos, xneg) = pack_cols(&x, n, k);
    let scale = vec![0.5f32; m];
    let bias = vec![0.25f32; m];

    let mut expect = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0i32;
            for kk in 0..k {
                acc += w[r * k + kk] as i32 * x[c * k + kk] as i32;
            }
            expect.push((acc as f32 * scale[r] + bias[r]).max(0.0));
        }
    }

    let ptx = ternary_gemm_shared_epilogue("ir_gemm_shared_epi")
        .to_ptx()
        .expect("IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip IR shared epilogue：{e}");
            return;
        }
    };

    let bwp = dev.create_buffer(m * words * 4).expect("wpos");
    let bwn = dev.create_buffer(m * words * 4).expect("wneg");
    let bxp = dev.create_buffer(n * words * 4).expect("xpos");
    let bxn = dev.create_buffer(n * words * 4).expect("xneg");
    let bp = dev.create_buffer(12).expect("params");
    let bs = dev.create_buffer(m * 4).expect("scale");
    let bb = dev.create_buffer(m * 4).expect("bias");
    let by = dev.create_buffer(m * n * 4).expect("y");

    dev.upload(bwp, bytemuck::cast_slice(&wpos)).expect("wpos");
    dev.upload(bwn, bytemuck::cast_slice(&wneg)).expect("wneg");
    dev.upload(bxp, bytemuck::cast_slice(&xpos)).expect("xpos");
    dev.upload(bxn, bytemuck::cast_slice(&xneg)).expect("xneg");
    dev.upload(
        bp,
        bytemuck::cast_slice(&[m as u32, n as u32, words as u32]),
    )
    .expect("params");
    dev.upload(bs, bytemuck::cast_slice(&scale)).expect("scale");
    dev.upload(bb, bytemuck::cast_slice(&bias)).expect("bias");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_gemm_shared_epi".into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 8],
        })
        .expect("compile IR shared epilogue");

    let groups = [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1];
    dev.dispatch(pipe, &[bwp, bwn, bxp, bxn, bp, bs, bb, by], groups)
        .expect("dispatch");
    dev.sync().expect("sync");

    let raw = dev.download(by).expect("download y");
    let got: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got.len(), m * n);
    for r in 0..m {
        for c in 0..n {
            let e = expect[r * n + c];
            let g = got[r * n + c];
            assert!(
                (g - e).abs() <= 1e-4,
                "row {r} col {c}: got {g}, expect {e}"
            );
        }
    }
    println!("IR shared GEMM epilogue OK: {m}×{n}×{k}");

    for b in [bwp, bwn, bxp, bxn, bp, bs, bb, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
