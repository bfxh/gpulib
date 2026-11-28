//! GEMM f32 epilogue 的 CPU 对照补充测试，放在 gemm_cuda.rs 同一套 packing helper 下。
//! 这里单独建一个测试文件，避免把 global/shared 的 `check_gemm` 改成泛型。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::gemm::TritGemmSpec;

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

fn check_gemm_epilogue(spec: TritGemmSpec, ptx: String, entry: &str) {
    let m = spec.m;
    let n = spec.n;
    let k = spec.k;
    let words = spec.words();

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(n * k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let (xpos, xneg) = pack_cols(&x, n, k);

    let scale: Vec<f32> = (0..m).map(|r| 0.5 + r as f32 * 0.01).collect();
    let bias: Vec<f32> = (0..m).map(|r| r as f32 * 0.1 - 0.3).collect();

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

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip gemm epilogue：{e}");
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

    dev.upload(bwp, bytemuck::cast_slice(&wpos)).expect("upload wpos");
    dev.upload(bwn, bytemuck::cast_slice(&wneg)).expect("upload wneg");
    dev.upload(bxp, bytemuck::cast_slice(&xpos)).expect("upload xpos");
    dev.upload(bxn, bytemuck::cast_slice(&xneg)).expect("upload xneg");
    dev.upload(bp, bytemuck::cast_slice(&spec.params()))
        .expect("upload params");
    dev.upload(bs, bytemuck::cast_slice(&scale)).expect("upload scale");
    dev.upload(bb, bytemuck::cast_slice(&bias)).expect("upload bias");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: entry.into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 8],
        })
        .expect("compile gemm epilogue");

    dev.dispatch(pipe, &[bwp, bwn, bxp, bxn, bp, bs, bb, by], spec.groups())
        .expect("dispatch gemm epilogue");
    dev.sync().expect("sync gemm epilogue");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(by).expect("download y")).to_vec();
    assert_eq!(got.len(), m * n);
    for i in 0..got.len() {
        let tol = 1e-3f32.max(expect[i].abs() * 1e-5);
        assert!(
            (got[i] - expect[i]).abs() <= tol,
            "i={i}: got {}, expected {} (tol {tol})",
            got[i],
            expect[i]
        );
    }
    println!("trit gemm epilogue OK: {entry} {m}×{n}×{k}");

    for b in [bwp, bwn, bxp, bxn, bp, bs, bb, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
}

#[test]
fn gemm_epilogue_matches_cpu_reference() {
    let spec = TritGemmSpec { m: 33, n: 27, k: 128 };
    check_gemm_epilogue(
        spec,
        spec.lower_ptx_epilogue("trit_gemm_epilogue").expect("PTX"),
        "trit_gemm_epilogue",
    );
}

#[test]
fn gemm_shared_epilogue_matches_cpu_reference() {
    let spec = TritGemmSpec { m: 33, n: 27, k: 2048 };
    check_gemm_epilogue(
        spec,
        spec.lower_ptx_shared_epilogue("trit_gemm_shared_epilogue")
            .expect("PTX"),
        "trit_gemm_shared_epilogue",
    );
}
