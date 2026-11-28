//! 三值 GEMM CUDA PTX 与 CPU 参考对照。没有 CUDA 时明确跳过。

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

fn check_gemm(spec: TritGemmSpec, ptx: String, entry: &str) {
    let m = spec.m;
    let n = spec.n;
    let k = spec.k;
    let words = spec.words();

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(n * k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let (xpos, xneg) = pack_cols(&x, n, k);

    let mut expect = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0i32;
            for kk in 0..k {
                acc += w[r * k + kk] as i32 * x[c * k + kk] as i32;
            }
            expect.push(acc);
        }
    }

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip gemm：{e}");
            return;
        }
    };

    let bwp = dev.create_buffer(m * words * 4).expect("wpos");
    let bwn = dev.create_buffer(m * words * 4).expect("wneg");
    let bxp = dev.create_buffer(n * words * 4).expect("xpos");
    let bxn = dev.create_buffer(n * words * 4).expect("xneg");
    let bp = dev.create_buffer(12).expect("params");
    let by = dev.create_buffer(m * n * 4).expect("y");

    dev.upload(bwp, bytemuck::cast_slice(&wpos)).expect("upload wpos");
    dev.upload(bwn, bytemuck::cast_slice(&wneg)).expect("upload wneg");
    dev.upload(bxp, bytemuck::cast_slice(&xpos)).expect("upload xpos");
    dev.upload(bxn, bytemuck::cast_slice(&xneg)).expect("upload xneg");
    dev.upload(bp, bytemuck::cast_slice(&spec.params()))
        .expect("upload params");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: entry.into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile gemm");

    dev.dispatch(pipe, &[bwp, bwn, bxp, bxn, bp, by], spec.groups())
        .expect("dispatch gemm");
    dev.sync().expect("sync gemm");

    let raw = dev.download(by).expect("download y");
    let got: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got.len(), m * n);
    for r in 0..m {
        for c in 0..n {
            assert_eq!(got[r * n + c], expect[r * n + c], "row {r} col {c}");
        }
    }
    println!("trit gemm OK: {entry} {m}×{n}×{k}");

    for b in [bwp, bwn, bxp, bxn, bp, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
}

#[test]
fn gemm_global_matches_cpu_reference() {
    let spec = TritGemmSpec { m: 33, n: 27, k: 128 };
    check_gemm(
        spec,
        spec.lower_ptx("trit_gemm").expect("PTX"),
        "trit_gemm",
    );
}

#[test]
fn gemm_shared_matches_cpu_reference() {
    let spec = TritGemmSpec { m: 33, n: 27, k: 2048 };
    check_gemm(
        spec,
        spec.lower_ptx_shared("trit_gemm_shared").expect("PTX"),
        "trit_gemm_shared",
    );
}
