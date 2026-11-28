//! 三值 GEMV CUDA PTX 与 CPU 参考对照。没有 CUDA 时明确跳过。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::gemv::TritGemvSpec;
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

/// 行主序 `[m][k]` 的 trit 矩阵，按每 32 个 trit 一个 word 打包成 pos/neg。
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
fn gemv_matches_cpu_reference() {
    let m = 67;
    let k = 4096;
    let spec = TritGemvSpec { m, k };
    let words = spec.words();

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let xt = TritTensor::from_trits(&x).expect("打包 x");

    let expect: Vec<i32> = (0..m)
        .map(|r| {
            let mut acc = 0i32;
            for c in 0..k {
                acc += w[r * k + c] as i32 * x[c] as i32;
            }
            acc
        })
        .collect();

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip gemv：{e}");
            return;
        }
    };

    let bwpos = dev.create_buffer(m * words * 4).expect("wpos");
    let bwneg = dev.create_buffer(m * words * 4).expect("wneg");
    let bxpos = dev.create_buffer(words * 4).expect("xpos");
    let bxneg = dev.create_buffer(words * 4).expect("xneg");
    let bparams = dev.create_buffer(8).expect("params");
    let by = dev.create_buffer(m * 4).expect("y");

    dev.upload(bwpos, bytemuck::cast_slice(&wpos)).expect("upload wpos");
    dev.upload(bwneg, bytemuck::cast_slice(&wneg)).expect("upload wneg");
    dev.upload(bxpos, bytemuck::cast_slice(&xt.pos)).expect("upload xpos");
    dev.upload(bxneg, bytemuck::cast_slice(&xt.neg)).expect("upload xneg");
    dev.upload(bparams, bytemuck::cast_slice(&spec.params()))
        .expect("upload params");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(spec.lower_ptx("trit_gemv").expect("PTX")),
            entry: "trit_gemv".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile gemv");

    dev.dispatch(
        pipe,
        &[bwpos, bwneg, bxpos, bxneg, bparams, by],
        spec.groups(),
    )
    .expect("dispatch gemv");
    dev.sync().expect("sync gemv");

    let raw = dev.download(by).expect("download y");
    let got: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got.len(), m);
    for r in 0..m {
        assert_eq!(got[r], expect[r], "row {r}");
    }
    println!("trit gemv OK: {m}×{k}");

    for b in [bwpos, bwneg, bxpos, bxneg, bparams, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
