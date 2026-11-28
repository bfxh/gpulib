//! 三值 GEMV PTX 的 launch 吞吐。kernel 的 m/words 走 params buffer，
//! 同一个 pipeline 可跑不同 shape。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::gemv::TritGemvSpec;
use std::time::Instant;

fn bench(
    dev: &CudaDevice,
    pipe: gpulib_core::PipelineId,
    m: usize,
    k: usize,
    reps: usize,
) -> f64 {
    let words = k / 32;
    let bwpos = dev.create_buffer(m * words * 4).expect("wpos");
    let bwneg = dev.create_buffer(m * words * 4).expect("wneg");
    let bxpos = dev.create_buffer(words * 4).expect("xpos");
    let bxneg = dev.create_buffer(words * 4).expect("xneg");
    let bp = dev.create_buffer(8).expect("params");
    let by = dev.create_buffer(m * 4).expect("y");

    let wpos = vec![0xAAAA_AAAAu32; m * words];
    let wneg = vec![0x5555_5555u32; m * words];
    let xpos = vec![0x0F0F_0F0Fu32; words];
    let xneg = vec![0x00FF_00FFu32; words];
    dev.upload(bwpos, bytemuck::cast_slice(&wpos)).expect("upload wpos");
    dev.upload(bwneg, bytemuck::cast_slice(&wneg)).expect("upload wneg");
    dev.upload(bxpos, bytemuck::cast_slice(&xpos)).expect("upload xpos");
    dev.upload(bxneg, bytemuck::cast_slice(&xneg)).expect("upload xneg");
    dev.upload(bp, bytemuck::cast_slice(&[m as u32, words as u32]))
        .expect("upload params");

    let groups = [(m as u32).div_ceil(8), 1, 1];
    let bufs = [bwpos, bwneg, bxpos, bxneg, bp, by];
    dev.dispatch(pipe, &bufs, groups).expect("warmup");
    dev.sync().expect("warmup sync");

    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..reps {
            dev.dispatch(pipe, &bufs, groups).expect("dispatch");
        }
        dev.sync().expect("sync");
        best = best.min(start.elapsed().as_secs_f64() / reps as f64);
    }

    for b in bufs {
        dev.destroy_buffer(b).expect("destroy");
    }
    best
}

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip gemv bench：{e}");
            return;
        }
    };

    // 只用于拿一个合法 PTX；实际 shape 由 params buffer 决定。
    let spec = TritGemvSpec { m: 1, k: 4096 };
    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(spec.lower_ptx("trit_gemv").expect("PTX")),
            entry: "trit_gemv".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile gemv");

    println!("trit GEMV  M×K        µs/launch   words/s");
    for m in [256usize, 1024, 4096, 16384] {
        let k = 4096usize;
        let t = bench(&dev, pipe, m, k, 100);
        let words_per_s = (m * (k / 32)) as f64 / t;
        println!(
            "          {m:5}×{k:<5}  {:>8.3} µs   {:.2} M/s",
            t * 1e6,
            words_per_s / 1e6
        );
    }
}
