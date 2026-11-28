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
    epilogue: bool,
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

    let mut bufs = vec![bwpos, bwneg, bxpos, bxneg, bp];
    if epilogue {
        let bs = dev.create_buffer(m * 4).expect("scale");
        let bb = dev.create_buffer(m * 4).expect("bias");
        let scale = vec![0.5f32; m];
        let bias = vec![0.25f32; m];
        dev.upload(bs, bytemuck::cast_slice(&scale)).expect("upload scale");
        dev.upload(bb, bytemuck::cast_slice(&bias)).expect("upload bias");
        bufs.push(bs);
        bufs.push(bb);
    }
    bufs.push(by);

    let groups = [(m as u32).div_ceil(8), 1, 1];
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
    let pipe_epi = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(spec.lower_ptx_epilogue("trit_gemv_epi").expect("PTX")),
            entry: "trit_gemv_epi".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 8],
        })
        .expect("compile gemv+epilogue");

    println!("trit GEMV  M×K        i32 µs   epi µs   epi/i32   words/s");
    for m in [256usize, 1024, 4096, 16384] {
        let k = 4096usize;
        let reps = if m >= 4096 { 100 } else { 200 };
        let t = bench(&dev, pipe, m, k, reps, false);
        let te = bench(&dev, pipe_epi, m, k, reps, true);
        let words_per_s = (m * (k / 32)) as f64 / t;
        println!(
            "          {m:5}×{k:<5}  {:>7.3}  {:>7.3}   {:>6.2}×   {:.2} M/s",
            t * 1e6,
            te * 1e6,
            te / t,
            words_per_s / 1e6
        );
    }
}
