//! 三值 GEMM PTX 的 16×16 block、线程一输出基准。
//! m/n/words 走 params buffer，同一个 pipeline 可跑不同 shape。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::gemm::TritGemmSpec;
use std::time::Instant;

fn bench(dev: &CudaDevice, pipe: gpulib_core::PipelineId, m: usize, n: usize, k: usize) -> f64 {
    let words = k / 32;
    let bwp = dev.create_buffer(m * words * 4).expect("wpos");
    let bwn = dev.create_buffer(m * words * 4).expect("wneg");
    let bxp = dev.create_buffer(n * words * 4).expect("xpos");
    let bxn = dev.create_buffer(n * words * 4).expect("xneg");
    let bp = dev.create_buffer(12).expect("params");
    let by = dev.create_buffer(m * n * 4).expect("y");

    let wpos = vec![0xAAAA_AAAAu32; m * words];
    let wneg = vec![0x5555_5555u32; m * words];
    let xpos = vec![0x0F0F_0F0Fu32; n * words];
    let xneg = vec![0x00FF_00FFu32; n * words];
    dev.upload(bwp, bytemuck::cast_slice(&wpos)).expect("upload wpos");
    dev.upload(bwn, bytemuck::cast_slice(&wneg)).expect("upload wneg");
    dev.upload(bxp, bytemuck::cast_slice(&xpos)).expect("upload xpos");
    dev.upload(bxn, bytemuck::cast_slice(&xneg)).expect("upload xneg");
    dev.upload(bp, bytemuck::cast_slice(&[m as u32, n as u32, words as u32]))
        .expect("upload params");

    let groups = [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1];
    let bufs = [bwp, bwn, bxp, bxn, bp, by];
    dev.dispatch(pipe, &bufs, groups).expect("warmup");
    dev.sync().expect("warmup sync");

    let reps = if m >= 1024 { 20 } else { 50 };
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
            eprintln!("skip gemm bench：{e}");
            return;
        }
    };

    // 只用于拿一个合法 PTX；实际 shape 由 params buffer 决定。
    let spec = TritGemmSpec { m: 1, n: 1, k: 4096 };
    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(spec.lower_ptx("trit_gemm").expect("PTX")),
            entry: "trit_gemm".into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile gemm");

    println!("trit GEMM  M×N×K          ms/launch   GMAC/s");
    for (m, n) in [(256usize, 256usize), (512, 512), (1024, 1024)] {
        let k = 4096usize;
        let t = bench(&dev, pipe, m, n, k);
        let gmacs = (m as f64 * n as f64 * k as f64) / t / 1e9;
        println!(
            "           {m:4}×{n:<4}×{k:<4}  {:>8.3} ms   {:>7.1}",
            t * 1e3, gmacs
        );
    }
}
