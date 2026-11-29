//! 对比手写 shared GEMM 与通用 IR 生成的 shared GEMM。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::gemm::TritGemmSpec;
use gpulib_trit::programs::ternary_gemm_shared;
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
    dev.upload(bwp, bytemuck::cast_slice(&wpos)).expect("wpos");
    dev.upload(bwn, bytemuck::cast_slice(&wneg)).expect("wneg");
    dev.upload(bxp, bytemuck::cast_slice(&xpos)).expect("xpos");
    dev.upload(bxn, bytemuck::cast_slice(&xneg)).expect("xneg");
    dev.upload(
        bp,
        bytemuck::cast_slice(&[m as u32, n as u32, words as u32]),
    )
    .expect("params");

    let bufs = [bwp, bwn, bxp, bxn, bp, by];
    let groups = [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1];
    dev.dispatch(pipe, &bufs, groups).expect("warmup");
    dev.sync().expect("warmup sync");

    let reps = std::env::var("GPULIB_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(if m >= 1024 { 20 } else { 50 });
    let rounds = std::env::var("GPULIB_BENCH_ROUNDS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3);
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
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
            eprintln!("skip IR shared GEMM bench：{e}");
            return;
        }
    };

    let spec = TritGemmSpec {
        m: 1,
        n: 1,
        k: 4096,
    };
    let hand = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(spec.lower_ptx_shared("trit_gemm_shared").expect("PTX")),
            entry: "trit_gemm_shared".into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile hand shared");
    let ir = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(
                ternary_gemm_shared("ir_gemm_shared")
                    .to_ptx()
                    .expect("IR PTX"),
            ),
            entry: "ir_gemm_shared".into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile IR shared");

    println!("shared GEMM  M×N×K        hand(ms)   IR(ms)   hand/IR");
    let shapes = match std::env::var("GPULIB_BENCH_SHAPE").as_deref() {
        Ok("256") => vec![(256usize, 256usize)],
        Ok("512") => vec![(512usize, 512usize)],
        _ => vec![(256usize, 256usize), (512, 512), (1024, 1024)],
    };
    for (m, n) in shapes {
        let k = 4096usize;
        let th = bench(&dev, hand, m, n, k);
        let ti = bench(&dev, ir, m, n, k);
        println!(
            "             {m:4}×{n:<4}×{k:<4}  {:>7.3}  {:>7.3}   {:>10.2}×",
            th * 1e3,
            ti * 1e3,
            th / ti
        );
    }
}
