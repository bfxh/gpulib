//! CUDA 后端双 stream 重叠基准：两个 CUDA stream 各跑一个 1 线程 spin 内核。
//! 这是 backend 自测，不是 Vulkan 对照；用来确认 `CudaStream` 真的能并发。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use std::time::Instant;

const SPIN_PTX: &str = include_str!("../../../kernels/spin.ptx");

fn bench(mut f: impl FnMut(), iters: usize) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip CUDA overlap：{e}");
            return;
        }
    };
    println!("设备：{}", dev.caps().device_name);

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(SPIN_PTX.to_string()),
            entry: "spin".to_string(),
            workgroup: [1, 1, 1],
            bindings: vec![BindingKind::Storage, BindingKind::Uniform],
        })
        .expect("编译 spin");

    let make = || {
        let out = dev.create_buffer(4).expect("分配 out");
        let iters = dev.create_buffer(4).expect("分配 iters");
        dev.upload(iters, &(1u32).to_le_bytes()).expect("上传 iters");
        (out, iters)
    };
    let (out0, it0) = make();
    let (out1, it1) = make();
    let s0 = dev.create_stream().expect("stream 0");
    let s1 = dev.create_stream().expect("stream 1");

    let spin_iters = 50_000_000u32;
    for &(out, it) in &[(out0, it0), (out1, it1)] {
        dev.upload(it, &spin_iters.to_le_bytes()).expect("上传 iters");
        s0.dispatch(pipe, &[out, it], [1, 1, 1]).expect("预热");
        let e = s0.submit().expect("预热 submit");
        s0.wait(e).expect("预热 wait");
    }

    let serial = bench(
        || {
            for &(out, it) in &[(out0, it0), (out1, it1)] {
                s0.dispatch(pipe, &[out, it], [1, 1, 1]).expect("serial dispatch");
                let e = s0.submit().expect("serial submit");
                s0.wait(e).expect("serial wait");
            }
        },
        5,
    );

    let parallel = bench(
        || {
            s0.dispatch(pipe, &[out0, it0], [1, 1, 1])
                .expect("parallel dispatch 0");
            s1.dispatch(pipe, &[out1, it1], [1, 1, 1])
                .expect("parallel dispatch 1");
            let e0 = s0.submit().expect("parallel submit 0");
            let e1 = s1.submit().expect("parallel submit 1");
            s0.wait(e0).expect("parallel wait 0");
            s1.wait(e1).expect("parallel wait 1");
        },
        5,
    );

    let speedup = serial / parallel;
    println!("CUDA 双 stream：spin × 2，iters={spin_iters}");
    println!("  串行：{:>8.3} ms", serial * 1e3);
    println!("  并行：{:>8.3} ms", parallel * 1e3);
    println!("  speedup：{:>5.2}×", speedup);
    if speedup >= 1.5 {
        println!("  结论：CUDA backend 双 stream 真实并发。");
    } else {
        println!("  结论：没有达到 1.5×，需要查 CUDA stream/上下文。");
    }

    dev.destroy_buffer(out0).expect("释放 out0");
    dev.destroy_buffer(it0).expect("释放 it0");
    dev.destroy_buffer(out1).expect("释放 out1");
    dev.destroy_buffer(it1).expect("释放 it1");
}
