//! CUDA 后端启动延迟微基准：1 block / 1 thread，spin 内核只跑 1 次。
//!
//! 这不是“性能上限”，只用来判断当前 Windows/WDDM + CUDA driver 路径下，
//! `cuLaunchKernel` 的提交开销大概是多少。两组读数：
//! - 连续提交 `N` 次，最后只 sync 一次：接近纯提交吞吐；
//! - 每次 dispatch 后立即 sync：包含一次完整的 host→device 往返。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use std::time::Instant;

const SPIN_PTX: &str = include_str!("../../../kernels/spin.ptx");

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip CUDA launch latency：{e}");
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

    let out = dev.create_buffer(4).expect("分配 out");
    let iters = dev.create_buffer(4).expect("分配 iters");
    dev.upload(iters, &(1u32).to_le_bytes())
        .expect("上传 iters");

    // 预热：第一次 launch 会包含 module/context 的冷路径。
    for _ in 0..20 {
        dev.dispatch(pipe, &[out, iters], [1, 1, 1])
            .expect("预热 dispatch");
    }
    dev.sync().expect("预热 sync");

    const N: usize = 1000;
    let start = Instant::now();
    for _ in 0..N {
        dev.dispatch(pipe, &[out, iters], [1, 1, 1])
            .expect("batch dispatch");
    }
    let enqueue = start.elapsed();
    dev.sync().expect("batch sync");
    let batch_total = start.elapsed();

    const ROUND_TRIPS: usize = 200;
    let start = Instant::now();
    for _ in 0..ROUND_TRIPS {
        dev.dispatch(pipe, &[out, iters], [1, 1, 1])
            .expect("round-trip dispatch");
        dev.sync().expect("round-trip sync");
    }
    let round_trip = start.elapsed();

    println!("CUDA 启动延迟（1 block / 1 thread / spin iters=1）");
    println!(
        "  连续提交 {N} 次：入队 {:>8.2} µs/次，sync 后总 {:>8.2} µs/次",
        enqueue.as_secs_f64() * 1e6 / N as f64,
        batch_total.as_secs_f64() * 1e6 / N as f64
    );
    println!(
        "  提交+同步 {} 次：{:>8.2} µs/次",
        ROUND_TRIPS,
        round_trip.as_secs_f64() * 1e6 / ROUND_TRIPS as f64
    );
}
