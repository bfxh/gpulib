//! CUDA Graph 对照：1000 个微小内核，逐次 launch vs 一次 capture/replay。
//!
//! 这不是通用性能结论；它只说明“固定 buffer + 固定 grid”的重复提交，Graph 能否
//! 把 host 端的 launch 成本压下去。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource, Stream};
use gpulib_cuda::CudaDevice;
use std::time::Instant;

const SPIN_PTX: &str = include_str!("../../../kernels/spin.ptx");

fn bench<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    // 预热一次，避免第一次 replay 的冷路径。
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
            eprintln!("skip CUDA graph bench：{e}");
            return;
        }
    };
    if !dev.caps().graph {
        eprintln!("skip CUDA graph bench：驱动没有 graph 符号");
        return;
    }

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

    let stream = dev.create_cuda_stream().expect("创建 stream");
    for _ in 0..20 {
        stream
            .dispatch(pipe, &[out, iters], [1, 1, 1])
            .expect("预热 dispatch");
    }
    stream.sync().expect("预热 sync");

    const N: usize = 1000;

    let direct = bench(
        || {
            for _ in 0..N {
                stream
                    .dispatch(pipe, &[out, iters], [1, 1, 1])
                    .expect("direct dispatch");
            }
            stream.sync().expect("direct sync");
        },
        5,
    );

    let graph_n = stream
        .capture(|| {
            for _ in 0..N {
                stream.dispatch(pipe, &[out, iters], [1, 1, 1])?;
            }
            Ok(())
        })
        .expect("capture N 个 spin");

    let graph_time = bench(
        || {
            graph_n.replay(&stream).expect("graph replay");
            stream.sync().expect("graph sync");
        },
        5,
    );

    let graph_one = stream
        .capture(|| stream.dispatch(pipe, &[out, iters], [1, 1, 1]))
        .expect("capture 1 个 spin");
    let one_time = bench(
        || {
            graph_one.replay(&stream).expect("graph one replay");
            stream.sync().expect("graph one sync");
        },
        20,
    );

    println!("CUDA Graph：{N} 个 1-block/1-thread spin，iters=1");
    println!(
        "  逐次 launch：{:>8.3} ms（{:.2} µs/launch）",
        direct * 1e3,
        direct * 1e6 / N as f64
    );
    println!(
        "  一次 graph replay：{:>8.3} ms（{:.2} µs/kernel）",
        graph_time * 1e3,
        graph_time * 1e6 / N as f64
    );
    println!(
        "  单 kernel graph replay：{:>8.3} ms（{:.2} µs/replay）",
        one_time * 1e3,
        one_time * 1e6
    );
    println!("  speedup：{:.2}×", direct / graph_time);
}
