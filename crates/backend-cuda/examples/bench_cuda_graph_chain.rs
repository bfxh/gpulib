//! CUDA Graph 在“真实多 kernel 链”上的交叉点。
//!
//! 暂时没有 PTX 版 conv_tiled；这里用 vector_add 链代表 elementwise / 小算子链：
//! - 小 n + 多节点：host launch 占主导，Graph 应该赢；
//! - 大 n + 少节点：kernel 执行占主导，Graph 收益应该接近 1×。
//!
//! 每个 case 都做 captured graph replay，和逐次 dispatch 对照。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource, Stream};
use gpulib_cuda::CudaDevice;
use std::time::Instant;

const PTX: &str = include_str!("../../../kernels/vector_add.ptx");

fn bench<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn run_case(dev: &CudaDevice, pipe: gpulib_core::PipelineId, n: usize, kernels: usize) {
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();

    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bc = dev.create_buffer(n * 4).expect("分配 c");
    let bn = dev.create_buffer(4).expect("分配 n");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("上传 a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("上传 b");
    dev.upload(bn, &(n as u32).to_le_bytes()).expect("上传 n");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    let stream = dev.create_cuda_stream().expect("创建 stream");

    let direct = bench(
        || {
            for _ in 0..kernels {
                stream
                    .dispatch(pipe, &[ba, bb, bc, bn], groups)
                    .expect("direct dispatch");
            }
            stream.sync().expect("direct sync");
        },
        5,
    );

    let graph = stream
        .capture(|| {
            for _ in 0..kernels {
                stream.dispatch(pipe, &[ba, bb, bc, bn], groups)?;
            }
            Ok(())
        })
        .expect("capture chain");

    let graph_time = bench(
        || {
            graph.replay(&stream).expect("graph replay");
            stream.sync().expect("graph sync");
        },
        5,
    );

    let speedup = direct / graph_time;
    println!(
        "n={n:>8}, kernels={kernels:>3}: direct={:>7.3} ms, graph={:>7.3} ms, speedup={speedup:>5.2}×, \
         {}",
        direct * 1e3,
        graph_time * 1e3,
        if speedup >= 1.2 { "Graph 有收益" } else { "执行占主导" }
    );

    dev.destroy_buffer(ba).expect("释放 a");
    dev.destroy_buffer(bb).expect("释放 b");
    dev.destroy_buffer(bc).expect("释放 c");
    dev.destroy_buffer(bn).expect("释放 n");
}

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip CUDA graph chain：{e}");
            return;
        }
    };
    if !dev.caps().graph {
        eprintln!("skip CUDA graph chain：驱动没有 graph 符号");
        return;
    }

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(PTX.to_string()),
            entry: "vector_add".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 vector_add");

    println!("CUDA Graph 多 kernel 链（vector_add，workgroup=256）");
    run_case(&dev, pipe, 4_096, 128);
    run_case(&dev, pipe, 65_536, 32);
    run_case(&dev, pipe, 1_048_576, 8);
}
