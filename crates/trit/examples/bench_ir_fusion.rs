//! 用 Trit 融合 IR 生成的 add3 PTX，对照两次 vector_add 和 CUDA Graph。
//!
//! 这条基准证明 lowering 产物不是“只能过测试的字符串”：它直接进 CUDA 后端，
//! 和手写 add3 跑同一套 direct/graph/fused 对照。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource, PipelineId, Stream};
use gpulib_cuda::CudaDevice;
use gpulib_trit::fusion::ElementwiseExpr;
use std::time::Instant;

const ADD_PTX: &str = include_str!("../../../kernels/vector_add.ptx");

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

fn run_case(dev: &CudaDevice, add: PipelineId, ir_fused: PipelineId, n: usize) {
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
    let c: Vec<f32> = (0..n).map(|i| 0.125 * i as f32).collect();

    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bc = dev.create_buffer(n * 4).expect("分配 c");
    let bt = dev.create_buffer(n * 4).expect("分配 t");
    let bo = dev.create_buffer(n * 4).expect("分配 out");
    let bn = dev.create_buffer(4).expect("分配 n");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("上传 a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("上传 b");
    dev.upload(bc, bytemuck::cast_slice(&c)).expect("上传 c");
    dev.upload(bn, &(n as u32).to_le_bytes()).expect("上传 n");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    let stream = dev.create_cuda_stream().expect("创建 stream");

    let direct = bench(
        || {
            stream
                .dispatch(add, &[ba, bb, bt, bn], groups)
                .expect("dispatch a+b");
            stream
                .dispatch(add, &[bt, bc, bo, bn], groups)
                .expect("dispatch t+c");
            stream.sync().expect("direct sync");
        },
        5,
    );

    let graph = stream
        .capture(|| {
            stream.dispatch(add, &[ba, bb, bt, bn], groups)?;
            stream.dispatch(add, &[bt, bc, bo, bn], groups)?;
            Ok(())
        })
        .expect("capture two vector_add");

    let graph_time = bench(
        || {
            graph.replay(&stream).expect("graph replay");
            stream.sync().expect("graph sync");
        },
        5,
    );

    let fused = bench(
        || {
            stream
                .dispatch(ir_fused, &[ba, bb, bc, bo, bn], groups)
                .expect("dispatch IR fused add3");
            stream.sync().expect("fused sync");
        },
        5,
    );

    println!(
        "n={n:>8}: direct2={:>7.3} ms, graph2={:>7.3} ms, ir_fused1={:>7.3} ms | ir_fused/direct={:>5.2}×, ir_fused/graph={:>5.2}×",
        direct * 1e3,
        graph_time * 1e3,
        fused * 1e3,
        direct / fused,
        graph_time / fused
    );

    dev.destroy_buffer(ba).expect("释放 a");
    dev.destroy_buffer(bb).expect("释放 b");
    dev.destroy_buffer(bc).expect("释放 c");
    dev.destroy_buffer(bt).expect("释放 t");
    dev.destroy_buffer(bo).expect("释放 out");
    dev.destroy_buffer(bn).expect("释放 n");
}

fn main() {
    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip IR fusion bench：{e}");
            return;
        }
    };
    if !dev.caps().graph {
        eprintln!("skip IR fusion bench：驱动没有 graph 符号");
        return;
    }

    let add = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ADD_PTX.to_string()),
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

    let expr = ElementwiseExpr::add(
        ElementwiseExpr::add(ElementwiseExpr::Input(0), ElementwiseExpr::Input(1)),
        ElementwiseExpr::Input(2),
    );
    let ir_add3 = expr
        .lower_ptx("ir_fused_add3", 3)
        .expect("lower add3");

    let ir_fused = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ir_add3),
            entry: "ir_fused_add3".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 IR add3");

    println!("CUDA 融合对照：两次 vector_add vs IR 生成的 add3");
    run_case(&dev, add, ir_fused, 4_096);
    run_case(&dev, add, ir_fused, 65_536);
    run_case(&dev, add, ir_fused, 1_048_576);
}
