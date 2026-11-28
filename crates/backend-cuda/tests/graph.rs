//! CUDA Graph 最小验收：捕获一次 vector_add，replay 后与 CPU 对照。
//! 没有 CUDA 设备 / 驱动没有 graph 符号时明确 skip。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource, Stream};
use gpulib_cuda::CudaDevice;

const PTX: &str = include_str!("../../../kernels/vector_add.ptx");

#[test]
fn cuda_graph_vector_add_matches_cpu() {
    let dev = match CudaDevice::new() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("skip CUDA graph test：{e}");
            return;
        }
    };
    if !dev.caps().graph {
        eprintln!("skip CUDA graph test：驱动没有 graph 符号");
        return;
    }

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
    let expect: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bc = dev.create_buffer(n * 4).expect("分配 c");
    let bn = dev.create_buffer(4).expect("分配 n");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("上传 a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("上传 b");
    dev.upload(bn, &(n as u32).to_le_bytes()).expect("上传 n");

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
        .expect("编译 PTX vector_add");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    let stream = dev.create_cuda_stream().expect("创建 stream");
    let graph = stream
        .capture(|| stream.dispatch(pipe, &[ba, bb, bc, bn], groups))
        .expect("capture graph");
    graph.replay(&stream).expect("replay graph");
    stream.sync().expect("sync graph");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bc).expect("回读")).to_vec();
    assert_eq!(got.len(), expect.len());
    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
        assert!(
            (g - e).abs() <= 1e-5,
            "index {i}: gpu={g} cpu={e}"
        );
    }

    dev.destroy_buffer(ba).expect("释放 a");
    dev.destroy_buffer(bb).expect("释放 b");
    dev.destroy_buffer(bc).expect("释放 c");
    dev.destroy_buffer(bn).expect("释放 n");
    println!(
        "CUDA Graph vector_add：{n} 元素一致，device={}",
        dev.caps().device_name
    );
}
