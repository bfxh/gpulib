//! q8 epilogue 的 CUDA 正确性测试：Relu(a+b) -> round(x/scale)+zp -> clamp i8。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::fusion::ElementwiseExpr;

fn cuda() -> CudaDevice {
    match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip q8 fusion：{e}");
            std::process::exit(0);
        }
    }
}

#[test]
fn q8_clamps_negative_and_positive() {
    let dev = cuda();
    let x = [-1000.0f32, -10.0, 0.0, 10.0, 1000.0];
    let scale = 0.5f32;
    let zero_point = 7i32;
    let expr = ElementwiseExpr::Input(0);
    let ptx = expr
        .lower_ptx_q8("q8_clamp", 1, scale, zero_point)
        .expect("lower q8 clamp");

    let bx = dev.create_buffer(x.len() * 4).expect("x");
    let bo = dev.create_buffer(x.len()).expect("q8 out");
    let bn = dev.create_buffer(4).expect("n");
    dev.upload(bx, bytemuck::cast_slice(&x)).expect("upload x");
    dev.upload(bn, &(x.len() as u32).to_ne_bytes()).expect("upload n");
    let kernel = Kernel {
        source: KernelSource::Ptx(ptx),
        entry: "q8_clamp".into(),
        workgroup: [256, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
        ],
    };
    let pipe = dev.compile(&kernel).expect("compile q8 clamp");
    dev.dispatch(pipe, &[bx, bo, bn], [1, 1, 1]).expect("dispatch");
    dev.sync().expect("sync");

    let got = dev.download(bo).expect("download");
    for (i, &v) in x.iter().enumerate() {
        let q = ((v / scale).round_ties_even() as i32 + zero_point).clamp(-128, 127);
        assert_eq!(got[i] as i8, q as i8, "index {i}: got {} expected {q}", got[i]);
    }
}

#[test]
fn relu_add_q8_matches_cpu() {
    let dev = cuda();
    let n = 1024usize;
    let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.125) - 40.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 7) as f32) - 3.0).collect();

    let expr = ElementwiseExpr::relu(ElementwiseExpr::add(
        ElementwiseExpr::Input(0),
        ElementwiseExpr::Input(1),
    ));
    let scale = 0.25f32;
    let zero_point = 5i32;
    let ptx = expr
        .lower_ptx_q8("relu_add_q8", 2, scale, zero_point)
        .expect("lower q8");

    let ba = dev.create_buffer(n * 4).expect("a");
    let bb = dev.create_buffer(n * 4).expect("b");
    let bout = dev.create_buffer(n).expect("q8 out");
    let bn = dev.create_buffer(4).expect("n");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("upload a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("upload b");
    dev.upload(bn, &(n as u32).to_ne_bytes()).expect("upload n");

    let kernel = Kernel {
        source: KernelSource::Ptx(ptx),
        entry: "relu_add_q8".into(),
        workgroup: [256, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
        ],
    };
    let pipe = dev.compile(&kernel).expect("compile");
    let groups = ((n as u32) + 255) / 256;
    dev.dispatch(pipe, &[ba, bb, bout, bn], [groups, 1, 1])
        .expect("dispatch");
    dev.sync().expect("sync");

    let got = dev.download(bout).expect("download");
    for i in 0..n {
        let x = (a[i] + b[i]).max(0.0);
        let q = ((x / scale).round_ties_even() as i32 + zero_point).clamp(-128, 127);
        assert_eq!(got[i] as i8, q as i8, "index {i}: got {} expected {q}", got[i]);
    }
}
