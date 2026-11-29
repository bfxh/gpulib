//! 元素级 fusion IR -> 通用 SIMT IR -> PTX 的组合路径，与 CPU 对照。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::fusion::ElementwiseExpr;

#[test]
fn fusion_via_simt_ir_matches_cpu() {
    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 3.0).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.125).collect();
    let c: Vec<f32> = (0..n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();

    let expr = ElementwiseExpr::mul(
        ElementwiseExpr::add(
            ElementwiseExpr::add(ElementwiseExpr::Input(0), ElementwiseExpr::Input(1)),
            ElementwiseExpr::Input(2),
        ),
        ElementwiseExpr::Input(2),
    );

    let expect: Vec<f32> = (0..n).map(|i| (a[i] + b[i] + c[i]) * c[i]).collect();
    let ptx = expr
        .lower_ptx_via_ir("fusion_ir", 3)
        .expect("fusion -> IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip fusion via SIMT IR：{e}");
            return;
        }
    };

    let ba = dev.create_buffer(n * 4).expect("a");
    let bb = dev.create_buffer(n * 4).expect("b");
    let bc = dev.create_buffer(n * 4).expect("c");
    let bo = dev.create_buffer(n * 4).expect("out");
    let bn = dev.create_buffer(4).expect("n");

    dev.upload(ba, bytemuck::cast_slice(&a)).expect("a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("b");
    dev.upload(bc, bytemuck::cast_slice(&c)).expect("c");
    dev.upload(bn, &(n as u32).to_le_bytes()).expect("n");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "fusion_ir".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 5],
        })
        .expect("compile fusion IR");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bc, bo, bn], groups)
        .expect("dispatch");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-3, "index {i}: got {g}, expect {e}");
    }
    println!("fusion via SIMT IR OK: {n} 元素");

    for b in [ba, bb, bc, bo, bn] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
