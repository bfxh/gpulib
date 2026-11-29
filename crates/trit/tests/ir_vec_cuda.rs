//! 通用 IR 的 128-bit 全局 vector load/store：vector_add，4096 个 f32。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::ir::{DType, Expr, Kernel as IrKernel, Stmt};

#[test]
fn ir_vec4_vector_add_matches_cpu() {
    let n = 4096usize;
    let mut k = IrKernel::new("ir_vec_add4", &["a", "b", "out"], [256, 1, 1]);
    k.body.push(Stmt::let_(
        "base",
        Expr::block_x()
            .mul(Expr::u32(256))
            .add(Expr::thread_x())
            .shl(Expr::u32(2)),
    ));
    k.body
        .push(Stmt::vec_load4("a", Expr::param(0), Expr::var("base"), DType::F32));
    k.body
        .push(Stmt::vec_load4("b", Expr::param(1), Expr::var("base"), DType::F32));
    for i in 0..4 {
        k.body.push(Stmt::let_(
            &format!("s{i}"),
            Expr::var(&format!("a{i}")).add(Expr::var(&format!("b{i}"))),
        ));
    }
    let values = std::array::from_fn(|i| Expr::var(&format!("s{i}")));
    k.body
        .push(Stmt::vec_store4(Expr::param(2), Expr::var("base"), values, DType::F32));

    let ptx = k.to_ptx().expect("IR -> PTX");
    assert!(ptx.contains("ld.global.v4.f32"), "PTX 里应有 v4 load");
    assert!(ptx.contains("st.global.v4.f32"), "PTX 里应有 v4 store");

    let dev = match CudaDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skip IR vec4：{e}");
            return;
        }
    };

    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 7.0 - i as f32 * 0.25).collect();
    let expect: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();

    let ba = dev.create_buffer(n * 4).expect("a");
    let bb = dev.create_buffer(n * 4).expect("b");
    let bo = dev.create_buffer(n * 4).expect("out");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("b");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_vec_add4".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 3],
        })
        .expect("compile IR vec4");

    dev.dispatch(pipe, &[ba, bb, bo], [(n / (256 * 4)) as u32, 1, 1])
        .expect("dispatch");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    assert_eq!(got.len(), n);
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!((g - e).abs() <= 1e-5, "index {i}: got {g}, expect {e}");
    }
    println!("IR vec4 vector_add OK: {n} f32");

    for b in [ba, bb, bo] {
        dev.destroy_buffer(b).expect("destroy");
    }
}
