//! 通用 IR 的 shared memory 原子能力：声明、store、barrier、load。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::ir::{DType, Expr, Kernel as IrKernel, Stmt};

#[test]
fn ir_shared_roundtrip_matches_cpu() {
    let mut program = IrKernel::new("ir_shared", &["out", "n"], [256, 1, 1]);
    let tid = Expr::block_x().mul(Expr::u32(256)).add(Expr::thread_x());

    program.body.push(Stmt::shared("s", 256 * 4));
    program.body.push(Stmt::shared_store(
        "s",
        tid.clone(),
        tid.clone(),
        DType::U32,
    ));
    program.body.push(Stmt::Barrier);

    let next = tid.clone().add(Expr::u32(1)).and(Expr::u32(255));
    program.body.push(Stmt::if_(
        tid.clone()
            .lt(Expr::load(Expr::param(1), Expr::u32(0), DType::U32)),
        vec![Stmt::store(
            Expr::param(0),
            tid,
            Expr::shared_load("s", next, DType::U32),
            DType::U32,
        )],
    ));

    let ptx = program.to_ptx().expect("IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("skip IR shared：{e}");
            return;
        }
    };

    let n = 256u32;
    let bo = dev.create_buffer(n as usize * 4).expect("out");
    let bn = dev.create_buffer(4).expect("n");
    dev.upload(bn, &n.to_le_bytes()).expect("upload n");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_shared".into(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage, BindingKind::Uniform],
        })
        .expect("compile IR shared");

    dev.dispatch(pipe, &[bo, bn], [1, 1, 1]).expect("dispatch");
    dev.sync().expect("sync");

    let got: Vec<u32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    for (i, g) in got.iter().enumerate() {
        let e = ((i + 1) % 256) as u32;
        assert_eq!(*g, e, "index {i}");
    }

    for b in [bo, bn] {
        dev.destroy_buffer(b).expect("destroy");
    }
    println!("IR shared store/barrier/load：{n} 元素一致");
}
