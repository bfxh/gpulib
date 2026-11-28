//! 通用 SIMT IR 生成 vector_add：IR → PTX → CUDA，CPU 对照。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::ir::{DType, Expr, Kernel as IrKernel, Stmt};

#[test]
fn ir_generated_add_matches_cpu() {
    let mut program = IrKernel::new("ir_add", &["a", "b", "out", "n"], [256, 1, 1]);
    let idx = Expr::block_x()
        .mul(Expr::u32(256))
        .add(Expr::thread_x());
    let n = Expr::load(Expr::param(3), Expr::u32(0), DType::U32);
    let a = Expr::load(Expr::param(0), idx.clone(), DType::F32);
    let b = Expr::load(Expr::param(1), idx.clone(), DType::F32);
    let sum = a.add(b);
    program.body.push(Stmt::if_(
        idx.clone().lt(n),
        vec![Stmt::store(
            Expr::param(2),
            idx,
            sum,
            DType::F32,
        )],
    ));

    let ptx = program.to_ptx().expect("IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("skip IR add：{e}");
            return;
        }
    };

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 1.0).collect();
    let b: Vec<f32> = (0..n).map(|i| 2.0 - i as f32 * 0.25).collect();
    let expect: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

    let ba = dev.create_buffer(n * 4).expect("a");
    let bb = dev.create_buffer(n * 4).expect("b");
    let bo = dev.create_buffer(n * 4).expect("out");
    let bn = dev.create_buffer(4).expect("n");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("upload a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("upload b");
    dev.upload(bn, &(n as u32).to_le_bytes()).expect("upload n");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_add".into(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("compile IR add");

    dev.dispatch(pipe, &[ba, bb, bo, bn], [(n as u32) / 256, 1, 1])
        .expect("dispatch");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("download")).to_vec();
    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
        assert!((g - e).abs() <= 1e-6, "index {i}: gpu={g} cpu={e}");
    }

    for b in [ba, bb, bo, bn] {
        dev.destroy_buffer(b).expect("destroy");
    }
    println!("IR -> PTX vector_add：{n} 元素一致");
}
