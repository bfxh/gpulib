//! CSE lowering：`(a+b)*(a+b)+c` 只加载 a/b/c 各一次，并与 CPU 对照。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::fusion::ElementwiseExpr;

#[test]
fn cse_reuses_common_subexpression() {
    let sum = ElementwiseExpr::add(
        ElementwiseExpr::Input(0),
        ElementwiseExpr::Input(1),
    );
    let expr = ElementwiseExpr::add(
        ElementwiseExpr::mul(sum.clone(), sum),
        ElementwiseExpr::Input(2),
    );

    let base = expr.lower_ptx("fused_cse_base", 3).expect("base PTX");
    let cse = expr.lower_ptx_cse("fused_cse", 3).expect("CSE PTX");
    assert_eq!(base.matches("ld.global.f32").count(), 5);
    assert_eq!(cse.matches("ld.global.f32").count(), 3);

    let dev = match CudaDevice::new() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("skip fusion CSE test：{e}");
            return;
        }
    };

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 3.0).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
    let c: Vec<f32> = (0..n).map(|i| 0.125 * i as f32).collect();
    let expect: Vec<f32> = a
        .iter()
        .zip(&b)
        .zip(&c)
        .map(|((x, y), z)| (x + y) * (x + y) + z)
        .collect();

    let ba = dev.create_buffer(n * 4).expect("分配 a");
    let bb = dev.create_buffer(n * 4).expect("分配 b");
    let bc = dev.create_buffer(n * 4).expect("分配 c");
    let bo = dev.create_buffer(n * 4).expect("分配 out");
    let bn = dev.create_buffer(4).expect("分配 n");
    dev.upload(ba, bytemuck::cast_slice(&a)).expect("上传 a");
    dev.upload(bb, bytemuck::cast_slice(&b)).expect("上传 b");
    dev.upload(bc, bytemuck::cast_slice(&c)).expect("上传 c");
    dev.upload(bn, &(n as u32).to_le_bytes()).expect("上传 n");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(cse),
            entry: "fused_cse".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 CSE PTX");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bc, bo, bn], groups)
        .expect("dispatch CSE");
    dev.sync().expect("sync CSE");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("回读")).to_vec();
    assert_eq!(got.len(), expect.len());
    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
        assert!((g - e).abs() <= 1e-4, "index {i}: gpu={g} cpu={e}");
    }

    for b in [ba, bb, bc, bo, bn] {
        dev.destroy_buffer(b).expect("释放");
    }
    println!("Trit CSE -> CUDA PTX：{n} 元素一致，loads 5→3");
}
