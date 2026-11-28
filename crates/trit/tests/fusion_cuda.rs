//! 融合 IR → CUDA PTX 的最小验收：`(a + b) + c` 生成一个 kernel，CPU 对照。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::fusion::ElementwiseExpr;

#[test]
fn generated_fused_add3_matches_cpu() {
    let dev = match CudaDevice::new() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("skip fusion IR test：{e}");
            return;
        }
    };

    let expr = ElementwiseExpr::add(
        ElementwiseExpr::add(
            ElementwiseExpr::Input(0),
            ElementwiseExpr::Input(1),
        ),
        ElementwiseExpr::Input(2),
    );
    let ptx = expr
        .lower_ptx("fused_add3", 3)
        .expect("lower 融合表达式");

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
    let c: Vec<f32> = (0..n).map(|i| 0.125 * i as f32).collect();
    let expect: Vec<f32> = a
        .iter()
        .zip(&b)
        .zip(&c)
        .map(|((x, y), z)| x + y + z)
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
            source: KernelSource::Ptx(ptx),
            entry: "fused_add3".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 lowering 出的 PTX");

    let groups = [(n as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bc, bo, bn], groups)
        .expect("dispatch fused");
    dev.sync().expect("sync");

    let got: Vec<f32> = bytemuck::cast_slice(&dev.download(bo).expect("回读")).to_vec();
    assert_eq!(got.len(), expect.len());
    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
        assert!((g - e).abs() <= 1e-5, "index {i}: gpu={g} cpu={e}");
    }

    dev.destroy_buffer(ba).expect("释放 a");
    dev.destroy_buffer(bb).expect("释放 b");
    dev.destroy_buffer(bc).expect("释放 c");
    dev.destroy_buffer(bo).expect("释放 out");
    dev.destroy_buffer(bn).expect("释放 n");
    println!("Trit fusion IR -> CUDA PTX：{n} 元素一致，device={}", dev.caps().device_name);
}
