//! 真实负载迁移：driftnet 的三值全连接层（gpu.rs 的 FC kernel）跑在 gpulib 上。
//!
//! 这不是合成 kernel——WGSL 原样搬自 driftnet，binding 顺序也保持一致：
//!   0 z, 1 pos, 2 neg, 3 scale, 4 bias, 5 out, 6 uniform P
//! 对照方式是 CPU 参考实现（逐元素 DIFF 必须为 0），因为跑完整 driftnet 需要 wgpu 与权重。

use gpulib_core::{download_f32, upload_f32, BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const SPV: &[u8] = include_bytes!("../../../kernels/fc.spv");

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// CPU 参考：out[b][r] = (Σ_k z[b][k]·trit(r,k))·scale[r] + bias[r]
#[allow(clippy::too_many_arguments)]
fn cpu_fc(
    z: &[f32],
    pos: &[u32],
    neg: &[u32],
    scale: &[f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    words: usize,
    batch: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            let mut s = 0.0f32;
            for k in 0..cols {
                let w = k / 32;
                let bit = 1u32 << (k % 32);
                // 权重按 batch 共享：pos/neg 的形状是 [rows][words]，不含 batch 维。
                let base = r * words + w;
                if pos[base] & bit != 0 {
                    s += z[b * cols + k];
                }
                if neg[base] & bit != 0 {
                    s -= z[b * cols + k];
                }
            }
            out[b * rows + r] = s * scale[r] + bias[r];
        }
    }
    out
}

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    println!("设备：{}", dev.name());

    // 形状：rows 必须是 4 的倍数（kernel 每线程处理 4 行）
    let (rows, cols, words, batch) = (64usize, 96usize, 3usize, 2usize);
    let mut state = 0x5EED_1234_5678_9ABCu64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };

    let z: Vec<f32> = (0..batch * cols)
        .map(|i| (i as f32 * 0.01).sin())
        .collect();
    let pos: Vec<u32> = (0..rows * words).map(|_| next_u32()).collect();
    // neg 与 pos 互斥（同一个 trit 不能既是 +1 又是 -1）
    let neg: Vec<u32> = pos.iter().map(|p| next_u32() & !p).collect();
    let scale: Vec<f32> = (0..rows).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let bias: Vec<f32> = (0..rows).map(|i| (i % 5) as f32 * 0.05).collect();

    let expect = cpu_fc(&z, &pos, &neg, &scale, &bias, rows, cols, words, batch);

    // 上传（6 个 storage + 1 个 uniform）
    let buf_f32 = |data: &[f32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        upload_f32(&dev, b, data).expect("上传");
        b
    };
    let buf_u32 = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        dev.upload(b, &u32_bytes(data)).expect("上传");
        b
    };
    let b_z = buf_f32(&z);
    let b_pos = buf_u32(&pos);
    let b_neg = buf_u32(&neg);
    let b_scale = buf_f32(&scale);
    let b_bias = buf_f32(&bias);
    let b_out = dev.create_buffer(batch * rows * 4).expect("分配 out");
    // uniform P：4 个 u32 = 16 字节（std140 对齐）
    let params: Vec<u32> = vec![rows as u32, cols as u32, words as u32, batch as u32];
    let b_params = buf_u32(&params);

    let spv: Vec<u32> = SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let kernel = Kernel {
        source: KernelSource::SpirV(spv),
        entry: "main".to_string(),
        workgroup: [128, 1, 1],
        bindings: vec![
            BindingKind::Storage, // z
            BindingKind::Storage, // pos
            BindingKind::Storage, // neg
            BindingKind::Storage, // scale
            BindingKind::Storage, // bias
            BindingKind::Storage, // out
            BindingKind::Uniform, // P
        ],
    };
    let pipe = dev.compile(&kernel).expect("编译 FC");

    // 每线程 4 行 → per = rows/4，总线程数 = batch * per
    let total = batch * (rows / 4);
    let groups = [(total as u32).div_ceil(128), 1, 1];
    dev.dispatch(
        pipe,
        &[b_z, b_pos, b_neg, b_scale, b_bias, b_out, b_params],
        groups,
    )
    .expect("派发");
    dev.sync().expect("同步");

    let got = download_f32(&dev, b_out).expect("回读");
    let mut diff = 0usize;
    let mut max_err = 0.0f32;
    for (g, e) in got.iter().zip(&expect) {
        let err = (g - e).abs();
        if err > 1e-4 {
            diff += 1;
        }
        max_err = max_err.max(err);
    }
    println!(
        "FC rows={rows} cols={cols} words={words} batch={batch}｜线程 {total}｜不一致 {diff}｜最大误差 {max_err:.3e}"
    );
    assert_eq!(diff, 0, "FC 与 CPU 参考不一致");
    println!("验收通过：driftnet 的 FC kernel 在 gpulib 上跑出 DIFF = 0");
}
