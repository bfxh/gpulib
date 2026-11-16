//! 真实负载：SWD 排序 + 差值（迁移自 driftnet/trit-grad 的 `swd_sort_src.rs`）。
//!
//! 两段 kernel：
//!   `swd_sort`：每列一个 workgroup 的 key-value 双调排序（2048 元素上限）
//!   `swd_diff`：`dp` 按 P 的原索引写回行主序，每列归约 loss 到 `lp`
//!
//! CPU 参考做完整对照：排序值 / 原索引逐位相同，`diff` 与 `loss` 用容差
//! （GPU 是树形归约、CPU 是顺序累加，浮点加法顺序不同）。
//!
//! 数据取**每列互不相同**的值：双调排序对相等键的相对顺序不作保证，
//! 只有唯一值才能逐位对照索引。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource, download_f32, upload_f32};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SORT_SPV: &[u8] = include_bytes!("../../../kernels/swd_sort.spv");
const DIFF_SPV: &[u8] = include_bytes!("../../../kernels/swd_diff.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn buf_f32(dev: &VulkanDevice, data: &[f32]) -> Buffer {
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    upload_f32(dev, b, data).expect("上传");
    b
}

fn buf_bytes(dev: &VulkanDevice, data: &[u8]) -> Buffer {
    let b = dev.create_buffer(data.len()).expect("分配");
    dev.upload(b, data).expect("上传");
    b
}

fn sort_params(rows: usize, nproj: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&(rows as u32).to_le_bytes());
    b.extend_from_slice(&(nproj as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b
}

fn diff_params(rows: usize, nproj: usize, count: f32) -> Vec<u8> {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&(rows as u32).to_le_bytes());
    b.extend_from_slice(&(nproj as u32).to_le_bytes());
    b.extend_from_slice(&count.to_bits().to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b
}

/// 单列升序排序，返回 (排序值, 原索引)。
fn cpu_sort_col(x: &[f32], rows: usize, nproj: usize, col: usize) -> (Vec<f32>, Vec<u32>) {
    let mut pairs: Vec<(f32, u32)> = (0..rows).map(|i| (x[i * nproj + col], i as u32)).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("数据不含 NaN"));
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let rows = 512usize; // ≤ 2048（kernel 的 workgroup 上限）
    let nproj = 64usize;
    let count = 7.0f32;
    let total = rows * nproj;

    // P：递增唯一值。Q：同一集合、按 37 的模乘打散（与 2^15 互质 → 是排列）。
    let px: Vec<f32> = (0..total).map(|i| i as f32 * 0.25 + 1.0).collect();
    let qx: Vec<f32> = (0..total)
        .map(|i| ((i * 37) % total) as f32 * 0.25 + 1.0)
        .collect();

    // ---- GPU ----
    let sort_kernel = Kernel {
        source: KernelSource::SpirV(spv_words(SORT_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    };
    let sort_pipe = dev.compile(&sort_kernel).expect("编译 swd_sort");

    let diff_kernel = Kernel {
        source: KernelSource::SpirV(spv_words(DIFF_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    };
    let diff_pipe = dev.compile(&diff_kernel).expect("编译 swd_diff");

    let bx_p = buf_f32(&dev, &px);
    let bx_q = buf_f32(&dev, &qx);
    let bs_p = dev.create_buffer(total * 4).expect("分配 sp");
    let bip_p = dev.create_buffer(total * 4).expect("分配 ip");
    let bs_q = dev.create_buffer(total * 4).expect("分配 sq");
    let bip_q = dev.create_buffer(total * 4).expect("分配 iq");
    let bdp = dev.create_buffer(total * 4).expect("分配 dp");
    let blp = dev.create_buffer(nproj * 4).expect("分配 lp");
    let b_sort_params = buf_bytes(&dev, &sort_params(rows, nproj));
    let b_diff_params = buf_bytes(&dev, &diff_params(rows, nproj, count));
    dev.sync().expect("同步");

    let groups = [nproj as u32, 1, 1];
    let start = Instant::now();
    dev.dispatch(sort_pipe, &[bx_p, bs_p, bip_p, b_sort_params], groups)
        .expect("派发 sort P");
    dev.dispatch(sort_pipe, &[bx_q, bs_q, bip_q, b_sort_params], groups)
        .expect("派发 sort Q");
    dev.dispatch(
        diff_pipe,
        &[bs_p, bs_q, bip_p, bdp, blp, b_diff_params],
        groups,
    )
    .expect("派发 diff");
    dev.sync().expect("同步");
    let gpu_ms = start.elapsed().as_secs_f64() * 1e3;

    let gpu_sp = download_f32(&dev, bs_p).expect("回读 sp");
    let gpu_ip = download_f32(&dev, bip_p).expect("回读 ip");
    let gpu_sq = download_f32(&dev, bs_q).expect("回读 sq");
    let gpu_dp = download_f32(&dev, bdp).expect("回读 dp");
    let gpu_lp = download_f32(&dev, blp).expect("回读 lp");

    // ---- CPU 参考 ----
    let mut cpu_sp = vec![0.0f32; total];
    let mut cpu_ip = vec![0u32; total];
    let mut cpu_sq = vec![0.0f32; total];
    for col in 0..nproj {
        let (s, ip) = cpu_sort_col(&px, rows, nproj, col);
        let (s2, _) = cpu_sort_col(&qx, rows, nproj, col);
        for i in 0..rows {
            cpu_sp[col * rows + i] = s[i];
            cpu_ip[col * rows + i] = ip[i];
            cpu_sq[col * rows + i] = s2[i];
        }
    }
    let mut cpu_dp = vec![0.0f32; total];
    let mut cpu_lp = vec![0.0f32; nproj];
    for col in 0..nproj {
        let mut acc = 0.0f32;
        for i in 0..rows {
            let diff = 2.0 * (cpu_sp[col * rows + i] - cpu_sq[col * rows + i]) / count;
            cpu_dp[cpu_ip[col * rows + i] as usize * nproj + col] = diff;
            acc += diff * diff * count * 0.25;
        }
        cpu_lp[col] = acc;
    }

    // ---- 对照 ----
    let mut bad_s = 0usize;
    let mut bad_ip = 0usize;
    let mut max_dp_err = 0.0f32;
    let mut max_lp_rel = 0.0f32;
    for i in 0..total {
        if gpu_sp[i].to_bits() != cpu_sp[i].to_bits() || gpu_sq[i].to_bits() != cpu_sq[i].to_bits()
        {
            bad_s += 1;
        }
        if gpu_ip[i] as u32 != cpu_ip[i] {
            bad_ip += 1;
        }
        max_dp_err = max_dp_err.max((gpu_dp[i] - cpu_dp[i]).abs());
    }
    for col in 0..nproj {
        let denom = cpu_lp[col].abs().max(1e-12);
        max_lp_rel = max_lp_rel.max((gpu_lp[col] - cpu_lp[col]).abs() / denom);
    }

    println!(
        "SWD rows={rows} nproj={nproj} count={count}｜排序输出 {} 个｜GPU 三 kernel {:.2} ms",
        total, gpu_ms
    );
    println!("  排序值位不一致 {bad_s}｜原索引不一致 {bad_ip}");
    println!("  dp 最大绝对误差 {max_dp_err:.3e}｜loss 最大相对误差 {max_lp_rel:.3e}");

    assert_eq!(bad_s, 0, "排序值与 CPU 参考不一致");
    assert_eq!(bad_ip, 0, "原索引与 CPU 参考不一致");
    assert!(max_dp_err < 1e-5, "dp 误差过大：{max_dp_err}");
    assert!(max_lp_rel < 1e-4, "loss 相对误差过大：{max_lp_rel}");

    println!("验收通过：SWD 排序 + 差值与 CPU 参考一致（值/索引 DIFF = 0）");
}
