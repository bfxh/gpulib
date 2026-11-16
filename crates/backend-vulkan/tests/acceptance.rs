//! 集成验收：`cargo test` 直接跑通关键能力（原先只能手动 `cargo run --example`）。
//!
//! 覆盖：
//!   - `vector_add`（f32 路径）、`conv_tiled`（真实卷积）、`swd_sort/swd_diff`（真实排序）
//!     与 CPU 参考对照，要求 DIFF = 0
//!   - `download_f16` 精度落在 fp16 容差内
//!   - 内存池：稳态回收不增长、best-fit 保护大区间
//!
//! **串行化**：所有 test 通过 `GPU_LOCK` 串行执行。并行跑会同时创建多个 Vulkan 设备，
//! 既慢又可能互相干扰（显存压力、驱动内部状态）。用 `cargo test -p gpulib-vulkan` 即可。

use std::sync::Mutex;

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource, download_f32, upload_f32};
use gpulib_vulkan::VulkanDevice;

const VECTOR_ADD_SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");
const CONV_TILED_SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");
const SWD_SORT_SPV: &[u8] = include_bytes!("../../../kernels/swd_sort.spv");
const SWD_DIFF_SPV: &[u8] = include_bytes!("../../../kernels/swd_diff.spv");
const TRIT_DOT_SPV: &[u8] = include_bytes!("../../../kernels/trit_dot.spv");
const BIT_HAMMING_SPV: &[u8] = include_bytes!("../../../kernels/bit_hamming.spv");
const INT8_DOT_SPV: &[u8] = include_bytes!("../../../kernels/int8_dot.spv");
const FC_SPV: &[u8] = include_bytes!("../../../kernels/fc.spv");

static GPU_LOCK: Mutex<()> = Mutex::new(());

/// 串行化所有 GPU test；锁中毒时继续（一个 test panic 不该让其余全挂）。
fn gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn dev() -> VulkanDevice {
    VulkanDevice::new().expect("创建 Vulkan 设备（需要可用的 Vulkan 驱动）")
}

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

fn buf_u32(dev: &VulkanDevice, data: &[u32]) -> Buffer {
    let b = dev.create_buffer(data.len() * 4).expect("分配");
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    dev.upload(b, &bytes).expect("上传");
    b
}

// ---------------------------------------------------------------- vector_add

#[test]
fn vector_add_diff_zero() {
    let _g = gpu();
    let dev = dev();

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
    let expect: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

    let ba = buf_f32(&dev, &a);
    let bb = buf_f32(&dev, &b);
    let bo = dev.create_buffer(n * 4).expect("分配 out");

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(VECTOR_ADD_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译 vector_add");
    let groups = [(n as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let got = download_f32(&dev, bo).expect("回读");
    assert_eq!(got.len(), n);
    let mut diff = 0usize;
    for (g, e) in got.iter().zip(&expect) {
        if (g - e).abs() > 1e-6 {
            diff += 1;
        }
    }
    assert_eq!(diff, 0, "vector_add 与 CPU 参考不一致：{diff} 个元素超差");
}

// ---------------------------------------------------------------- conv_tiled

/// conv_tiled 的 CPU 参考（与 `examples/conv_tiled.rs` 同源）。
#[allow(clippy::too_many_arguments)]
fn cpu_conv(
    inp: &[f32],
    wgt: &[u32],
    scale: &[f32],
    bias: &[f32],
    ga: &[f32],
    gb: &[f32],
    cout: usize,
    cin: usize,
    h: usize,
    w: usize,
    words: usize,
    batch: usize,
) -> Vec<f32> {
    let ih = h / 2;
    let iw = w / 2;
    let mut out = vec![0.0f32; batch * cout * h * w];
    for b in 0..batch {
        for oc in 0..cout {
            for oy in 0..h {
                for ox in 0..w {
                    let mut acc = 0.0f32;
                    for c in 0..cin {
                        for tap in 0..9 {
                            let ky = tap / 3;
                            let kx = tap % 3;
                            let iy = (oy + ky + 1) / 2;
                            let ix = (ox + kx + 1) / 2;
                            if iy >= 1 && iy - 1 < ih && ix >= 1 && ix - 1 < iw {
                                let v = inp[((b * cin + c) * ih + (iy - 1)) * iw + (ix - 1)];
                                let k = c * 9 + tap;
                                let wb = (c / 16) * 36 + k / 4;
                                let word = wgt[oc * words + wb];
                                let comp = k % 4;
                                let wv = ((word >> (8 * comp)) & 0xff) as u8 as i8 as f32;
                                acc += v * wv;
                            }
                        }
                    }
                    let s = ((acc * scale[oc] + bias[oc]) * ga[oc] + gb[oc]).max(0.0);
                    out[(b * cout + oc) * h * w + oy * w + ox] = s;
                }
            }
        }
    }
    out
}

#[test]
fn conv_tiled_matches_cpu() {
    let _g = gpu();
    let dev = dev();

    // 最小可比尺寸：cin 一个 CH chunk、cout 一个 oc 组、h/w 一个 tile。
    let (cin, cout, h, w, batch) = (16usize, 32usize, 16usize, 16usize, 1usize);
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9; // 36

    let mut state = 0xC0FF_EE12_3456_789Au64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    // 量化权重：每个 u32 装 4 个 int8（避开 -128，保证 unpack4x8snorm*127 精确还原）
    let mut next_i8 = || (((next_u32() % 255) as i32) - 127) as i8;
    let wgt: Vec<u32> = (0..cout * words)
        .map(|_| {
            let a = next_i8() as u8 as u32;
            let b = next_i8() as u8 as u32;
            let c = next_i8() as u8 as u32;
            let d = next_i8() as u8 as u32;
            a | (b << 8) | (c << 16) | (d << 24)
        })
        .collect();

    let inp: Vec<f32> = (0..batch * cin * ih * iw)
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let scale: Vec<f32> = (0..cout).map(|i| 0.01 + (i % 5) as f32 * 0.002).collect();
    let bias: Vec<f32> = (0..cout).map(|i| (i % 3) as f32 * 0.1).collect();
    let ga: Vec<f32> = (0..cout).map(|i| 0.5 + (i % 4) as f32 * 0.1).collect();
    let gb: Vec<f32> = (0..cout).map(|i| (i % 2) as f32 * 0.05).collect();

    let expect = cpu_conv(
        &inp, &wgt, &scale, &bias, &ga, &gb, cout, cin, h, w, words, batch,
    );

    let b_inp = buf_f32(&dev, &inp);
    let b_wgt = buf_u32(&dev, &wgt);
    let b_scale = buf_f32(&dev, &scale);
    let b_bias = buf_f32(&dev, &bias);
    let b_ga = buf_f32(&dev, &ga);
    let b_gb = buf_f32(&dev, &gb);
    let b_out = dev
        .create_buffer(batch * cout * h * w * 4)
        .expect("分配 out");
    let params: Vec<u32> = vec![
        cout as u32,
        cin as u32,
        h as u32,
        w as u32,
        words as u32,
        batch as u32,
    ];
    let b_params = buf_u32(&dev, &params);

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(CONV_TILED_SPV)),
        entry: "main".to_string(),
        workgroup: [128, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    };
    let pipe = dev.compile(&kernel).expect("编译 conv_tiled");
    dev.dispatch(
        pipe,
        &[b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params],
        [1, 1, 1],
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
    assert_eq!(
        diff, 0,
        "conv_tiled 与 CPU 参考不一致：{diff} 个元素，最大误差 {max_err:.3e}"
    );
}

// ---------------------------------------------------------------- SWD

fn cpu_sort_col(x: &[f32], rows: usize, nproj: usize, col: usize) -> (Vec<f32>, Vec<u32>) {
    let mut pairs: Vec<(f32, u32)> = (0..rows).map(|i| (x[i * nproj + col], i as u32)).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("数据不含 NaN"));
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

#[test]
fn swd_sort_and_diff_match_cpu() {
    let _g = gpu();
    let dev = dev();

    let rows = 512usize;
    let nproj = 64usize;
    let count = 7.0f32;
    let total = rows * nproj;

    // 每列唯一值：双调排序对相等键的顺序不作保证，唯一值才能逐位对照索引。
    let px: Vec<f32> = (0..total).map(|i| i as f32 * 0.25 + 1.0).collect();
    let qx: Vec<f32> = (0..total)
        .map(|i| ((i * 37) % total) as f32 * 0.25 + 1.0)
        .collect();

    let sort_kernel = Kernel {
        source: KernelSource::SpirV(spv_words(SWD_SORT_SPV)),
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
        source: KernelSource::SpirV(spv_words(SWD_DIFF_SPV)),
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

    let mut sort_params = Vec::with_capacity(16);
    sort_params.extend_from_slice(&(rows as u32).to_le_bytes());
    sort_params.extend_from_slice(&(nproj as u32).to_le_bytes());
    sort_params.extend_from_slice(&0u32.to_le_bytes());
    sort_params.extend_from_slice(&0u32.to_le_bytes());
    let b_sort_params = {
        let b = dev.create_buffer(16).expect("分配 sort params");
        dev.upload(b, &sort_params).expect("上传 sort params");
        b
    };

    let mut diff_params = Vec::with_capacity(16);
    diff_params.extend_from_slice(&(rows as u32).to_le_bytes());
    diff_params.extend_from_slice(&(nproj as u32).to_le_bytes());
    diff_params.extend_from_slice(&count.to_bits().to_le_bytes());
    diff_params.extend_from_slice(&0u32.to_le_bytes());
    let b_diff_params = {
        let b = dev.create_buffer(16).expect("分配 diff params");
        dev.upload(b, &diff_params).expect("上传 diff params");
        b
    };
    dev.sync().expect("同步");

    let groups = [nproj as u32, 1, 1];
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

    let gpu_sp = download_f32(&dev, bs_p).expect("回读 sp");
    let gpu_ip = download_f32(&dev, bip_p).expect("回读 ip");
    let gpu_sq = download_f32(&dev, bs_q).expect("回读 sq");
    let gpu_dp = download_f32(&dev, bdp).expect("回读 dp");
    let gpu_lp = download_f32(&dev, blp).expect("回读 lp");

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
            let d = 2.0 * (cpu_sp[col * rows + i] - cpu_sq[col * rows + i]) / count;
            cpu_dp[cpu_ip[col * rows + i] as usize * nproj + col] = d;
            acc += d * d * count * 0.25;
        }
        cpu_lp[col] = acc;
    }

    let mut bad_s = 0usize;
    let mut bad_ip = 0usize;
    let mut max_dp_err = 0.0f32;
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
    let mut max_lp_rel = 0.0f32;
    for col in 0..nproj {
        let denom = cpu_lp[col].abs().max(1e-12);
        max_lp_rel = max_lp_rel.max((gpu_lp[col] - cpu_lp[col]).abs() / denom);
    }

    assert_eq!(bad_s, 0, "排序值与 CPU 参考不一致：{bad_s} 个");
    assert_eq!(bad_ip, 0, "原索引与 CPU 参考不一致：{bad_ip} 个");
    assert!(max_dp_err < 1e-5, "dp 误差过大：{max_dp_err}");
    assert!(max_lp_rel < 1e-4, "loss 相对误差过大：{max_lp_rel}");
}

// ---------------------------------------------------------------- fp16

#[test]
fn fp16_accuracy_within_tolerance() {
    let _g = gpu();
    let dev = dev();

    // 覆盖 ±0、次正规、正规、fp16 上界附近与负数。
    let src: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.5,
        0.1,
        3.141_592_7,
        -2.718_281_8,
        1e-5,
        -1e-5,
        6e-8,
        0.000_123_45,
        1024.0,
        65_504.0,
        -65_504.0,
        123.456,
    ];
    let b = buf_f32(&dev, &src);
    let got = dev.download_f16(b).expect("fp16 回读");
    assert_eq!(got.len(), src.len(), "回读元素数不一致");
    for (i, (&want, &have)) in src.iter().zip(got.iter()).enumerate() {
        let tol = want.abs() * 5.0e-4 + 6.0e-8;
        let err = (want - have).abs();
        assert!(
            err <= tol,
            "第 {i} 个元素超差：want {want}，got {have}，err {err} > {tol}"
        );
    }

    // 奇数长度：最后一个 word 的 .y 补 0，不应多吐元素。
    let odd = vec![1.0f32, 2.0, 3.0];
    let ob = buf_f32(&dev, &odd);
    let odd_got = dev.download_f16(ob).expect("奇长度回读");
    assert_eq!(odd_got.len(), 3, "奇数长度回读元素数错误");
    assert!((odd_got[2] - 3.0).abs() < 1e-3);
}

// ---------------------------------------------------------------- 内存池

#[test]
fn pool_recycles_without_growth() {
    let _g = gpu();
    let dev = dev();

    let n = 1 << 20; // 4 MB
    let data = vec![1.0f32; n];
    let rounds = 50usize;

    let mut after_warmup: Option<gpulib_vulkan::PoolStats> = None;
    for round in 0..rounds {
        let ba = buf_f32(&dev, &data);
        let bb = buf_f32(&dev, &data);
        let bo = dev.create_buffer(n * 4).expect("分配 out");
        upload_f32(&dev, ba, &data).expect("上传 a");
        upload_f32(&dev, bb, &data).expect("上传 b");
        dev.sync().expect("同步");
        dev.destroy_buffer(ba).expect("释放 a");
        dev.destroy_buffer(bb).expect("释放 b");
        dev.destroy_buffer(bo).expect("释放 out");
        if round == 9 {
            after_warmup = Some(dev.pool_stats());
        }
    }
    let end = dev.pool_stats();
    let warm = after_warmup.expect("预热统计");
    assert_eq!(
        end.chunks, warm.chunks,
        "稳态循环下块数增长：{} → {}",
        warm.chunks, end.chunks
    );
    assert_eq!(end.total_bytes, warm.total_bytes, "稳态循环下显存增长");
    assert_eq!(end.live_buffers, 0, "有 buffer 未被释放");
}

#[test]
fn pool_best_fit_protects_large_hole() {
    let _g = gpu();
    let dev = dev();

    const MB: usize = 1_000_000;
    // 布局 X(4) A(16) Y(4) B(4)：A 与 B 之间隔着存活的 Y。
    let mx = dev.create_buffer(4 * MB).expect("X");
    let ma = dev.create_buffer(16 * MB).expect("A");
    let my = dev.create_buffer(4 * MB).expect("Y");
    let mb = dev.create_buffer(4 * MB).expect("B");
    dev.sync().expect("同步");

    dev.destroy_buffer(ma).expect("释放 A");
    dev.destroy_buffer(mb).expect("释放 B");
    let s = dev.pool_stats();
    assert_eq!(s.free_ranges, 2, "两个空洞应不相邻、不合并");
    let before = s.chunks;

    // 3 MB 应切走 4 MB 的小空洞；14 MB 复用完整的 16 MB 空洞。
    let small = dev.create_buffer(3 * MB).expect("small");
    let mid = dev.create_buffer(14 * MB).expect("mid");

    let after = dev.pool_stats();
    assert_eq!(
        after.chunks, before,
        "best-fit 应复用现有块；块数 {} → {} 说明大空洞被切碎",
        before, after.chunks
    );

    let _ = dev.destroy_buffer(small);
    let _ = dev.destroy_buffer(mid);
    let _ = dev.destroy_buffer(mx);
    let _ = dev.destroy_buffer(my);
}

// ---------------------------------------------------------------- 三值 / 1 bit / int8

/// 把 trit 向量（-1/0/1）打包成 pos/neg 双位平面，每 32 个 trit 一个 u32。
fn pack_trits(trits: &[i8]) -> (Vec<u32>, Vec<u32>) {
    let words = trits.len().div_ceil(32);
    let mut pos = vec![0u32; words];
    let mut neg = vec![0u32; words];
    for (k, &t) in trits.iter().enumerate() {
        let word = k / 32;
        let bit = 1u32 << (k % 32);
        if t > 0 {
            pos[word] |= bit;
        } else if t < 0 {
            neg[word] |= bit;
        }
    }
    (pos, neg)
}

#[test]
fn trit_dot_matches_cpu() {
    let _g = gpu();
    let dev = dev();

    let n = 32 * 1024;
    let mut state = 0x1234_5678u64;
    let mut next_trit = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        match (state >> 33) % 3 {
            0 => 1i8,
            1 => -1,
            _ => 0,
        }
    };
    let a: Vec<i8> = (0..n).map(|_| next_trit()).collect();
    let b: Vec<i8> = (0..n).map(|_| next_trit()).collect();
    let expect: i32 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i32) * (*y as i32))
        .sum();

    let (ap, an) = pack_trits(&a);
    let (bp, bn) = pack_trits(&b);
    let words = ap.len();

    let b_ap = buf_u32(&dev, &ap);
    let b_an = buf_u32(&dev, &an);
    let b_bp = buf_u32(&dev, &bp);
    let b_bn = buf_u32(&dev, &bn);
    let b_out = dev.create_buffer(words * 4).expect("分配 out");

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(TRIT_DOT_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 5],
    };
    let pipe = dev.compile(&kernel).expect("编译 trit_dot");
    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[b_ap, b_an, b_bp, b_bn, b_out], groups)
        .expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(b_out).expect("回读");
    let got: i32 = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .sum();
    assert_eq!(got, expect, "三值点积与 CPU 参考不一致");
}

#[test]
fn bit_hamming_matches_cpu() {
    let _g = gpu();
    let dev = dev();

    let words = 4096usize;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let a: Vec<u32> = (0..words).map(|_| next()).collect();
    let b: Vec<u32> = (0..words).map(|_| next()).collect();
    let expect: u32 = a.iter().zip(&b).map(|(x, y)| (x ^ y).count_ones()).sum();

    let ba = buf_u32(&dev, &a);
    let bb = buf_u32(&dev, &b);
    let bo = dev.create_buffer(words * 4).expect("分配 out");

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(BIT_HAMMING_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译 bit_hamming");
    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(bo).expect("回读");
    let got: u32 = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .sum();
    assert_eq!(got, expect, "汉明距离与 CPU 参考不一致");
}

/// 按 4 个一组把 int8 打包进 u32（dp4a 布局）。
fn pack_int8x4(v: &[i8]) -> Vec<u32> {
    v.chunks_exact(4)
        .map(|c| {
            (c[0] as u8 as u32)
                | ((c[1] as u8 as u32) << 8)
                | ((c[2] as u8 as u32) << 16)
                | ((c[3] as u8 as u32) << 24)
        })
        .collect()
}

#[test]
fn int8_dot_matches_cpu() {
    let _g = gpu();
    let dev = dev();

    let words = 4096usize;
    let n = words * 4;
    let mut state = 0xDEAD_BEEF_CAFE_1234u64;
    let mut next_i8 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (((state >> 33) % 255) as i32 - 127) as i8
    };
    let a: Vec<i8> = (0..n).map(|_| next_i8()).collect();
    let b: Vec<i8> = (0..n).map(|_| next_i8()).collect();
    let expect: i32 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i32) * (*y as i32))
        .sum();

    let ba = buf_u32(&dev, &pack_int8x4(&a));
    let bb = buf_u32(&dev, &pack_int8x4(&b));
    let bo = dev.create_buffer(words * 4).expect("分配 out");

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(INT8_DOT_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let pipe = dev.compile(&kernel).expect("编译 int8_dot");
    let groups = [(words as u32).div_ceil(256), 1, 1];
    dev.dispatch(pipe, &[ba, bb, bo], groups).expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(bo).expect("回读");
    let got: i32 = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .sum();
    assert_eq!(got, expect, "int8 点积与 CPU 参考不一致");
}

// ---------------------------------------------------------------- 真实负载：FC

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

#[test]
fn fc_matches_cpu() {
    let _g = gpu();
    let dev = dev();

    // rows 必须是 4 的倍数（kernel 每线程处理 4 行）
    let (rows, cols, words, batch) = (64usize, 96usize, 3usize, 2usize);
    let mut state = 0x5EED_1234_5678_9ABCu64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };

    let z: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.01).sin()).collect();
    let pos: Vec<u32> = (0..rows * words).map(|_| next_u32()).collect();
    // neg 与 pos 互斥（同一 trit 不能既是 +1 又是 -1）
    let neg: Vec<u32> = pos.iter().map(|p| next_u32() & !p).collect();
    let scale: Vec<f32> = (0..rows).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let bias: Vec<f32> = (0..rows).map(|i| (i % 5) as f32 * 0.05).collect();

    let expect = cpu_fc(&z, &pos, &neg, &scale, &bias, rows, cols, words, batch);

    let b_z = buf_f32(&dev, &z);
    let b_pos = buf_u32(&dev, &pos);
    let b_neg = buf_u32(&dev, &neg);
    let b_scale = buf_f32(&dev, &scale);
    let b_bias = buf_f32(&dev, &bias);
    let b_out = dev.create_buffer(batch * rows * 4).expect("分配 out");
    let params: Vec<u32> = vec![rows as u32, cols as u32, words as u32, batch as u32];
    let b_params = buf_u32(&dev, &params);

    let kernel = Kernel {
        source: KernelSource::SpirV(spv_words(FC_SPV)),
        entry: "main".to_string(),
        workgroup: [128, 1, 1],
        bindings: vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Uniform,
        ],
    };
    let pipe = dev.compile(&kernel).expect("编译 FC");

    // 每线程 4 行 → 总线程数 = batch * (rows/4)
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
    assert_eq!(
        diff, 0,
        "FC 与 CPU 参考不一致：{diff} 个元素，最大误差 {max_err:.3e}"
    );
}
