//! 形状与参数组合测试：验证 kernel 在不同规模/非对齐长度/边界尺寸下都正确。
//!
//! 分四组：
//!   - `vector_add`：n = 1 / 2 / 255 / 256 / 257 / 1000 / 65536 / 1M
//!     （覆盖「小于一个 workgroup」「非 256 倍数」「跨多个 workgroup」）
//!   - `conv_tiled`：h/w 变化、非方形、cout=64（blocks=2）、batch=2
//!   - `fc`：rows/cols/words/batch 各取不同值
//!   - `swd`：rows=1（最小）、rows=2048（workgroup 上限）、nproj=1（单列）

use std::sync::Mutex;

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource, download_f32, upload_f32};
use gpulib_vulkan::VulkanDevice;

const VECTOR_ADD_SPV: &[u8] = include_bytes!("../../../kernels/vector_add.spv");
const CONV_TILED_SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");
const FC_SPV: &[u8] = include_bytes!("../../../kernels/fc.spv");
const SWD_SORT_SPV: &[u8] = include_bytes!("../../../kernels/swd_sort.spv");
const SWD_DIFF_SPV: &[u8] = include_bytes!("../../../kernels/swd_diff.spv");

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn dev() -> VulkanDevice {
    VulkanDevice::new().expect("创建 Vulkan 设备")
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

// ---------------------------------------------------------------- vector_add 各种 n

fn run_vector_add(dev: &VulkanDevice, n: usize) {
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
    let expect: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

    let ba = buf_f32(dev, &a);
    let bb = buf_f32(dev, &b);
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

    let got = download_f32(dev, bo).expect("回读");
    assert_eq!(got.len(), n, "n={n} 回读长度");
    let mut diff = 0usize;
    for (g, e) in got.iter().zip(&expect) {
        if (g - e).abs() > 1e-6 {
            diff += 1;
        }
    }
    assert_eq!(diff, 0, "n={n} 时有 {diff} 个元素超差");
}

#[test]
fn vector_add_various_lengths() {
    let _g = gpu();
    let dev = dev();
    for n in [1usize, 2, 255, 256, 257, 1000, 65_536, 1_000_000] {
        run_vector_add(&dev, n);
    }
}

// ---------------------------------------------------------------- conv_tiled 多尺寸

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
                            let iy = (oy + tap / 3 + 1) / 2;
                            let ix = (ox + tap % 3 + 1) / 2;
                            if iy >= 1 && iy - 1 < ih && ix >= 1 && ix - 1 < iw {
                                let v = inp[((b * cin + c) * ih + (iy - 1)) * iw + (ix - 1)];
                                let k = c * 9 + tap;
                                let wb = (c / 16) * 36 + k / 4;
                                let word = wgt[oc * words + wb];
                                let wv = ((word >> (8 * (k % 4))) & 0xff) as u8 as i8 as f32;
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

fn run_conv(dev: &VulkanDevice, cin: usize, cout: usize, h: usize, w: usize, batch: usize) {
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9;

    let mut state = 0xC0FF_EE12_3456_789Au64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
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

    let b_inp = buf_f32(dev, &inp);
    let b_wgt = buf_u32(dev, &wgt);
    let b_scale = buf_f32(dev, &scale);
    let b_bias = buf_f32(dev, &bias);
    let b_ga = buf_f32(dev, &ga);
    let b_gb = buf_f32(dev, &gb);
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
    let b_params = buf_u32(dev, &params);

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

    // 与 kernel 内部的 workgroup 划分保持一致。
    let tn = h.min(16);
    let ppr = tn / 8;
    let ocg = 128 / (tn * ppr);
    let oc_per = ocg * 8;
    let blocks = cout / oc_per;
    let tpr = w / tn;
    let per_img = tpr * (h / tn) * blocks;
    assert!(per_img > 0, "per_img 计算异常：{per_img}");

    dev.dispatch(
        pipe,
        &[b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params],
        [(per_img * batch) as u32, 1, 1],
    )
    .expect("派发");
    dev.sync().expect("同步");

    let got = download_f32(dev, b_out).expect("回读");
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
        "conv cin={cin} cout={cout} h={h} w={w} batch={batch}｜{diff} 个不一致，最大误差 {max_err:.3e}"
    );
}

#[test]
fn conv_tiled_various_shapes() {
    let _g = gpu();
    let dev = dev();
    for (cin, cout, h, w, batch) in [
        (16usize, 32usize, 16usize, 16usize, 1usize), // 基准
        (16, 32, 32, 32, 1),                          // h/w 翻倍（tile 2×2）
        (16, 32, 16, 48, 1),                          // 非方形（tpr=3）
        (16, 64, 16, 16, 1),                          // cout=64 → blocks=2
        (16, 32, 16, 16, 2),                          // batch=2
    ] {
        run_conv(&dev, cin, cout, h, w, batch);
    }
}

// ---------------------------------------------------------------- fc 多形状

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

fn run_fc(dev: &VulkanDevice, rows: usize, cols: usize, words: usize, batch: usize) {
    let mut state = 0x5EED_1234_5678_9ABCu64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let z: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.01).sin()).collect();
    let pos: Vec<u32> = (0..rows * words).map(|_| next_u32()).collect();
    let neg: Vec<u32> = pos.iter().map(|p| next_u32() & !p).collect();
    let scale: Vec<f32> = (0..rows).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let bias: Vec<f32> = (0..rows).map(|i| (i % 5) as f32 * 0.05).collect();

    let expect = cpu_fc(&z, &pos, &neg, &scale, &bias, rows, cols, words, batch);

    let b_z = buf_f32(dev, &z);
    let b_pos = buf_u32(dev, &pos);
    let b_neg = buf_u32(dev, &neg);
    let b_scale = buf_f32(dev, &scale);
    let b_bias = buf_f32(dev, &bias);
    let b_out = dev.create_buffer(batch * rows * 4).expect("分配 out");
    let params: Vec<u32> = vec![rows as u32, cols as u32, words as u32, batch as u32];
    let b_params = buf_u32(dev, &params);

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
    let total = batch * (rows / 4);
    dev.dispatch(
        pipe,
        &[b_z, b_pos, b_neg, b_scale, b_bias, b_out, b_params],
        [(total as u32).div_ceil(128), 1, 1],
    )
    .expect("派发");
    dev.sync().expect("同步");

    let got = download_f32(dev, b_out).expect("回读");
    let mut diff = 0usize;
    for (g, e) in got.iter().zip(&expect) {
        if (g - e).abs() > 1e-4 {
            diff += 1;
        }
    }
    assert_eq!(
        diff, 0,
        "fc rows={rows} cols={cols} words={words} batch={batch}｜{diff} 个不一致"
    );
}

#[test]
fn fc_various_shapes() {
    let _g = gpu();
    let dev = dev();
    for (rows, cols, words, batch) in [
        (64usize, 96usize, 3usize, 2usize), // 基准
        (128, 64, 2, 1),                    // 更多行、更少列
        (4, 32, 1, 4),                      // 最少行（每线程 4 行）、多 batch
    ] {
        run_fc(&dev, rows, cols, words, batch);
    }
}

// ---------------------------------------------------------------- swd 边界

fn cpu_sort_col(x: &[f32], rows: usize, nproj: usize, col: usize) -> (Vec<f32>, Vec<u32>) {
    let mut pairs: Vec<(f32, u32)> = (0..rows).map(|i| (x[i * nproj + col], i as u32)).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("数据不含 NaN"));
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

fn run_swd(dev: &VulkanDevice, rows: usize, nproj: usize) {
    let count = 7.0f32;
    let total = rows * nproj;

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

    let bx_p = buf_f32(dev, &px);
    let bx_q = buf_f32(dev, &qx);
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
        dev.upload(b, &sort_params).expect("上传");
        b
    };

    let mut diff_params = Vec::with_capacity(16);
    diff_params.extend_from_slice(&(rows as u32).to_le_bytes());
    diff_params.extend_from_slice(&(nproj as u32).to_le_bytes());
    diff_params.extend_from_slice(&count.to_bits().to_le_bytes());
    diff_params.extend_from_slice(&0u32.to_le_bytes());
    let b_diff_params = {
        let b = dev.create_buffer(16).expect("分配 diff params");
        dev.upload(b, &diff_params).expect("上传");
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

    let gpu_sp = download_f32(dev, bs_p).expect("回读 sp");
    let gpu_ip = download_f32(dev, bip_p).expect("回读 ip");
    let gpu_dp = download_f32(dev, bdp).expect("回读 dp");

    // CPU 参考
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
    for col in 0..nproj {
        for i in 0..rows {
            cpu_dp[cpu_ip[col * rows + i] as usize * nproj + col] =
                2.0 * (cpu_sp[col * rows + i] - cpu_sq[col * rows + i]) / count;
        }
    }

    let mut bad_s = 0usize;
    let mut bad_ip = 0usize;
    let mut max_dp = 0.0f32;
    for i in 0..total {
        if gpu_sp[i].to_bits() != cpu_sp[i].to_bits() {
            bad_s += 1;
        }
        if gpu_ip[i] as u32 != cpu_ip[i] {
            bad_ip += 1;
        }
        max_dp = max_dp.max((gpu_dp[i] - cpu_dp[i]).abs());
    }
    assert_eq!(
        bad_s, 0,
        "rows={rows} nproj={nproj} 排序值不一致 {bad_s} 个"
    );
    assert_eq!(
        bad_ip, 0,
        "rows={rows} nproj={nproj} 索引不一致 {bad_ip} 个"
    );
    assert!(max_dp < 1e-5, "rows={rows} nproj={nproj} dp 误差 {max_dp}");
}

#[test]
fn swd_boundary_shapes() {
    let _g = gpu();
    let dev = dev();
    for (rows, nproj) in [
        (1usize, 1usize), // 最小
        (1, 64),          // 单行多列
        (2048, 1),        // workgroup 上限、单列
        (2048, 8),        // workgroup 上限、多列
        (2, 3),           // 小尺寸、奇数
    ] {
        run_swd(&dev, rows, nproj);
    }
}
