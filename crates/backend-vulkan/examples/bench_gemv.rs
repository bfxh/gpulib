//! 完整 GEMV 对比：`y = W·x`，int8 权重 vs 三值位平面权重。
//!
//! 与 `bench_trit_bw` 的区别：那个只做「读 + 归约」，这个是真的矩阵-向量乘
//! （含激活读取、乘加、输出写回），更接近推理里的 decode 阶段。
//!
//! 计算量相同（M×K 次乘加），权重数据量差 4×（int8 8 bit vs trit 2 bit）。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMV_I8_SPV: &[u8] = include_bytes!("../../../kernels/gemv_i8.spv");
const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_TRIT_IW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_iw.spv");
const GEMV_TRIT_SW_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_sw.spv");
const GEMV_TRIT_TILE_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit_tile.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, m: u32, k: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&m.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    let buf = dev.create_buffer(16).expect("分配 params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

fn bench<F: Fn()>(iters: usize, f: F) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // GEMV 形状：M 个输出、K 个输入（decode 场景 batch=1）
    let (m, k) = (4096usize, 4096usize);
    let params = m * k;

    // ---------------- int8 版 ----------------
    let i8_words = params / 4;
    let i8_bytes = i8_words * 4;
    let wgt_i8 = vec![0x0101_0101u32; i8_words]; // 每个 int8 = 1
    let raw_i8: Vec<u8> = wgt_i8.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_wgt_i8 = dev.create_buffer(i8_bytes).expect("分配权重");
    dev.upload(b_wgt_i8, &raw_i8).expect("上传权重");
    let x_f32 = vec![1.0f32; k];
    let b_x_f32 = dev.create_buffer(k * 4).expect("分配 x");
    let raw_x: Vec<u8> = x_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    dev.upload(b_x_f32, &raw_x).expect("上传 x");
    let b_y_f32 = dev.create_buffer(m * 4).expect("分配 y");
    let b_p_i8 = params_buf(&dev, m as u32, k as u32);

    let i8_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_i8");
    let groups_i8 = [(m as u32).div_ceil(256), 1, 1];
    let t_i8 = bench(10, || {
        dev.dispatch(
            i8_pipe,
            &[b_wgt_i8, b_x_f32, b_y_f32, b_p_i8],
            groups_i8,
        )
        .expect("派发 int8");
        dev.sync().expect("同步");
    });

    // ---------------- 三值版 ----------------
    let trit_words = params / 32;
    let trit_bytes = trit_words * 4 * 2; // pos + neg
    let wpos = vec![0x5555_5555u32; trit_words]; // 偶数位为 +1
    let wneg = vec![0u32; trit_words];
    let raw_pos: Vec<u8> = wpos.iter().flat_map(|x| x.to_le_bytes()).collect();
    let raw_neg: Vec<u8> = wneg.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_wpos = dev.create_buffer(trit_words * 4).expect("分配 wpos");
    let b_wneg = dev.create_buffer(trit_words * 4).expect("分配 wneg");
    dev.upload(b_wpos, &raw_pos).expect("上传 wpos");
    dev.upload(b_wneg, &raw_neg).expect("上传 wneg");

    let x_words = k / 32;
    let xpos = vec![0x5555_5555u32; x_words];
    let xneg = vec![0u32; x_words];
    let raw_xp: Vec<u8> = xpos.iter().flat_map(|x| x.to_le_bytes()).collect();
    let raw_xn: Vec<u8> = xneg.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_xpos = dev.create_buffer(x_words * 4).expect("分配 xpos");
    let b_xneg = dev.create_buffer(x_words * 4).expect("分配 xneg");
    dev.upload(b_xpos, &raw_xp).expect("上传 xpos");
    dev.upload(b_xneg, &raw_xn).expect("上传 xneg");

    let b_y_i32 = dev.create_buffer(m * 4).expect("分配 y");
    let b_p_trit = params_buf(&dev, m as u32, k as u32);

    let trit_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_SPV)),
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
        })
        .expect("编译 gemv_trit");
    let groups_trit = [(m as u32).div_ceil(256), 1, 1];
    let t_trit = bench(10, || {
        dev.dispatch(
            trit_pipe,
            &[b_wpos, b_wneg, b_xpos, b_xneg, b_y_i32, b_p_trit],
            groups_trit,
        )
        .expect("派发 trit");
        dev.sync().expect("同步");
    });

    // ---------------- 交错存储版（pos/neg 同 word）----------------
    let iw_words = params / 16; // 每 word 16 个 trit
    let iw_bytes = iw_words * 4;
    // 交错编码：偶数位 = pos，奇数位 = neg。0xAA.. 表示偶数位为 1（每个 trit = +1）。
    let wiw = vec![0xAAAA_AAAAu32; iw_words];
    let raw_iw: Vec<u8> = wiw.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_wiw = dev.create_buffer(iw_bytes).expect("分配交错权重");
    dev.upload(b_wiw, &raw_iw).expect("上传交错权重");
    let xiw = vec![0xAAAA_AAAAu32; k / 16];
    let raw_xiw: Vec<u8> = xiw.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_xiw = dev.create_buffer((k / 16) * 4).expect("分配交错 x");
    dev.upload(b_xiw, &raw_xiw).expect("上传交错 x");
    let b_y_iw = dev.create_buffer(m * 4).expect("分配 y");
    let b_p_iw = params_buf(&dev, m as u32, k as u32);

    let iw_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_IW_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_trit_iw");
    let t_iw = bench(10, || {
        dev.dispatch(iw_pipe, &[b_wiw, b_xiw, b_y_iw, b_p_iw], groups_i8)
            .expect("派发交错版");
        dev.sync().expect("同步");
    });

    // ---------------- swizzle 布局（32 行一组转置）----------------
    let words_k = k / 16;
    let mut wsw = vec![0u32; iw_words];
    for mm in 0..m {
        let mg = mm / 32;
        let ml = mm % 32;
        for wi in 0..words_k {
            wsw[(mg * words_k + wi) * 32 + ml] = 0xAAAA_AAAAu32;
        }
    }
    let raw_sw: Vec<u8> = wsw.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b_wsw = dev.create_buffer(iw_bytes).expect("分配 swizzle 权重");
    dev.upload(b_wsw, &raw_sw).expect("上传 swizzle 权重");
    let b_y_sw = dev.create_buffer(m * 4).expect("分配 y");
    let b_p_sw = params_buf(&dev, m as u32, k as u32);

    let sw_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_SW_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_trit_sw");
    let t_sw = bench(10, || {
        dev.dispatch(sw_pipe, &[b_wsw, b_xiw, b_y_sw, b_p_sw], groups_i8)
            .expect("派发 swizzle");
        dev.sync().expect("同步");
    });

    // ---------------- workgroup tiling 版 ----------------
    // 复用交错布局的权重（b_wiw）与激活（b_xiw），只换 kernel。
    let b_y_tile = dev.create_buffer(m * 4).expect("分配 y");
    let b_p_tile = params_buf(&dev, m as u32, k as u32);
    let tile_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMV_TRIT_TILE_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 gemv_trit_tile");
    let t_tile = bench(10, || {
        dev.dispatch(tile_pipe, &[b_wiw, b_xiw, b_y_tile, b_p_tile], groups_i8)
            .expect("派发 tiling");
        dev.sync().expect("同步");
    });

    // ---------------- 报告 ----------------
    let bw_i8 = i8_bytes as f64 / t_i8 / 1e9;
    let bw_trit = trit_bytes as f64 / t_trit / 1e9;
    let bw_iw = iw_bytes as f64 / t_iw / 1e9;
    let bw_sw = iw_bytes as f64 / t_sw / 1e9;
    let bw_tile = iw_bytes as f64 / t_tile / 1e9;

    println!(
        "\nGEMV M={m} K={k}（{} 万次乘加，batch=1）",
        params / 10_000
    );
    println!(
        "  int8（权重 {:>5.1} MB）：{:>7.3} ms｜{:>6.1} GB/s",
        i8_bytes as f64 / 1e6,
        t_i8 * 1e3,
        bw_i8
    );
    println!(
        "  trit 双数组（{:>5.1} MB）：{:>7.3} ms｜{:>6.1} GB/s",
        trit_bytes as f64 / 1e6,
        t_trit * 1e3,
        bw_trit
    );
    println!(
        "  trit 交错（{:>5.1} MB）：{:>7.3} ms｜{:>6.1} GB/s",
        iw_bytes as f64 / 1e6,
        t_iw * 1e3,
        bw_iw
    );
    println!(
        "  trit swizzle（{:>5.1} MB）：{:>7.3} ms｜{:>6.1} GB/s",
        iw_bytes as f64 / 1e6,
        t_sw * 1e3,
        bw_sw
    );
    println!(
        "  trit tiling（{:>5.1} MB）：{:>7.3} ms｜{:>6.1} GB/s",
        iw_bytes as f64 / 1e6,
        t_tile * 1e3,
        bw_tile
    );
    println!(
        "\n  数据量比 {:.2}×｜双数组 {:.2}×｜交错 {:.2}×｜swizzle {:.2}×｜tiling {:.2}×",
        i8_bytes as f64 / trit_bytes as f64,
        t_i8 / t_trit,
        t_i8 / t_iw,
        t_i8 / t_sw,
        t_i8 / t_tile
    );
}
