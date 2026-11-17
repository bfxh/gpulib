//! decode 规模的 QK^T：三进制 KV cache 的带宽优势能否兑现。
//!
//! 场景：单 token decode，Q 是 1×d，K 是 seq×d。
//!   heads=32, seq=32768, d=128 → K cache 共 32×32768×128 = 1.34 亿元素
//!   trit：33.5 MB
//!   int8：134 MB
//! 两者都超出 32 MB 的 L2，所以这是真实的带宽压力测试。
//!
//! 把 32 个 head 拼成一次大 GEMV（M = heads×seq = 1,048,576，K = d = 128），
//! 点积结构与逐 head 计算一致，只是共享了同一个 q——对带宽测量没有影响。
//!
//! 注意这是 decode（Q 只有 1 行）的算术强度：4 MAC/byte，远低于本机平衡点
//! 12 MAC/byte，所以应当受带宽限制。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMV_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/gemv_trit.spv");
const GEMV_I8_SPV: &[u8] = include_bytes!("../../../kernels/gemv_i8.spv");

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
    let buf = dev.create_buffer(16).expect("params");
    dev.upload(buf, &b).expect("上传 params");
    buf
}

fn bench<F: Fn()>(iters: usize, f: F) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // decode QK^T 的规模
    let heads = 32usize;
    let seq = 32768usize;
    let d = 128usize;

    let m = heads * seq; // 1,048,576
    let params = m * d;

    let trit_words = params / 32;
    let trit_bytes = trit_words * 4 * 2; // pos + neg
    let i8_bytes = params; // 每元素 1 字节

    println!(
        "\ndecode QK^T：Q 1×{d}，K {heads} heads × {seq} seq × {d} dim"
    );
    println!("  M = heads×seq = {m}，K = d = {d}");
    println!("  trit 权重：{:.1} MB", trit_bytes as f64 / 1e6);
    println!("  int8 权重：{:.1} MB", i8_bytes as f64 / 1e6);
    println!("  （L2 约 32 MB，两者都超出）");

    // ---- trit ----
    let wpos = vec![0x5555_5555u32; trit_words];
    let wneg = vec![0u32; trit_words];
    let b_wpos = dev.create_buffer(trit_words * 4).expect("wpos");
    let b_wneg = dev.create_buffer(trit_words * 4).expect("wneg");
    dev.upload(b_wpos, &u32s_bytes(&wpos)).expect("上传 wpos");
    dev.upload(b_wneg, &u32s_bytes(&wneg)).expect("上传 wneg");

    let xw = d / 32;
    let xpos = vec![0x5555_5555u32; xw];
    let xneg = vec![0u32; xw];
    let b_xpos = dev.create_buffer(xw * 4).expect("xpos");
    let b_xneg = dev.create_buffer(xw * 4).expect("xneg");
    dev.upload(b_xpos, &u32s_bytes(&xpos)).expect("上传 xpos");
    dev.upload(b_xneg, &u32s_bytes(&xneg)).expect("上传 xneg");

    let b_y_trit = dev.create_buffer(m * 4).expect("y");
    let b_p_trit = params_buf(&dev, m as u32, d as u32);

    let pipe_trit = dev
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

    let g = [(m as u32).div_ceil(256), 1, 1];
    let t_trit_1 = bench(10, || {
        dev.dispatch(
            pipe_trit,
            &[b_wpos, b_wneg, b_xpos, b_xneg, b_y_trit, b_p_trit],
            g,
        )
        .expect("派发");
        dev.sync().expect("同步");
    });
    let n = 16usize;
    let t_trit_n = bench(8, || {
        for _ in 0..n {
            dev.dispatch(
                pipe_trit,
                &[b_wpos, b_wneg, b_xpos, b_xneg, b_y_trit, b_p_trit],
                g,
            )
            .expect("派发");
        }
        dev.sync().expect("同步");
    }) / n as f64;

    // ---- int8 ----
    let w_i8 = vec![0x0101_0101u32; params / 4];
    let b_w_i8 = dev.create_buffer(i8_bytes).expect("w_i8");
    dev.upload(b_w_i8, &u32s_bytes(&w_i8)).expect("上传 w_i8");
    let x_f32 = vec![1.0f32; d];
    let b_x_f32 = dev.create_buffer(d * 4).expect("x_f32");
    dev.upload(b_x_f32, &f32s_bytes(&x_f32)).expect("上传 x");
    let b_y_i8 = dev.create_buffer(m * 4).expect("y_i8");
    let b_p_i8 = params_buf(&dev, m as u32, d as u32);

    let pipe_i8 = dev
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

    let t_i8_1 = bench(10, || {
        dev.dispatch(pipe_i8, &[b_w_i8, b_x_f32, b_y_i8, b_p_i8], g)
            .expect("派发");
        dev.sync().expect("同步");
    });
    let t_i8_n = bench(8, || {
        for _ in 0..n {
            dev.dispatch(pipe_i8, &[b_w_i8, b_x_f32, b_y_i8, b_p_i8], g)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) / n as f64;

    let bw = |bytes: usize, t: f64| bytes as f64 / t / 1e9;

    println!("\n  「单次」口径");
    println!(
        "    trit {:.0} MB：{:>7.3} ms｜{:>6.1} GB/s",
        trit_bytes as f64 / 1e6,
        t_trit_1 * 1e3,
        bw(trit_bytes, t_trit_1)
    );
    println!(
        "    int8 {:.0} MB：{:>7.3} ms｜{:>6.1} GB/s",
        i8_bytes as f64 / 1e6,
        t_i8_1 * 1e3,
        bw(i8_bytes, t_i8_1)
    );
    println!("    时间比 {:.2}×", t_i8_1 / t_trit_1);

    println!("\n  「批处理 N={n}」口径");
    println!(
        "    trit：{:>7.3} ms｜{:>6.1} GB/s",
        t_trit_n * 1e3,
        bw(trit_bytes, t_trit_n)
    );
    println!(
        "    int8：{:>7.3} ms｜{:>6.1} GB/s",
        t_i8_n * 1e3,
        bw(i8_bytes, t_i8_n)
    );
    println!(
        "    时间比 {:.2}×（数据量比 {:.2}×）",
        t_i8_n / t_trit_n,
        i8_bytes as f64 / trit_bytes as f64
    );

    println!(
        "\n  换算到真实 fp16 KV（16 bit，是 int8 的 2 倍）：\n  三进制相对 fp16 的时间比约 {:.1}× ~ {:.1}×",
        t_i8_n / t_trit_n,
        (t_i8_n / t_trit_n) * 2.0
    );
}
