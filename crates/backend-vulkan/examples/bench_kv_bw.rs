//! 三进制 KV cache 的带宽收益：纯读取对比。
//!
//! 典型 KV cache 规模：32 层 × 32 头 × 2048 seq × 128 dim = 2.68 亿元素。
//!   fp16   ：536 MB
//!   int8   ：268 MB
//!   trit   ：67 MB（2 bit/元素）
//!
//! 本 bench 只测「读 + 归约」，剥离 attention 的算术，回答一个问题：
//! **三进制 KV 的 8× 数据量优势，在真实 KV 规模下能兑现多少时间优势。**
//!
//! 注意：这里用 int8 作对照（8 bit/元素），是保守口径。真实 fp16 KV 是 16 bit，
//! 所以实际相对收益应接近 8× 而非 4×。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const SUM_I8_SPV: &[u8] = include_bytes!("../../../kernels/sum_i8.spv");
const SUM_TRIT_SPV: &[u8] = include_bytes!("../../../kernels/sum_trit.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, n: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&n.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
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

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // KV cache 规模
    let elements = 268_435_456usize; // 2.68 亿
    let i8_words = elements / 4;
    let trit_words = elements / 32;
    let i8_bytes = i8_words * 4;
    let trit_bytes = trit_words * 4 * 2; // pos + neg

    println!(
        "\nKV cache 规模：{:.1} 亿元素（32 层 × 32 头 × 2048 seq × 128 dim）",
        elements as f64 / 1e8
    );
    println!("  int8（对照，真实 fp16 是它的 2 倍）: {:.0} MB", i8_bytes as f64 / 1e6);
    println!("  trit（2 bit/元素）               : {:.0} MB", trit_bytes as f64 / 1e6);

    // ---- int8 ----
    let b_i8 = dev.create_buffer(i8_bytes).expect("i8 缓冲");
    let i8_data = vec![0x0101_0101u32; i8_words];
    dev.upload(b_i8, &u32s_bytes(&i8_data)).expect("上传 i8");
    let b_i8_out = dev.create_buffer(i8_words * 4).expect("i8 out");
    let b_i8_p = params_buf(&dev, i8_words as u32);

    let pipe_i8 = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SUM_I8_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 sum_i8");

    let g_i8 = [(i8_words as u32).div_ceil(256), 1, 1];
    // 单次口径
    let t_i8_1 = bench(10, || {
        dev.dispatch(pipe_i8, &[b_i8, b_i8_out, b_i8_p], g_i8)
            .expect("派发");
        dev.sync().expect("同步");
    });
    // 批处理口径（摊掉提交开销）
    let n = 32usize;
    let t_i8_32 = bench(10, || {
        for _ in 0..n {
            dev.dispatch(pipe_i8, &[b_i8, b_i8_out, b_i8_p], g_i8)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) / n as f64;

    // ---- trit ----
    let b_pos = dev.create_buffer(trit_words * 4).expect("pos");
    let b_neg = dev.create_buffer(trit_words * 4).expect("neg");
    let pos = vec![0x5555_5555u32; trit_words];
    let neg = vec![0xAAAA_AAAAu32; trit_words];
    dev.upload(b_pos, &u32s_bytes(&pos)).expect("上传 pos");
    dev.upload(b_neg, &u32s_bytes(&neg)).expect("上传 neg");
    let b_trit_out = dev.create_buffer(trit_words * 4).expect("trit out");
    let b_trit_p = params_buf(&dev, trit_words as u32);

    let pipe_trit = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SUM_TRIT_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 sum_trit");

    let g_trit = [(trit_words as u32).div_ceil(256), 1, 1];
    let t_trit_1 = bench(10, || {
        dev.dispatch(pipe_trit, &[b_pos, b_neg, b_trit_out, b_trit_p], g_trit)
            .expect("派发");
        dev.sync().expect("同步");
    });
    let t_trit_32 = bench(10, || {
        for _ in 0..n {
            dev.dispatch(pipe_trit, &[b_pos, b_neg, b_trit_out, b_trit_p], g_trit)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) / n as f64;

    let bw = |bytes: usize, t: f64| bytes as f64 / t / 1e9;

    println!("\n  「单次」口径（含约 60 µs 提交开销）");
    println!(
        "    int8 {:.0} MB：{:>7.3} ms｜{:>6.1} GB/s",
        i8_bytes as f64 / 1e6,
        t_i8_1 * 1e3,
        bw(i8_bytes, t_i8_1)
    );
    println!(
        "    trit {:.0} MB：{:>7.3} ms｜{:>6.1} GB/s",
        trit_bytes as f64 / 1e6,
        t_trit_1 * 1e3,
        bw(trit_bytes, t_trit_1)
    );
    println!("    时间比 {:.2}×", t_i8_1 / t_trit_1);

    println!("\n  「批处理 N={n}」口径（摊掉提交开销）");
    println!(
        "    int8：{:>7.3} ms｜{:>6.1} GB/s",
        t_i8_32 * 1e3,
        bw(i8_bytes, t_i8_32)
    );
    println!(
        "    trit：{:>7.3} ms｜{:>6.1} GB/s",
        t_trit_32 * 1e3,
        bw(trit_bytes, t_trit_32)
    );
    println!(
        "    时间比 {:.2}×（数据量比 {:.2}×）",
        t_i8_32 / t_trit_32,
        i8_bytes as f64 / trit_bytes as f64
    );

    println!(
        "\n  换算到真实 fp16 KV：fp16 是 int8 的 2 倍数据量，\n  所以 trit vs fp16 的理论时间比应在 {:.1}× ~ {:.1}× 之间",
        t_i8_32 / t_trit_32,
        (t_i8_32 / t_trit_32) * 2.0
    );
}
