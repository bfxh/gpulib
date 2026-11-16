//! split-K 的形状普适性：不同 M/K 下 2.80× 是否仍然成立。
//!
//! 两个反向压力：
//!   - M 变小 → 并行度更低 → split-K 的相对收益应该更大
//!   - K 变小 → 每段 word 数变少 → 循环开销与归约开销占比上升
//!
//! 约束：S 必须整除 words = K/16。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_FULL_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const SPLITK_PARTIAL_SPV: &[u8] = include_bytes!("../../../kernels/splitk_partial.spv");
const SPLITK_REDUCE_SPV: &[u8] = include_bytes!("../../../kernels/splitk_reduce.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn params_buf(dev: &VulkanDevice, m: u32, k: u32, batch: u32, s: u32) -> Buffer {
    let mut b = Vec::with_capacity(16);
    b.extend_from_slice(&m.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&batch.to_le_bytes());
    b.extend_from_slice(&s.to_le_bytes());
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

    let pipe_full = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(GEMM_FULL_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译单行版");

    let pipe_partial = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SPLITK_PARTIAL_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译主 kernel");

    let pipe_reduce = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SPLITK_REDUCE_SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译归约");

    let batch = 64usize;
    let shapes = [
        (4096usize, 4096usize),
        (1024, 4096),
        (512, 4096),
        (4096, 2048),
        (4096, 1024),
    ];

    println!("\nbatch={batch}｜「线程数」= M（单行版）或 M×S（split-K）");
    println!("\n   M    K  | words |  S | 单行版    | split-K   | 提升   | 线程数");
    println!("  --------|-------|---|-----------|-----------|--------|--------");

    for &(m, k) in &shapes {
        let words = k / 16;
        let trit_words = m * words;

        // 权重（每形状重新造，避免越界）
        let w = vec![0xAAAA_AAAAu32; trit_words];
        let b_w = dev.create_buffer(trit_words * 4).expect("w");
        dev.upload(b_w, &u32s_bytes(&w)).expect("上传 w");

        let x = vec![0xAAAA_AAAAu32; batch * words];
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");

        let b_y = dev.create_buffer(m * batch * 4).expect("y");
        // partial 按最大 S（16）分配
        let b_part = dev.create_buffer(m * batch * 16 * 4).expect("partial");

        let g_full = [(m as u32).div_ceil(256), 1, 1];

        // 单行版基准（每个形状测一次）
        let b_p1 = params_buf(&dev, m as u32, k as u32, batch as u32, 1);
        let t_full = bench(10, || {
            dev.dispatch(pipe_full, &[b_w, b_x, b_y, b_p1], g_full)
                .expect("派发");
            dev.sync().expect("同步");
        });

        for &s in &[1usize, 2, 4, 8, 16] {
            if s > 1 && words % s != 0 {
                continue; // S 必须整除 words
            }
            let b_p = params_buf(&dev, m as u32, k as u32, batch as u32, s as u32);
            let g_part = [((m * s) as u32).div_ceil(256), 1, 1];
            let g_red = [((m * batch) as u32).div_ceil(256), 1, 1];

            let t_split = bench(10, || {
                dev.dispatch(pipe_partial, &[b_w, b_x, b_part, b_p], g_part)
                    .expect("派发主");
                dev.dispatch(pipe_reduce, &[b_part, b_y, b_p], g_red)
                    .expect("派发归约");
                dev.sync().expect("同步");
            });

            println!(
                "  {:>4} {:>4} | {:>5} | {:>2} | {:>6.3} ms | {:>6.3} ms | {:>5.2}× | {:>6}",
                m,
                k,
                words,
                s,
                t_full * 1e3,
                t_split * 1e3,
                t_full / t_split,
                m * s
            );
        }
        println!("  --------|-------|---|-----------|-----------|--------|--------");
    }
}
