//! GEMM：单行版 vs split-K（K 切 S=4 段，两次 dispatch：主 + 归约）。
//!
//! 这是 GEMM 唯一「提高」并行度的方向——其余三条路（shared memory、线程粗化、
//! 寄存器级）都在降低并行度，全部为负。
//!
//! 关键：并行度从 M=4096 提到 M×S=16384，但代价是多一次归约。归约数据量
//! M×batch×S×4B = 4 MB，按 900 GB/s 约 5 µs，相对 1.4 ms 可忽略。

use gpulib_core::{BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const GEMM_FULL_SPV: &[u8] = include_bytes!("../../../kernels/gemm_trit_batch.spv");
const SPLITK_PARTIAL_SPV: &[u8] = include_bytes!("../../../kernels/splitk_partial.spv");
const SPLITK_REDUCE_SPV: &[u8] = include_bytes!("../../../kernels/splitk_reduce.spv");

const S: usize = 4; // 必须与 kernel 里的 S 一致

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
    b.extend_from_slice(&s.to_le_bytes()); // pad 字段复用为 S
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

    let (m, k) = (4096usize, 4096usize);
    let words = k / 16;
    let trit_words = m * words;

    let mut seed = 0xAB12_CD34_EF56_7890u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let w: Vec<u32> = (0..trit_words).map(|_| next()).collect();
    let b_w = dev.create_buffer(trit_words * 4).expect("w");
    dev.upload(b_w, &u32s_bytes(&w)).expect("上传 w");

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
        .expect("编译 split-K 主");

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

    // ---- 正确性（batch=16，小规模）----
    {
        let batch = 16usize;
        let x: Vec<u32> = (0..batch * words).map(|_| next()).collect();
        let b_x = dev.create_buffer(batch * words * 4).expect("x");
        dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
        let b_y1 = dev.create_buffer(m * batch * 4).expect("y1");
        let b_y2 = dev.create_buffer(m * batch * 4).expect("y2");
        let b_part = dev.create_buffer(m * batch * S * 4).expect("partial");
        let b_p = params_buf(&dev, m as u32, k as u32, batch as u32, S as u32);

        let g_full = [(m as u32).div_ceil(256), 1, 1];
        let g_part = [((m * S) as u32).div_ceil(256), 1, 1];
        let g_red = [((m * batch) as u32).div_ceil(256), 1, 1];

        dev.dispatch(pipe_full, &[b_w, b_x, b_y1, b_p], g_full)
            .expect("派发单行");
        dev.dispatch(pipe_partial, &[b_w, b_x, b_part, b_p], g_part)
            .expect("派发 split-K");
        dev.dispatch(pipe_reduce, &[b_part, b_y2, b_p], g_red)
            .expect("派发归约");
        dev.sync().expect("同步");

        let y1: Vec<i32> = dev
            .download(b_y1)
            .expect("回读1")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let y2: Vec<i32> = dev
            .download(b_y2)
            .expect("回读2")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let bad = y1.iter().zip(&y2).filter(|(a, b)| a != b).count();
        println!("\n正确性：{} 个输出，不一致 {bad} 个", y1.len());
        assert_eq!(bad, 0, "split-K 结果与单行版不一致");
    }

    // ---- 性能 ----
    println!(
        "\nGEMM M={m} K={k}｜权重 {:.1} MB",
        trit_words as f64 * 4.0 / 1e6
    );
    println!("\n  S  | batch | 单行版    | split-K   | 提升   | split-K GMAC/s");
    println!("  ---|-------|-----------|-----------|--------|---------------");

    for &s in &[1usize, 2, 4, 8, 16] {
        for &batch in &[64usize] {
            let x = vec![0xAAAA_AAAAu32; batch * words];
            let b_x = dev.create_buffer(batch * words * 4).expect("x");
            dev.upload(b_x, &u32s_bytes(&x)).expect("上传 x");
            let b_y = dev.create_buffer(m * batch * 4).expect("y");
            // partial 按最大 S 分配，避免反复创建
            let b_part = dev.create_buffer(m * batch * 16 * 4).expect("partial");
            let b_p = params_buf(&dev, m as u32, k as u32, batch as u32, s as u32);

            let g_full = [(m as u32).div_ceil(256), 1, 1];
            let g_part = [((m * s) as u32).div_ceil(256), 1, 1];
            let g_red = [((m * batch) as u32).div_ceil(256), 1, 1];

            let t_full = bench(10, || {
                dev.dispatch(pipe_full, &[b_w, b_x, b_y, b_p], g_full)
                    .expect("派发");
                dev.sync().expect("同步");
            });
            let t_split = bench(10, || {
                dev.dispatch(pipe_partial, &[b_w, b_x, b_part, b_p], g_part)
                    .expect("派发主");
                dev.dispatch(pipe_reduce, &[b_part, b_y, b_p], g_red)
                    .expect("派发归约");
                dev.sync().expect("同步");
            });

            let macs = (m * k * batch) as f64;
            println!(
                "  {:>2} | {:>5} | {:>6.3} ms | {:>6.3} ms | {:>5.2}× | {:>13.0}",
                s,
                batch,
                t_full * 1e3,
                t_split * 1e3,
                t_full / t_split,
                macs / t_split / 1e9
            );
        }
    }

    println!("\n  参照：不读激活的上限约 1658 GMAC/s");
}
