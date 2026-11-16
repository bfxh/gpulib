//! 基准：整数 ALU 吞吐（dp4a 与 popc），判断三进制路径的底层是否被限速。
//!
//! 背景：gpu-unlock 的逆向文档显示 SS0 寄存器控制 8 个 tensor core 指令的发射率
//! （FFMA/FMLA16/FMLA32/IMLA0-3），SS1 控制 IMLA4。三进制走的是 popc（整数 ALU），
//! **不受 SS0/SS1 影响**。所以本机能测的部分是：ALU 是否正常。
//!
//! 限速 IMLA 的验证需要 Linux + CUDA（本机无 CUDA toolkit，PyTorch 也是 CPU 版）。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::time::Instant;

const INT8_SPV: &[u8] = include_bytes!("../../../kernels/int8_dot.spv");
const HAMMING_SPV: &[u8] = include_bytes!("../../../kernels/bit_hamming.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // ---------------- int8 dp4a：每个 u32 装 4 个 int8，一条指令 4 次乘加 ----------------
    let int8_kernel = Kernel {
        source: KernelSource::SpirV(spv_words(INT8_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let int8_pipe = dev.compile(&int8_kernel).expect("编译 int8_dot");

    println!("\n== int8 dp4a（4 路并行乘加）==");
    for &words in &[1usize << 20, 1 << 22, 1 << 24] {
        let bytes = words * 4;
        let data = vec![1u8; bytes];
        let ba = dev.create_buffer(bytes).expect("分配");
        let bb = dev.create_buffer(bytes).expect("分配");
        let bo = dev.create_buffer(bytes).expect("分配");
        dev.upload(ba, &data).expect("上传");
        dev.upload(bb, &data).expect("上传");
        dev.sync().expect("同步");

        let groups = [(words as u32).div_ceil(256), 1, 1];
        // 预热
        dev.dispatch(int8_pipe, &[ba, bb, bo], groups).expect("派发");
        dev.sync().expect("同步");

        let iters = 20usize;
        let start = Instant::now();
        for _ in 0..iters {
            dev.dispatch(int8_pipe, &[ba, bb, bo], groups).expect("派发");
        }
        dev.sync().expect("同步");
        let secs = start.elapsed().as_secs_f64() / iters as f64;

        // 每个 u32 = 4 次乘加 = 8 FLOP
        let ops = (words * 8) as f64;
        let gops = ops / secs / 1e9;
        let gbs = (bytes * 3) as f64 / secs / 1e9;
        println!(
            "  {:>8} 万 u32：{:.3} ms/次｜{:>7.1} GOPS（dp4a）｜{:>6.1} GB/s",
            words / 10_000,
            secs * 1e3,
            gops,
            gbs
        );
    }

    // ---------------- popc：每个 u32 = 32 个 bit 的汉明距离 ----------------
    let hamming_kernel = Kernel {
        source: KernelSource::SpirV(spv_words(HAMMING_SPV)),
        entry: "main".to_string(),
        workgroup: [256, 1, 1],
        bindings: vec![BindingKind::Storage; 3],
    };
    let hamming_pipe = dev.compile(&hamming_kernel).expect("编译 bit_hamming");

    println!("\n== bit_hamming（popc，三进制点积的核心指令）==");
    for &words in &[1usize << 20, 1 << 22, 1 << 24] {
        let bytes = words * 4;
        let data = vec![0xAAAA_AAAAu32; words];
        let raw: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let ba = dev.create_buffer(bytes).expect("分配");
        let bb = dev.create_buffer(bytes).expect("分配");
        let bo = dev.create_buffer(bytes).expect("分配");
        dev.upload(ba, &raw).expect("上传");
        dev.upload(bb, &raw).expect("上传");
        dev.sync().expect("同步");

        let groups = [(words as u32).div_ceil(256), 1, 1];
        dev.dispatch(hamming_pipe, &[ba, bb, bo], groups).expect("派发");
        dev.sync().expect("同步");

        let iters = 20usize;
        let start = Instant::now();
        for _ in 0..iters {
            dev.dispatch(hamming_pipe, &[ba, bb, bo], groups).expect("派发");
        }
        dev.sync().expect("同步");
        let secs = start.elapsed().as_secs_f64() / iters as f64;

        // 每个 u32：1 次 XOR + 1 次 popc = 32 bit 的距离贡献
        let bits = (words * 32) as f64;
        let gops = bits / secs / 1e9;
        let gbs = (bytes * 3) as f64 / secs / 1e9;
        println!(
            "  {:>8} 万 u32：{:.3} ms/次｜{:>7.1} Gbit/s（popc）｜{:>6.1} GB/s",
            words / 10_000,
            secs * 1e3,
            gops,
            gbs
        );
    }

    println!("\n注：dp4a 走 IMLA/DP 单元（受 SS0 控制），popc 走整数 ALU（不受控制）。");
    println!("    三进制点积 = popc 路径，所以这里测的是「三进制底层是否正常」。");
}
