//! 往返可信度验证：生成 → 写出 → 读入 → 改写 → 写出 → 在 GPU 上执行。
//!
//! 这是「编译器能不能用」的底线。`naga` 的 SPIR-V 往返并非无损：实测同一个
//! kernel 从 918 字变成 1106 字，代码还被拆进 3 个 helper 函数。结构变了没关系，
//! 但**算出来的结果必须一模一样**。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_spv_gen::rewrite::{analyze, read_spirv, set_workgroup_size, write_spirv};
use gpulib_spv_gen::{build_trit_gemv_warp, GemvMode};
use gpulib_vulkan::VulkanDevice;

const M: usize = 64;
const K: usize = 4096;
const WORDS: usize = K / 32;

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn roundtrip_kernel_still_correct() {
    let Some(dev) = VulkanDevice::new().ok() else {
        eprintln!("无 Vulkan 设备，跳过");
        return;
    };

    // ---- 数据：随机三值 ----
    let mut seed = 0x51ED_270B_1A2C_3D4Eu64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let w: Vec<i8> = (0..M * K)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let x: Vec<i8> = (0..K)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();

    let mut wpos = vec![0u32; M * WORDS];
    let mut wneg = vec![0u32; M * WORDS];
    for i in 0..M * K {
        let bit = 1u32 << (i % 32);
        match w[i] {
            1 => wpos[i / 32] |= bit,
            -1 => wneg[i / 32] |= bit,
            _ => {}
        }
    }
    let mut xpos = vec![0u32; WORDS];
    let mut xneg = vec![0u32; WORDS];
    for i in 0..K {
        let bit = 1u32 << (i % 32);
        match x[i] {
            1 => xpos[i / 32] |= bit,
            -1 => xneg[i / 32] |= bit,
            _ => {}
        }
    }

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &to_bytes(data)).expect("上传");
        b
    };
    let b_wpos = mk(&wpos);
    let b_wneg = mk(&wneg);
    let b_xpos = mk(&xpos);
    let b_xneg = mk(&xneg);
    let b_y = dev.create_buffer(M * 4).expect("y");

    let bindings = || {
        vec![
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
            BindingKind::Storage,
        ]
    };

    // ---- 原始版本 ----
    let spv_raw = build_trit_gemv_warp(M, K, GemvMode::Full);
    let bytes_raw = to_bytes(&spv_raw);
    let pipe_raw = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_raw),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: bindings(),
        })
        .expect("编译原始版本");
    let groups = [M.div_ceil(8) as u32, 1, 1];
    dev.dispatch(pipe_raw, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
        .expect("派发原始");
    dev.sync().expect("同步");
    let y_raw: Vec<i32> = dev
        .download(b_y)
        .expect("回读")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // ---- 往返 + 改 workgroup size ----
    let mut module = read_spirv(&bytes_raw);
    let stats = analyze(&module);
    println!("往返前统计：{stats:?}");
    set_workgroup_size(&mut module, [64, 1, 1]);
    let spv_rt = write_spirv(&module);
    println!(
        "SPIR-V 长度：原始 {} 字 → 往返 {} 字",
        build_trit_gemv_warp(M, K, GemvMode::Full).len(),
        spv_rt.len()
    );

    // workgroup 从 256 改到 64，dispatch 组数不变（每线程仍处理一行）
    let pipe_rt = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_rt),
            entry: "main".to_string(),
            workgroup: [64, 1, 1],
            bindings: bindings(),
        })
        .expect("编译往返版本");
    dev.dispatch(pipe_rt, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
        .expect("派发往返");
    dev.sync().expect("同步");
    let y_rt: Vec<i32> = dev
        .download(b_y)
        .expect("回读")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // ---- 与 CPU 参考比对 ----
    let mut reference = vec![0i32; M];
    for r in 0..M {
        let mut s = 0i32;
        for c in 0..K {
            s += (w[r * K + c] as i32) * (x[c] as i32);
        }
        reference[r] = s;
    }

    let bad_raw = y_raw.iter().zip(&reference).filter(|(a, b)| a != b).count();
    let bad_rt = y_rt.iter().zip(&reference).filter(|(a, b)| a != b).count();
    println!("原始版本：{bad_raw} 行不匹配｜往返版本：{bad_rt} 行不匹配");

    assert_eq!(bad_raw, 0, "原始 kernel 结果错误");
    assert_eq!(bad_rt, 0, "往返后的 kernel 结果错误——往返不可信");
}
