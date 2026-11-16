//! 累加链重写：把 i32 域累加搬到 u32 域，省掉中间的全部 OpBitcast。
//!
//! # 现状
//!
//! naga 生成的形态是「每条 popc 结果先 bitcast 到 i32，再在 i32 域加减」：
//!
//! ```text
//! %p1 = OpBitCount %w1        ; u32
//! %b1 = OpBitcast  %p1        ; i32
//! %p2 = OpBitCount %w2
//! %b2 = OpBitcast  %p2
//! %s1 = OpIAdd     %b1 %b2    ; i32
//! ...
//! ```
//!
//! # 变换
//!
//! SPIR-V 的整数加减是模 2^32 的位运算，u32 与 i32 产生的位模式完全相同，
//! 所以整条链可以搬到 u32 域，只在出口转一次：
//!
//! ```text
//! %p1 = OpBitCount %w1
//! %p2 = OpBitCount %w2
//! %s1 = OpIAdd     %p1 %p2    ; u32
//! ...
//! %out = OpBitcast %s16       ; i32，仅此一条
//! ```
//!
//! 收益：16 条 OpBitcast → 1 条。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_spv_gen::binary::{op, Instruction, RawModule};
use gpulib_spv_gen::types::Type;
use gpulib_spv_gen::{build_trit_gemv_warp, dispatch_groups, GemvMode};
use gpulib_vulkan::VulkanDevice;
use std::collections::{HashMap, HashSet};

const M: usize = 4096;
const K: usize = 4096;
const WORDS: usize = K / 32;

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// 把 i32 域累加链重写到 u32 域。返回（改写的加减指令数, 删除的 bitcast 数, 插入的 bitcast 数）
fn rewrite_accumulation_chain(module: &mut RawModule) -> (usize, usize, usize) {
    let tt = module.types();
    let find_ty = |signed: bool| -> Option<u32> {
        tt.types.iter().find_map(|(id, t)| match t {
            Type::Int { width: 32, signed: s } if *s == signed => Some(*id),
            _ => None,
        })
    };
    let (Some(ty_i32), Some(ty_u32)) = (find_ty(true), find_ty(false)) else {
        return (0, 0, 0);
    };

    // value → 定义指令索引
    let mut def_idx: HashMap<u32, usize> = Default::default();
    for (idx, inst) in module.instructions.iter().enumerate() {
        if let Some(l) = gpulib_spv_gen::dataflow::layout(inst.opcode) {
            if let Some(rp) = l.result {
                if let Some(&id) = inst.operands.get(rp) {
                    def_idx.insert(id, idx);
                }
            }
        }
    }

    // 1) 找出「源是 OpBitCount 的 i32 OpBitcast」：bitcast_result → popc_result
    let mut popc_bitcasts: HashMap<u32, u32> = HashMap::new();
    for inst in &module.instructions {
        if inst.opcode != op::BITCAST || inst.operands[0] != ty_i32 {
            continue;
        }
        let (res, src) = (inst.operands[1], inst.operands[2]);
        if let Some(&i) = def_idx.get(&src) {
            if module.instructions[i].opcode == op::BIT_COUNT {
                popc_bitcasts.insert(res, src);
            }
        }
    }
    if popc_bitcasts.is_empty() {
        return (0, 0, 0);
    }

    // 2) 迭代找出整条 i32 累加链（结果 id 集合）
    let mut chain: HashSet<u32> = HashSet::new();
    loop {
        let mut grew = false;
        for inst in &module.instructions {
            if inst.opcode != op::I_ADD && inst.opcode != op::I_SUB {
                continue;
            }
            if inst.operands[0] != ty_i32 {
                continue;
            }
            let res = inst.operands[1];
            if chain.contains(&res) {
                continue;
            }
            let ok = |v: u32| popc_bitcasts.contains_key(&v) || chain.contains(&v);
            if ok(inst.operands[2]) && ok(inst.operands[3]) {
                chain.insert(res);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    if chain.is_empty() {
        return (0, 0, 0);
    }

    // 3) 原地改写：类型 i32→u32，操作数指向 popc 本体
    let mut rewritten = 0;
    for inst in &mut module.instructions {
        if inst.opcode != op::I_ADD && inst.opcode != op::I_SUB {
            continue;
        }
        if !chain.contains(&inst.operands[1]) {
            continue;
        }
        inst.operands[0] = ty_u32;
        for pos in [2usize, 3] {
            let v = inst.operands[pos];
            if let Some(&popc) = popc_bitcasts.get(&v) {
                inst.operands[pos] = popc;
            }
        }
        rewritten += 1;
    }

    // 4) 找出口：链内结果被链外指令使用的位置
    let du = module.def_use();
    let mut exits: Vec<(usize, u32)> = Vec::new(); // (使用者指令索引, 链内结果 id)
    for &res in &chain {
        for &(user_idx, _) in du.uses_of(res) {
            let user = &module.instructions[user_idx];
            let user_res = user.operands.get(1).copied().unwrap_or(0);
            if !chain.contains(&user_res) {
                exits.push((user_idx, res));
            }
        }
    }
    // 去重：同一结果可能被多处使用，按 (结果 id) 归并，只在最早使用者前插一次
    exits.sort_unstable();
    exits.dedup_by_key(|(_, res)| *res);

    // 5) 先重定向使用、再插入 bitcast（顺序不能反，否则新 bitcast 会指向自己）
    let mut inserted = 0;
    // 从后往前插，避免插入导致后续 user_idx 错位
    exits.sort_by(|a, b| b.0.cmp(&a.0));
    for (user_idx, res) in exits {
        let new_id = module.alloc_id();
        // 先把所有使用者改成 new_id
        module.replace_uses(res, new_id);
        // 再插入 bitcast：源是 res（u32），结果是 new_id（i32）
        module.insert(
            user_idx,
            Instruction::new(op::BITCAST, vec![ty_i32, new_id, res]),
        );
        inserted += 1;
    }

    // 6) 删除已无使用者的旧 bitcast
    let mut deleted = 0;
    for (&bc_res, _) in popc_bitcasts.iter() {
        if module.remove_if_dead(bc_res) {
            deleted += 1;
        }
    }

    (rewritten, deleted, inserted)
}

fn main() {
    let spv = build_trit_gemv_warp(M, K, GemvMode::Full);
    println!("原始 SPIR-V：{} 字", spv.len());

    let mut module = RawModule::parse(&to_bytes(&spv)).expect("解析失败");
    let before_bc = module
        .instructions
        .iter()
        .filter(|i| i.opcode == op::BITCAST)
        .count();
    println!("改写前 OpBitcast：{before_bc} 条");

    let (rw, del, ins) = rewrite_accumulation_chain(&mut module);
    println!("\n改写结果：");
    println!("  重写加减指令：{rw} 条（i32 → u32）");
    println!("  删除 OpBitcast：{del} 条");
    println!("  插入出口 OpBitcast：{ins} 条");

    let after_bc = module
        .instructions
        .iter()
        .filter(|i| i.opcode == op::BITCAST)
        .count();
    println!("改写后 OpBitcast：{after_bc} 条");

    if rw == 0 {
        println!("\n未识别到可改写的累加链，退出");
        return;
    }

    let bytes = module.to_bytes();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    println!("改写后 SPIR-V：{} 字（原 {}）", words.len(), spv.len());

    // ---- GPU 验证 ----
    let Some(dev) = VulkanDevice::new().ok() else {
        eprintln!("无 Vulkan 设备，跳过验证");
        return;
    };
    println!("\n设备：{}", dev.name());

    let mut seed = 0xFEED_FACE_1234_5678u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut wpos = vec![0u32; M * WORDS];
    let mut wneg = vec![0u32; M * WORDS];
    for i in 0..M * K {
        let bit = 1u32 << (i % 32);
        match next() % 3 {
            1 => wpos[i / 32] |= bit,
            2 => wneg[i / 32] |= bit,
            _ => {}
        }
    }
    let mut xpos = vec![0u32; WORDS];
    let mut xneg = vec![0u32; WORDS];
    for i in 0..K {
        let bit = 1u32 << (i % 32);
        match next() % 3 {
            1 => xpos[i / 32] |= bit,
            2 => xneg[i / 32] |= bit,
            _ => {}
        }
    }

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        dev.upload(b, &to_bytes(data)).expect("上传");
        b
    };
    let bufs = [
        mk(&wpos),
        mk(&wneg),
        mk(&xpos),
        mk(&xneg),
        dev.create_buffer(M * 4).expect("y"),
    ];
    let groups = [dispatch_groups(M), 1, 1];

    let make_pipe = |spv_words: Vec<u32>| {
        dev.compile(&Kernel {
            source: KernelSource::SpirV(spv_words),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![BindingKind::Storage; 5],
        })
        .expect("编译失败")
    };
    let pipe_before = make_pipe(build_trit_gemv_warp(M, K, GemvMode::Full));
    let pipe_after = make_pipe(words);

    let read_y = || -> Vec<i32> {
        dev.download(bufs[4])
            .expect("回读")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    dev.dispatch(pipe_before, &bufs, groups).expect("派发");
    dev.sync().expect("同步");
    let y_before = read_y();
    dev.dispatch(pipe_after, &bufs, groups).expect("派发");
    dev.sync().expect("同步");
    let y_after = read_y();

    let diff = y_before
        .iter()
        .zip(&y_after)
        .filter(|(a, b)| a != b)
        .count();
    println!("\n=== 闭环验证 ===");
    println!("改写前后各 {} 个输出，不一致 {diff} 个", y_after.len());
    assert_eq!(diff, 0, "改写改变了语义！");
    println!("✓ u32 域重写后语义完全一致");

    // ---- 性能：批处理口径，摊掉约 60 µs 的提交开销 ----
    let n = 32usize;
    let bench = |pipe| -> f64 {
        let run_once = || {
            for _ in 0..n {
                dev.dispatch(pipe, &bufs, groups).expect("派发");
            }
            dev.sync().expect("同步");
        };
        run_once();
        let mut best = f64::INFINITY;
        for _ in 0..15 {
            let t = std::time::Instant::now();
            run_once();
            best = best.min(t.elapsed().as_secs_f64());
        }
        best * 1e6 / n as f64
    };

    let t_before = bench(pipe_before);
    let t_after = bench(pipe_after);
    println!("\n=== 性能（批处理 N={n}，M=K={M}）===");
    println!("  改写前：{t_before:.2} µs/次");
    println!("  改写后：{t_after:.2} µs/次");
    println!(
        "  变化：{:+.2}%（{}）",
        (t_after - t_before) / t_before * 100.0,
        if t_after < t_before { "更快" } else { "更慢或持平" }
    );
}
