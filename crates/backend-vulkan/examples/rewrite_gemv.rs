//! 自动改写闭环：识别 `bitcast(sub(bitcast(a), bitcast(b)))` 并改写。
//!
//! # 为什么这个变换是安全的
//!
//! SPIR-V 的整数加减是**模 2^32** 的位运算。`OpISub` 在 u32 与 i32 上产生的
//! 位模式完全相同，`OpBitcast` 又只是重新解释位、不做转换。所以：
//!
//! ```text
//! i32sub(bitcast(i32, a), bitcast(i32, b))  ≡  bitcast(i32, u32sub(a, b))
//! ```
//!
//! 改写后少一条 `OpBitcast`（3 条变 2 条），语义不变。
//!
//! # 闭环的四步
//!
//! 1. 识别：找 `OpISub`，其两个操作数都来自 `OpBitcast`，且源类型一致
//! 2. 改写：插入新的 u32 `OpISub` + `OpBitcast`，重定向所有使用
//! 3. 清理：`remove_if_dead` 删掉失去使用者的旧 `OpBitcast`
//! 4. 验证：改写后的 SPIR-V 在 GPU 上跑，结果必须与改写前**完全一致**

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_spv_gen::binary::{op, RawModule};
use gpulib_spv_gen::types::Type;
use gpulib_spv_gen::{build_trit_gemv_warp, dispatch_groups, GemvMode};
use gpulib_vulkan::VulkanDevice;

const M: usize = 4096;
const K: usize = 4096;
const WORDS: usize = K / 32;

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn main() {
    let spv = build_trit_gemv_warp(M, K, GemvMode::Full);
    let mut module = RawModule::parse(&to_bytes(&spv)).expect("解析失败");
    println!("原始 SPIR-V：{} 字", spv.len());

    let tt = module.types();
    let find_ty = |signed: bool| -> Option<u32> {
        tt.types.iter().find_map(|(id, t)| match t {
            Type::Int { width: 32, signed: s } if *s == signed => Some(*id),
            _ => None,
        })
    };
    let ty_i32 = find_ty(true).expect("找不到 i32");
    let ty_u32 = find_ty(false).expect("找不到 u32");
    println!("类型：i32 = %{ty_i32}, u32 = %{ty_u32}");

    // ---- 1. 识别 ----
    // 先建 value → 定义指令索引
    let mut def_idx: std::collections::HashMap<u32, usize> = Default::default();
    for (idx, inst) in module.instructions.iter().enumerate() {
        if let Some(l) = gpulib_spv_gen::dataflow::layout(inst.opcode) {
            if let Some(rp) = l.result {
                if let Some(&id) = inst.operands.get(rp) {
                    def_idx.insert(id, idx);
                }
            }
        }
    }

    // 检查某 id 是否「由 OpBitcast 产生，且源类型是 u32」
    let as_bitcast_from_u32 = |module: &RawModule, id: u32| -> Option<u32> {
        let &idx = def_idx.get(&id)?;
        let inst = &module.instructions[idx];
        if inst.opcode != op::BITCAST {
            return None;
        }
        let src = *inst.operands.get(2)?;
        // 源值本身也得是 u32
        match tt.type_of(src) {
            Some(Type::Int { width: 32, signed: false }) => Some(src),
            _ => None,
        }
    };

    let mut hits: Vec<(usize, u32, u32, u32)> = Vec::new(); // (指令索引, 结果id, a源, b源)
    for (idx, inst) in module.instructions.iter().enumerate() {
        if inst.opcode != op::I_SUB {
            continue;
        }
        let (Some(&a), Some(&b)) = (inst.operands.get(2), inst.operands.get(3)) else {
            continue;
        };
        if let (Some(ra), Some(rb)) = (as_bitcast_from_u32(&module, a), as_bitcast_from_u32(&module, b)) {
            let result = inst.operands[1];
            hits.push((idx, result, ra, rb));
        }
    }

    println!("\n识别到 {} 处 bitcast(sub(bitcast, bitcast)) 模式", hits.len());
    if hits.is_empty() {
        println!("未命中，先探查实际的 OpISub 结构：");
        for (idx, inst) in module.instructions.iter().enumerate() {
            if inst.opcode != op::I_SUB {
                continue;
            }
            let a = inst.operands.get(2).copied().unwrap_or(0);
            let b = inst.operands.get(3).copied().unwrap_or(0);
            let da = def_idx.get(&a).map(|&i| module.instructions[i].opcode);
            let db = def_idx.get(&b).map(|&i| module.instructions[i].opcode);
            let ta = tt.type_of(a).map(|t| t.describe()).unwrap_or_default();
            let tb = tt.type_of(b).map(|t| t.describe()).unwrap_or_default();
            println!(
                "  指令 {idx}: %{a}[{ta}] op{da:?}  -  %{b}[{tb}] op{db:?}"
            );
        }
        return;
    }

    // ---- 2. 改写（只改第一处，验证正确性）----
    let (sub_idx, sub_result, src_a, src_b) = hits[0];
    let old_bitcast_result = sub_result; // 复用同一个结果 id，减少替换面

    let new_sub_id = module.alloc_id();
    let new_sub = gpulib_spv_gen::binary::Instruction::new(op::I_SUB, vec![ty_u32, new_sub_id, src_a, src_b]);
    let new_bitcast = gpulib_spv_gen::binary::Instruction::new(
        op::BITCAST,
        vec![ty_i32, old_bitcast_result, new_sub_id],
    );

    // 插到原 OpISub 的位置上（先插 bitcast，再插 sub，保证 sub 在 bitcast 之前）
    module.insert(sub_idx, new_sub);
    module.insert(sub_idx + 1, new_bitcast);
    // 删除原来的 OpISub（现在在 sub_idx + 2）
    module.remove(sub_idx + 2);

    println!(
        "改写了第 1 处：%{old_bitcast_result} 现在由 bitcast(u32sub(%{src_a}, %{src_b})) 定义"
    );

    // ---- 3. 清理失去使用者的旧 OpBitcast ----
    let mut removed = 0;
    for &(_, _, ra, _) in hits.iter() {
        if module.remove_if_dead(ra) {
            removed += 1;
        }
    }
    println!("清理无用 OpBitcast：{removed} 条");

    let rewritten = module.to_bytes();
    let rewritten_words: Vec<u32> = rewritten
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    println!(
        "改写后 SPIR-V：{} 字（{}）",
        rewritten_words.len(),
        if rewritten_words.len() <= spv.len() { "未膨胀" } else { "注意：变长了" }
    );

    // ---- 4. GPU 验证 ----
    let Some(dev) = VulkanDevice::new().ok() else {
        eprintln!("无 Vulkan 设备，跳过 GPU 验证");
        return;
    };
    println!("\n设备：{}", dev.name());

    // 数据
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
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

    let bindings = || vec![BindingKind::Storage; 5];
    let groups = [dispatch_groups(M), 1, 1];

    let run = |spv_words: Vec<u32>| -> Vec<i32> {
        let pipe = dev
            .compile(&Kernel {
                source: KernelSource::SpirV(spv_words),
                entry: "main".to_string(),
                workgroup: [256, 1, 1],
                bindings: bindings(),
            })
            .expect("编译失败");
        dev.dispatch(pipe, &bufs, groups).expect("派发");
        dev.sync().expect("同步");
        dev.download(bufs[4])
            .expect("回读")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let y_before = run(build_trit_gemv_warp(M, K, GemvMode::Full));
    let y_after = run(rewritten_words);

    let diff = y_before
        .iter()
        .zip(&y_after)
        .filter(|(a, b)| a != b)
        .count();

    println!("\n=== 闭环验证 ===");
    println!("改写前 {} 个输出，改写后 {} 个输出", y_before.len(), y_after.len());
    println!("不一致：{diff} 个");
    assert_eq!(diff, 0, "改写改变了语义！");
    println!("✓ 自动改写后语义完全一致——编译器闭环打通");
}
