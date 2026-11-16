//! 自研 SPIR-V 前端的自检：把真实 kernel 完整解析一遍，看基础靠不靠得住。
//!
//! 要回答三个问题：
//!   1. `layout` 表覆盖了多少种指令？有没有解析盲区？
//!   2. 类型表能解析多少个值？
//!   3. 能不能定位到那 16 次 `OpBitCount`，并说清各自被谁使用？
//!
//! 第 3 点最关键——它同时用到 `binary`（解析）、`dataflow`（使用者）和
//! `types`（类型）三块。如果这里能给出干净的链条，说明离自动改写很近了。

use gpulib_spv_gen::binary::{op, RawModule};
use gpulib_spv_gen::dataflow::layout;
use gpulib_spv_gen::{build_trit_gemv_warp, GemvMode};
use std::collections::BTreeMap;

const OPCODE_NAMES: &[(u16, &str)] = &[
    (op::NAME, "OpName"),
    (op::EXT_INST_IMPORT, "OpExtInstImport"),
    (op::MEMORY_MODEL, "OpMemoryModel"),
    (op::ENTRY_POINT, "OpEntryPoint"),
    (op::EXECUTION_MODE, "OpExecutionMode"),
    (op::CAPABILITY, "OpCapability"),
    (op::TYPE_VOID, "OpTypeVoid"),
    (op::TYPE_BOOL, "OpTypeBool"),
    (op::TYPE_INT, "OpTypeInt"),
    (op::TYPE_FLOAT, "OpTypeFloat"),
    (op::TYPE_VECTOR, "OpTypeVector"),
    (op::TYPE_ARRAY, "OpTypeArray"),
    (op::TYPE_STRUCT, "OpTypeStruct"),
    (op::TYPE_POINTER, "OpTypePointer"),
    (op::CONSTANT, "OpConstant"),
    (op::VARIABLE, "OpVariable"),
    (op::LOAD, "OpLoad"),
    (op::STORE, "OpStore"),
    (op::DECORATE, "OpDecorate"),
    (op::ACCESS_CHAIN, "OpAccessChain"),
    (op::BIT_COUNT, "OpBitCount"),
    (op::BITCAST, "OpBitcast"),
    (op::LOGICAL_OR, "OpLogicalOr"),
    (op::TYPE_FUNCTION, "OpTypeFunction"),
    (op::I_ADD, "OpIAdd"),
    (op::I_SUB, "OpISub"),
    (op::I_MUL, "OpIMul"),
    (op::U_DIV, "OpUDiv"),
    (op::U_MOD, "OpUMod"),
    (op::SHIFT_LEFT_LOGICAL, "OpShiftLeftLogical"),
    (op::SHIFT_RIGHT_LOGICAL, "OpShiftRightLogical"),
    (op::BITWISE_AND, "OpBitwiseAnd"),
    (op::I_EQUAL, "OpIEqual"),
    (op::S_LESS_THAN, "OpSLessThan"),
    (op::GROUP_NON_UNIFORM_I_ADD, "OpGroupNonUniformIAdd"),
    (op::FUNCTION, "OpFunction"),
    (op::FUNCTION_PARAMETER, "OpFunctionParameter"),
    (op::FUNCTION_END, "OpFunctionEnd"),
    (op::LABEL, "OpLabel"),
    (op::BRANCH, "OpBranch"),
    (op::BRANCH_CONDITIONAL, "OpBranchConditional"),
    (op::SELECTION_MERGE, "OpSelectionMerge"),
    (op::LOOP_MERGE, "OpLoopMerge"),
    (op::RETURN, "OpReturn"),
];

fn op_name(code: u16) -> String {
    OPCODE_NAMES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, n)| n.to_string())
        .unwrap_or_else(|| format!("opcode#{code}"))
}

fn main() {
    let (m, k) = (4096usize, 4096usize);
    let spv = build_trit_gemv_warp(m, k, GemvMode::Full);
    let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = RawModule::parse(&bytes).expect("解析失败");

    println!("=== 自研前端自检：warp 协作 GEMV（M={m}, K={k}）===");
    println!("SPIR-V {} 字，{} 条指令\n", spv.len(), module.instructions.len());

    // ---- 1. 指令统计与解析盲区 ----
    let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
    for inst in &module.instructions {
        *counts.entry(inst.opcode).or_default() += 1;
    }

    let covered: Vec<_> = counts.iter().filter(|(op, _)| layout(**op).is_some()).collect();
    let unknown: Vec<_> = counts.iter().filter(|(op, _)| layout(**op).is_none()).collect();

    let total: usize = counts.values().sum();
    let covered_n: usize = covered.iter().map(|(_, c)| **c).sum();
    println!(
        "布局覆盖：{}/{} 条指令可分析（{:.1}%）",
        covered_n,
        total,
        covered_n as f64 / total as f64 * 100.0
    );
    if unknown.is_empty() {
        println!("  ✓ 没有解析盲区");
    } else {
        println!("  ✗ 未覆盖的 opcode：");
        for (code, c) in &unknown {
            println!("    {} × {c}", op_name(**code));
        }
    }

    // ---- 2. 类型表 ----
    let tt = module.types();
    let du = module.def_use();
    let valued = module
        .instructions
        .iter()
        .filter(|i| layout(i.opcode).and_then(|l| l.result).is_some())
        .count();
    let typed = tt.value_types.len();
    println!(
        "\n类型表：{typed}/{valued} 个有结果的指令解析出类型（{:.1}%）",
        typed as f64 / valued as f64 * 100.0
    );

    // ---- 3. popc 链条 ----
    let popcs: Vec<_> = module
        .instructions
        .iter()
        .enumerate()
        .filter(|(_, i)| i.opcode == op::BIT_COUNT)
        .collect();
    println!("\nOpBitCount 共 {} 条：", popcs.len());
    for (idx, inst) in popcs.iter().take(3) {
        let result_id = inst.operands[1];
        let arg_id = inst.operands[2];
        let ty = tt
            .int_of(result_id)
            .map(|(w, s)| format!("{}{}", if s { "i" } else { "u" }, w))
            .unwrap_or_else(|| "?".into());
        let users: Vec<String> = du
            .uses_of(result_id)
            .iter()
            .map(|(ui, _)| op_name(module.instructions[*ui].opcode))
            .collect();
        println!(
            "  [指令 {idx}] %{result_id}: {ty}  ← OpBitCount(%{arg_id})  → 被 {:?} 使用",
            users
        );
    }
    if popcs.len() > 3 {
        println!("  …（其余 {} 条同构）", popcs.len() - 3);
    }

    // ---- 3b. 控制流 ----
    let cfg = module.cfg();
    println!(
        "\n控制流：{} 个基本块｜回边 {:?}｜循环头 {:?}",
        cfg.blocks.len(),
        cfg.back_edges(),
        cfg.loop_headers()
    );
    let in_loop_n = popcs
        .iter()
        .filter(|(idx, _)| {
            module
                .block_of_instruction(&cfg, *idx)
                .map(|b| cfg.in_loop(b))
                .unwrap_or(false)
        })
        .count();
    println!(
        "  {} 次 popc 中，{} 次位于循环体内",
        popcs.len(),
        in_loop_n
    );
    for (idx, _) in popcs.iter().take(2) {
        let blk = module.block_of_instruction(&cfg, *idx);
        println!(
            "    [指令 {idx}] 块 {blk:?}，循环内={}",
            blk.map(|b| cfg.in_loop(b)).unwrap_or(false)
        );
    }

    // ---- 4. 死代码 ----
    let unused = du.unused_ids();
    println!("\n无人使用的定义：{} 个", unused.len());
    for id in unused.iter().take(5) {
        if let Some(d) = du.def_of(*id) {
            println!("  %{id} ← 指令 {d}（{}）", op_name(module.instructions[d].opcode));
        }
    }

    // ---- 5. 结论 ----
    let blind = unknown.len();
    println!("\n=== 结论 ===");
    if blind == 0 && typed == valued {
        println!("✓ 三块基础在真实 kernel 上工作正常：无盲区，类型全覆盖，popc 链条可追溯。");
        println!("  下一步做模式识别（识别双平面点积）已具备必要条件。");
    } else {
        println!("✗ 仍有 {} 处盲区 / {} 个值缺类型，需要先补覆盖。", blind, valued - typed);
    }
}
