//! 改写管线的往返测试：生成 → 写出 → 读入 → 分析 → 改写 → 再写出。

use gpulib_spv_gen::rewrite::{
    analyze, read_spirv, set_workgroup_size, set_workgroup_size_bytes, workgroup_size,
    workgroup_size_bytes, write_spirv,
};
use gpulib_spv_gen::{build_trit_gemv_warp, GemvMode};

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn roundtrip_analyze_and_rewrite() {
    // M=64, K=4096 → words=128、每 lane 4 个 word、每 word 4 次 popc
    let spv = build_trit_gemv_warp(64, 4096, GemvMode::Full);
    let bytes = to_bytes(&spv);

    // 读入
    let mut module = read_spirv(&bytes);
    let stats = analyze(&module);
    println!("生成后统计：{stats:?}");

    // spv-in 会额外造一个 binding=None 的内部全局变量，所以是 6 而非 5
    assert_eq!(stats.globals, 6, "5 个绑定 + spv-in 引入的 1 个内部全局");
    assert_eq!(stats.popcount, 16, "4 个 word × 4 次 popc");
    assert!(stats.loads >= 16, "每 word 读 4 个位平面，至少 16 次 Load");
    assert_eq!(stats.subgroup_ops, 2, "1 个归约语句 + 1 个结果表达式");

    // 改写 workgroup size
    let old = set_workgroup_size(&mut module, [64, 1, 1]);
    assert_eq!(old[0], [256, 1, 1], "原始尺寸应为 256");
    assert_eq!(workgroup_size(&module), Some([64, 1, 1]));

    // 再写出并读回
    let out = write_spirv(&module);
    let module2 = read_spirv(&to_bytes(&out));
    assert_eq!(
        workgroup_size(&module2),
        Some([64, 1, 1]),
        "改动应在往返后保留"
    );

    // 往返会改变结构：实测每经一次 spv-in/spv-out 都多出一个 binding=None 的
    // 内部全局变量，说明 naga 的往返不是幂等的。核心计算必须不变。
    let stats2 = analyze(&module2);
    assert_eq!(stats2.popcount, stats.popcount, "popc 数量应一致");
    assert!(
        stats2.globals >= stats.globals,
        "全局变量数不应减少（往返会新增内部全局）"
    );
}

#[test]
fn readonly_mode_has_fewer_popcounts() {
    let full = analyze(&read_spirv(&to_bytes(&build_trit_gemv_warp(
        32,
        4096,
        GemvMode::Full,
    ))));
    let ro = analyze(&read_spirv(&to_bytes(&build_trit_gemv_warp(
        32,
        4096,
        GemvMode::ReadOnly,
    ))));
    println!("Full: {full:?}\nReadOnly: {ro:?}");
    assert_eq!(full.popcount, 16);
    assert_eq!(ro.popcount, 8, "只读变体每 word 2 次 popc");
}

#[test]
fn byte_rewrite_does_not_inflate() {
    let spv = build_trit_gemv_warp(64, 4096, GemvMode::Full);
    let bytes = to_bytes(&spv);

    // 字节级：只改 OpExecutionMode 的三个立即数，长度不变
    let out = set_workgroup_size_bytes(&bytes, [64, 1, 1]);
    assert_eq!(out.len(), bytes.len(), "字节级改写不应改变 SPIR-V 长度");
    assert_eq!(workgroup_size_bytes(&out), Some([64, 1, 1]));
    assert_eq!(workgroup_size_bytes(&bytes), Some([256, 1, 1]));

    // 对照：走完整 IR 往返会膨胀（naga 的 spv-in 对 subgroup 指令不幂等）
    let rt = write_spirv(&read_spirv(&bytes));
    println!("字节级 {} 字｜IR 往返 {} 字", spv.len(), rt.len());
    assert!(
        rt.len() > spv.len(),
        "IR 往返应膨胀（已知限制：每轮 globals +1、functions +3）"
    );
}
