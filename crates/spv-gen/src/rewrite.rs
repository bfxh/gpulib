//! SPIR-V 改写管线：读入 → IR → 变换 → 输出。
//!
//! 这是把 `spv-gen` 从「只能生成」变成「能编译」的关键：之前只会凭空造
//! kernel，现在能读入任意 SPIR-V、在 IR 层分析与改写、再输出。
//!
//! # 为什么第一个 pass 是 workgroup_size
//!
//! 现有 kernel 已经过 WGSL 前端的常量折叠等优化，通用的冗余消除在本仓库里
//! 测不出收益（ALU 只占 warp 协作 GEMV 的 3.6%）。而 `workgroup_size` 是
//! 真实影响性能、又只属于 IR 层的信息——改它等于「用 IR 改写来调参」，
//! 既有可测收益，又能证明改写管线是通的。
//!
//! 注意：`naga::Arena` 没有 `remove`，所以 pass 只做「原地改写」与「重定向」，
//! 不做节点删除。

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Expression, Module, Statement};

/// 从字节流解析 SPIR-V。
pub fn read_spirv(bytes: &[u8]) -> Module {
    naga::front::spv::parse_u8_slice(bytes, &naga::front::spv::Options::default())
        .expect("解析 SPIR-V 失败")
}

/// 校验并生成 SPIR-V 字。
pub fn write_spirv(module: &Module) -> Vec<u32> {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(module).expect("naga 验证失败");
    naga::back::spv::write_vec(module, &info, &naga::back::spv::Options::default(), None)
        .expect("SPIR-V 生成失败")
}

/// IR 层的静态统计，用于比较改写前后。
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub expressions: usize,
    pub loads: usize,
    pub popcount: usize,
    pub subgroup_ops: usize,
    pub globals: usize,
}

fn scan_fn(f: &naga::Function, s: &mut Stats) {
    s.expressions += f.expressions.len();
    for (_, expr) in f.expressions.iter() {
        match expr {
            Expression::Load { .. } => s.loads += 1,
            Expression::Math {
                fun: naga::MathFunction::CountOneBits,
                ..
            } => s.popcount += 1,
            Expression::SubgroupOperationResult { .. } => s.subgroup_ops += 1,
            _ => {}
        }
    }
    for stmt in f.body.iter() {
        if let Statement::SubgroupCollectiveOperation { .. } = stmt {
            s.subgroup_ops += 1;
        }
    }
}

/// 统计一个 module 里各类指令的数量。
///
/// 注意：`spv-in` 读入时会把共享代码提取成 `module.functions` 里的辅助函数，
/// 所以必须同时扫描入口点与函数表，否则会严重漏计。
pub fn analyze(module: &Module) -> Stats {
    let mut s = Stats {
        globals: module.global_variables.len(),
        ..Default::default()
    };
    for ep in &module.entry_points {
        scan_fn(&ep.function, &mut s);
    }
    for (_, f) in module.functions.iter() {
        scan_fn(f, &mut s);
    }
    s
}

/// 改写所有入口点的 workgroup size。
///
/// 返回旧值，便于调用方恢复或对比。
pub fn set_workgroup_size(module: &mut Module, size: [u32; 3]) -> Vec<[u32; 3]> {
    module
        .entry_points
        .iter_mut()
        .map(|ep| {
            let old = ep.workgroup_size;
            ep.workgroup_size = size;
            old
        })
        .collect()
}

/// 该 module 当前声明的 workgroup size（取第一个入口点）。
pub fn workgroup_size(module: &Module) -> Option<[u32; 3]> {
    module.entry_points.first().map(|ep| ep.workgroup_size)
}

/// 直接在 SPIR-V 字节层面改 workgroup size（`OpExecutionMode LocalSize`）。
///
/// 为什么需要它：完整走 `spv-in → spv-out` 往返会膨胀——实测每往返一次
/// `globals` +1、`functions` +3（naga 对 `OpGroupNonUniformIAdd` 的物化不是
/// 幂等的），SPIR-V 从 918 字线性涨到 1468 字。而改 workgroup size 在 SPIR-V
/// 里只是 `OpExecutionMode ... LocalSize x y z` 三个立即数，根本不需要重建
/// 整个 module。
///
/// 找不到 `LocalSize` 时原样返回。
pub fn set_workgroup_size_bytes(bytes: &[u8], size: [u32; 3]) -> Vec<u8> {
    const OP_EXECUTION_MODE: u32 = 16;
    const MODE_LOCAL_SIZE: u32 = 17;

    let mut words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // 前 5 个字是 SPIR-V 头：magic / version / generator / bound / schema
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        // OpExecutionMode: [instr, entry, mode, x, y, z]
        if op == OP_EXECUTION_MODE && wc >= 6 && words[i + 2] == MODE_LOCAL_SIZE {
            words[i + 3] = size[0];
            words[i + 4] = size[1];
            words[i + 5] = size[2];
        }
        i += if wc == 0 { 1 } else { wc };
    }

    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// 从字节流里读 workgroup size（不解析整个 module）。
pub fn workgroup_size_bytes(bytes: &[u8]) -> Option<[u32; 3]> {
    const OP_EXECUTION_MODE: u32 = 16;
    const MODE_LOCAL_SIZE: u32 = 17;

    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if op == OP_EXECUTION_MODE && wc >= 6 && words[i + 2] == MODE_LOCAL_SIZE {
            return Some([words[i + 3], words[i + 4], words[i + 5]]);
        }
        i += if wc == 0 { 1 } else { wc };
    }
    None
}
