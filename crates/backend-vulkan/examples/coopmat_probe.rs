//! 能力探测：枚举设备支持的 cooperative matrix 组合（`VK_KHR_cooperative_matrix`）。
//!
//! P0 的第一步——先知道硬件到底支持哪些 M/N/K 与类型组合，再决定张量核 kernel 怎么写。
//! 重点看两件事：
//!   1. `fp16×fp16→fp32` 有多少种（最常用的张量核路径）
//!   2. 最大 K 是多少（K 越大，一次加载摊得越薄，越接近理论峰值）

use gpulib_core::Device;
use gpulib_vulkan::VulkanDevice;
use std::collections::BTreeMap;

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let props = dev
        .cooperative_matrix_properties()
        .expect("查询 cooperative matrix 属性");
    if props.is_empty() {
        println!("此设备/驱动不支持 VK_KHR_cooperative_matrix，或没有返回任何组合。");
        return;
    }

    println!("共 {} 种组合\n", props.len());

    // 形状分布
    let mut shapes: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
    for p in &props {
        *shapes.entry((p.m, p.n, p.k)).or_insert(0) += 1;
    }
    println!("形状分布（M×N×K → 组合数）：");
    for ((m, n, k), count) in &shapes {
        println!("  {m:>3} × {n:<3} × {k:<3} → {count:>2}");
    }

    // 类型组合分布
    let mut types: BTreeMap<String, usize> = BTreeMap::new();
    for p in &props {
        *types
            .entry(format!(
                "a={} b={} c={} r={}",
                p.a_type, p.b_type, p.c_type, p.result_type
            ))
            .or_insert(0) += 1;
    }
    println!("\n类型组合分布：");
    for (k, v) in &types {
        println!("  {k} → {v}");
    }

    // 全部组合
    println!("\n全部组合：");
    for p in &props {
        println!("  {}", p.summary());
    }

    // 重点：fp16 输入 + fp32 累加
    let f16_f32: Vec<_> = props
        .iter()
        .filter(|p| {
            p.a_type == "f16" && p.b_type == "f16" && (p.result_type == "f32" || p.c_type == "f32")
        })
        .collect();
    println!("\n【重点】fp16×fp16→fp32：{} 种", f16_f32.len());
    for p in &f16_f32 {
        println!("  {}", p.summary());
    }
    if let Some(max_k) = f16_f32.iter().map(|p| p.k).max() {
        println!("  最大 K = {max_k}");
    }

    // f32 路径（如果需要更高精度）
    let f32_only: Vec<_> = props
        .iter()
        .filter(|p| p.a_type == "f32" && p.b_type == "f32")
        .collect();
    println!("f32×f32：{} 种", f32_only.len());

    // 低精度路径（如果驱动暴露）
    let low: Vec<_> = props
        .iter()
        .filter(|p| p.a_type.starts_with('i') || p.a_type.starts_with('u') || p.a_type == "f16")
        .filter(|p| p.a_type != "f16")
        .collect();
    println!("整型（i8/u8 等）：{} 种", low.len());
    for p in low.iter().take(8) {
        println!("  {}", p.summary());
    }
}
