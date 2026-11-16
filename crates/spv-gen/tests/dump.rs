use gpulib_spv_gen::rewrite::{read_spirv, write_spirv};
use gpulib_spv_gen::{build_trit_gemv_warp, GemvMode};

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn dump_structure() {
    let spv = build_trit_gemv_warp(64, 4096, GemvMode::Full);
    println!("原始 SPIR-V：{} 字", spv.len());
    let module = read_spirv(&to_bytes(&spv));

    println!("entry_points = {}", module.entry_points.len());
    for ep in &module.entry_points {
        println!(
            "  ep '{}' stage={:?} wg={:?} exprs={} body={}",
            ep.name,
            ep.stage,
            ep.workgroup_size,
            ep.function.expressions.len(),
            ep.function.body.len()
        );
    }
    println!("functions = {}", module.functions.len());
    for (h, f) in module.functions.iter() {
        println!("  fn {:?} exprs={} body={}", h, f.expressions.len(), f.body.len());
    }
    println!("global_variables = {}", module.global_variables.len());
    for (h, gv) in module.global_variables.iter() {
        println!("  gv {:?} {:?} binding={:?}", h, gv.name, gv.binding);
    }

    // 再写一次，看是否还能解析
    let out = write_spirv(&module);
    println!("往返后 SPIR-V：{} 字", out.len());
}
