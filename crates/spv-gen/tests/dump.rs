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
        let ty_inner = &module.types[gv.ty].inner;
        println!(
            "  gv {:?} name={:?}\n     space={:?} binding={:?}\n     ty={:?}",
            h, gv.name, gv.space, gv.binding, ty_inner
        );
    }

    // 再写一次，看是否还能解析
    let out = write_spirv(&module);
    println!("往返后 SPIR-V：{} 字", out.len());

    // 连续往返，观察膨胀是否收敛
    let mut cur = module;
    for i in 2..=4 {
        let o = write_spirv(&cur);
        let m = read_spirv(&to_bytes(&o));
        println!(
            "第 {i} 次往返：{} 字，globals={}，functions={}",
            o.len(),
            m.global_variables.len(),
            m.functions.len()
        );
        cur = m;
    }
}
