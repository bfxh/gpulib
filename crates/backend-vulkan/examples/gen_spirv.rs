//! 把 WGSL 编译成 SPIR-V（只在生成阶段用，运行时不依赖 naga）。
//!
//! 用法：cargo run --example gen_spirv -- <in.wgsl> <out.spv>

use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("用法：gen_spirv <in.wgsl> <out.spv>");
        std::process::exit(2);
    }
    let (src, out) = (&args[1], &args[2]);

    let source = std::fs::read_to_string(src).unwrap_or_else(|e| panic!("读 {src} 失败：{e}"));
    let module = wgsl::parse_str(&source).unwrap_or_else(|e| panic!("解析 WGSL 失败：{e}"));

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("校验失败：{e}"));

    let options = spv::Options::default();
    let words = spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("生成 SPIR-V 失败：{e}"));

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(out, &bytes).unwrap_or_else(|e| panic!("写 {out} 失败：{e}"));
    println!("{src} -> {out}（{} 字 / {} 字节）", words.len(), bytes.len());
}
