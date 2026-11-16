// int8 归约：每 word 装 4 个 int8，读 + 求和。
// 用于带宽对比的基线（8 bit/参数）。
struct P {
    n: u32, // word 数
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    let word = w[i];
    var s = 0i;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let b = (word >> (j * 8u)) & 0xffu;
        s = s + i32(b);
    }
    out[i] = u32(s);
}
