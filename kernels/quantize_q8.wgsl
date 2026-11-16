// f32 → int8 量化：q = clamp(round(x / scale), -127, 127)，4 个 int8 打包进一个 u32。
// 把回读量压到 1/4：67 MB f32 → 16.75 MB int8。
struct P { n: u32, scale: f32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    // 每组处理 4 个 f32 → 1 个 u32
    let base = i * 4u;
    var packed = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let k = base + j;
        var q = 0i;
        if (k < arrayLength(&inp)) {
            q = i32(round(inp[k] / p.scale));
            q = clamp(q, -127i, 127i);
        }
        packed |= (u32(q) & 0xffu) << (j * 8u);
    }
    out[i] = packed;
}
