// int8 GEMV：y[m] = Σ_k W[m][k] * x[k]
// W 是 int8（每 word 装 4 个），x 是 f32，y 是 f32。
struct P {
    m: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> wgt: array<u32>; // M*K/4 words
@group(0) @binding(1) var<storage, read> x: array<f32>; // K
@group(0) @binding(2) var<storage, read_write> y: array<f32>; // M
@group(0) @binding(3) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= p.m) {
        return;
    }
    let words = p.k / 4u;
    let base = m * words;
    var acc = 0.0;
    for (var wi = 0u; wi < words; wi = wi + 1u) {
        let word = bitcast<i32>(wgt[base + wi]);
        let k0 = wi * 4u;
        // 符号扩展：左移 24 再算术右移 24
        let s0 = (word << 24u) >> 24u;
        let s1 = (word << 16u) >> 24u;
        let s2 = (word << 8u) >> 24u;
        let s3 = word >> 24u;
        acc = acc + f32(s0) * x[k0]
            + f32(s1) * x[k0 + 1u]
            + f32(s2) * x[k0 + 2u]
            + f32(s3) * x[k0 + 3u];
    }
    y[m] = acc;
}
