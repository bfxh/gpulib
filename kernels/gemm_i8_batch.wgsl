// int8 GEMM（batch 版）：y[m][b] = Σ_k W[m][k] * x[b][k]
//
// 与 gemm_trit_batch.wgsl 对称：每线程读一行权重，对 batch 个激活复用。
// 用于 prefill 场景下 trit vs int8 的公平对比。
struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/4 words
@group(0) @binding(1) var<storage, read> x: array<f32>; // batch*K
@group(0) @binding(2) var<storage, read_write> y: array<f32>; // M*batch
@group(0) @binding(3) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= p.m) {
        return;
    }
    let words = p.k / 4u;
    let base = m * words;
    var acc: array<f32, 64>;

    for (var wi = 0u; wi < words; wi = wi + 1u) {
        let word = bitcast<i32>(w[base + wi]);
        let k0 = wi * 4u;
        let s0 = (word << 24u) >> 24u;
        let s1 = (word << 16u) >> 24u;
        let s2 = (word << 8u) >> 24u;
        let s3 = word >> 24u;
        for (var b = 0u; b < p.batch; b = b + 1u) {
            let xb = b * p.k + k0;
            acc[b] = acc[b]
                + f32(s0) * x[xb]
                + f32(s1) * x[xb + 1u]
                + f32(s2) * x[xb + 2u]
                + f32(s3) * x[xb + 3u];
        }
    }

    for (var b = 0u; b < p.batch; b = b + 1u) {
        y[m * p.batch + b] = acc[b];
    }
}
