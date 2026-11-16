// 三值 GEMM（batch 版）：y[m][b] = Σ_k W[m][k] * x[b][k]
//
// 与 gemv_trit_iw.wgsl 的关键差别：权重**只读一次，复用 batch 次**。
// 这是 prefill 场景（多个激活共享同一份权重）下 tiling 才有意义的前提。
//
// batch 上限 8（acc 数组大小）。
struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16 words（交错）
@group(0) @binding(1) var<storage, read> x: array<u32>; // batch*K/16 words（交错）
@group(0) @binding(2) var<storage, read_write> y: array<i32>; // M*batch
@group(0) @binding(3) var<uniform> p: P;

const POS_MASK: u32 = 0xAAAAAAAAu;
const NEG_MASK: u32 = 0x55555555u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= p.m) {
        return;
    }
    let words = p.k / 16u;
    let base = m * words;
    var acc: array<i32, 64>;

    for (var wi = 0u; wi < words; wi = wi + 1u) {
        // 权重只读一次
        let ww = w[base + wi];
        let wp = ww & POS_MASK;
        let wn = ww & NEG_MASK;
        // 对 batch 个激活复用
        for (var b = 0u; b < p.batch; b = b + 1u) {
            let xx = x[b * words + wi];
            let xp = xx & POS_MASK;
            let xn = xx & NEG_MASK;
            acc[b] = acc[b]
                + i32(countOneBits(wp & xp))
                + i32(countOneBits(wn & xn))
                - i32(countOneBits(wp & (xn << 1u)))
                - i32(countOneBits(wn & (xp >> 1u)));
        }
    }

    for (var b = 0u; b < p.batch; b = b + 1u) {
        y[m * p.batch + b] = acc[b];
    }
}
