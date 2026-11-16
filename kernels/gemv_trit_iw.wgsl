// 三值 GEMV（交错存储版）：y[m] = Σ_k W[m][k] * x[k]
//
// 与 gemv_trit.wgsl 的唯一差别：pos/neg 不再分两个数组，而是**交错进同一个 word**
// ——偶数位是 pos，奇数位是 neg，每 word 16 个 trit。
//
// 这样权重变成单数组连续读，恢复 coalescing（原版每次交替读 wpos/wneg 两个数组）。
// 代价：每 word 多 4 次掩码（提取 pos/neg 位）。
struct P {
    m: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16 words（交错）
@group(0) @binding(1) var<storage, read> x: array<u32>; // K/16 words（交错）
@group(0) @binding(2) var<storage, read_write> y: array<i32>; // M
@group(0) @binding(3) var<uniform> p: P;

const POS_MASK: u32 = 0xAAAAAAAAu; // 偶数位
const NEG_MASK: u32 = 0x55555555u; // 奇数位

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= p.m) {
        return;
    }
    let words = p.k / 16u;
    let base = m * words;
    var acc = 0i;
    for (var wi = 0u; wi < words; wi = wi + 1u) {
        let ww = w[base + wi];
        let xx = x[wi];
        let wp = ww & POS_MASK;
        let wn = ww & NEG_MASK;
        let xp = xx & POS_MASK;
        let xn = xx & NEG_MASK;
        acc = acc
            + i32(countOneBits(wp & xp))
            + i32(countOneBits(wn & xn))
            - i32(countOneBits(wp & (xn << 1u)))
            - i32(countOneBits(wn & (xp >> 1u)));
    }
    y[m] = acc;
}
