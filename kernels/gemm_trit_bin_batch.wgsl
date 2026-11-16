// 三值 GEMM（batch 版，ternary 专用路径：激活二值，2 次 popc/word）
//
// 与 gemm_trit_batch.wgsl 的差别：那边是通用位串行（每 word 4 次 popc）。
// 这里利用「激活二值」(x ∈ {-1,+1}，即 xn = ~xp) 消项：
//   Σ = 2*(popc(wp&xp) - popc(wn&xp)) + |wn| - |wp|
// 每 word 只需 2 次 popc，|wp|/|wn| 为每行常量，预存于 wposcnt/wnegcnt。
//
// 布局与 gemm_trit_batch 一致：权重/激活均为交错格式
// （1 word = 16 trit，偶数位 = pos，奇数位 = neg），便于直接对照。
struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16 words（交错）
@group(0) @binding(1) var<storage, read> x: array<u32>; // batch*K/16 words（交错，偶数位为 +1）
@group(0) @binding(2) var<storage, read_write> y: array<i32>; // M*batch
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> wposcnt: array<u32>; // M
@group(0) @binding(5) var<storage, read> wnegcnt: array<u32>; // M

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
        // 权重只读一次，复用 batch 次
        let ww = w[base + wi];
        let wp = ww & POS_MASK;
        let wn = ww & NEG_MASK;
        for (var b = 0u; b < p.batch; b = b + 1u) {
            let xp = x[b * words + wi] & POS_MASK;
            acc[b] = acc[b]
                + 2i * (i32(countOneBits(wp & xp)) - i32(countOneBits(wn & (xp >> 1u))));
        }
    }

    let c = i32(wnegcnt[m]) - i32(wposcnt[m]);
    for (var b = 0u; b < p.batch; b = b + 1u) {
        y[m * p.batch + b] = acc[b] + c;
    }
}
