// split-K 主 kernel：把 K 切成 S 段，每段独立累加，输出部分和。
//
// 动机：GEMM 的并行度只有 M（4096 线程，约占 GPU 容量 6%）。split-K 把它
// 提到 M×S，是唯一能「提高」并行度的方向（前面的 shared memory / 粗化 /
// 寄存器级都在降低并行度，全部为负）。
//
// 输出布局：partial[(m * batch + b) * S + s]，由归约 kernel 求和。

struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16（交错）
@group(0) @binding(1) var<storage, read> x: array<u32>; // batch*K/16（交错）
@group(0) @binding(2) var<storage, read_write> partial: array<i32>; // M*batch*S
@group(0) @binding(3) var<uniform> p: P;

const POS_MASK: u32 = 0xAAAAAAAAu;
const NEG_MASK: u32 = 0x55555555u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let S = p.pad; // K 维切分份数，运行时指定（复用 pad 字段）
    let t = gid.x;
    if (t >= p.m * S) {
        return;
    }
    let m = t / S;
    let seg_id = t % S;

    let words = p.k / 16u;
    let seg = words / S; // 假设 words 能被 S 整除
    let start = seg_id * seg;
    let end = start + seg;

    let base = m * words;
    var acc: array<i32, 64>;

    for (var wi = start; wi < end; wi = wi + 1u) {
        let ww = w[base + wi];
        let wp = ww & POS_MASK;
        let wn = ww & NEG_MASK;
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
        partial[(m * p.batch + b) * S + seg_id] = acc[b];
    }
}
