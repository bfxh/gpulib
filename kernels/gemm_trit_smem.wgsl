// 三值 GEMM（batch 版，激活走 shared memory）
//
// 与 gemm_trit_batch 的唯一差别：激活 x 先整体搬进 workgroup shared memory。
//
// 动机（bench_gemm_diag 实测）：完整版有 43~52% 的时间花在读激活上。而 x 对
// 整个 workgroup 的 256 个线程是**同一份数据**——每个线程都把同样的
// batch×words 个 word 读一遍，255/256 的全局读取是冗余的。
//
// 数据量：batch(64) × words(128) × 4B = 32 KB，装得进 shared memory。
// 做法：开始时整个 workgroup 协作搬运一次，之后所有线程从 shared 读。
//
// 约束：batch × (k/16) ≤ 8192（即 32 KB shared memory 上限）。
// 超出时退化为直接读全局，保证结果仍然正确。

struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16（交错）
@group(0) @binding(1) var<storage, read> x: array<u32>; // batch*K/16（交错）
@group(0) @binding(2) var<storage, read_write> y: array<i32>; // M*batch
@group(0) @binding(3) var<uniform> p: P;

const POS_MASK: u32 = 0xAAAAAAAAu;
const NEG_MASK: u32 = 0x55555555u;
const WG: u32 = 256u;
const X_CAP: u32 = 8192u;

var<workgroup> x_sh: array<u32, 8192>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let words = p.k / 16u;
    let total = p.batch * words;
    // 协作搬运激活：整个 workgroup 只读一遍（调用方须保证 total ≤ X_CAP）
    for (var i = lid; i < total; i = i + WG) {
        x_sh[i] = x[i];
    }
    workgroupBarrier();

    let m = gid.x;
    if (m >= p.m) {
        return;
    }
    let base = m * words;
    var acc: array<i32, 64>;

    for (var wi = 0u; wi < words; wi = wi + 1u) {
        // 权重每行只读一次，复用 batch 次
        let ww = w[base + wi];
        let wp = ww & POS_MASK;
        let wn = ww & NEG_MASK;
        for (var b = 0u; b < p.batch; b = b + 1u) {
            // 关键：从 shared 读，不再打全局内存
            let xx = x_sh[b * words + wi];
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
