// 诊断用：与 gemm_trit_batch 结构完全相同，但激活用常量、不读内存。
//
// 用来区分「ALU 受限」与「访存/延迟受限」：
//   - 若本 kernel 比完整版快很多 → 瓶颈在访存
//   - 若几乎一样快 → 瓶颈在 ALU，且已到顶

struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16 words（交错）
@group(0) @binding(1) var<storage, read> x: array<u32>; // 保留绑定但不读
@group(0) @binding(2) var<storage, read_write> y: array<i32>;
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
        let ww = w[base + wi];
        let wp = ww & POS_MASK;
        let wn = ww & NEG_MASK;
        for (var b = 0u; b < p.batch; b = b + 1u) {
            // 关键差异：不读 x，用常量
            let xp = 0xAAAAAAAAu;
            acc[b] = acc[b]
                + i32(countOneBits(wp & xp))
                + i32(countOneBits(wn & (xp >> 1u)))
                - i32(countOneBits(wp & (xp >> 1u)))
                - i32(countOneBits(wn & xp));
        }
    }

    for (var b = 0u; b < p.batch; b = b + 1u) {
        y[m * p.batch + b] = acc[b];
    }
}
