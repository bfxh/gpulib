// 三值 GEMV（swizzle 布局）：权重按「32 行一组转置」存储。
//
// 布局：w[((m/32) * words + wi) * 32 + (m % 32)]
//
// 这样 warp 内 32 个线程（m 连续、同属一个 32 行组）读同一个 wi 时，
// 地址是 base + wi*32 + (m%32)，**连续 32 个字** → 硬件可合并访问。
//
// 与 gemv_trit_iw.wgsl 的唯一差别就是这里的索引计算，算法完全没变。
struct P {
    m: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>; // M*K/16 words（32 行一组转置）
@group(0) @binding(1) var<storage, read> x: array<u32>; // K/16 words（交错）
@group(0) @binding(2) var<storage, read_write> y: array<i32>; // M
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
    let mg = m / 32u;
    let ml = m % 32u;
    let base = mg * words * 32u + ml;
    var acc = 0i;
    for (var wi = 0u; wi < words; wi = wi + 1u) {
        let ww = w[base + wi * 32u];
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
