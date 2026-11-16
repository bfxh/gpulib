// 三值 GEMV（workgroup tiling 版）：协作读一块权重到共享内存。
//
// 一个 workgroup（256 线程）处理 256 行；K 方向按 KB=32 word 分块。
// 每块：256 行 × 32 word = 8192 word = 32 KB 共享内存。
//
// 加载时：idx = i*256 + lid，warp 内 32 线程的 idx 连续 → 同一行的 32 个连续
// word → 全局地址连续（coalesced）。
// 计算时：每线程读共享内存里自己那一行的 32 个连续 word（局部性）。
//
// 这样同时拿到「warp 内合并」和「线程内局部」，是 swizzle 缺失的那一半。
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

const POS_MASK: u32 = 0xAAAAAAAAu;
const NEG_MASK: u32 = 0x55555555u;
const ROWS: u32 = 256u;
const KB: u32 = 32u;

var<workgroup> smem: array<u32, 8192>; // ROWS * KB

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m0 = wid.x * ROWS;
    if (m0 >= p.m) {
        return;
    }
    let words = p.k / 16u;
    var acc = 0i;

    for (var k0 = 0u; k0 < words; k0 = k0 + KB) {
        // 协作加载 8192 个 word（256 线程各 32 个）
        for (var i = 0u; i < KB; i = i + 1u) {
            let idx = i * ROWS + lid.x;
            let row = idx / KB;
            let col = idx % KB;
            let gm = m0 + row;
            if (gm < p.m && k0 + col < words) {
                smem[idx] = w[gm * words + k0 + col];
            } else {
                smem[idx] = 0u;
            }
        }
        workgroupBarrier();

        // 每个线程算自己那一行的 KB 个 word
        let base = lid.x * KB;
        for (var j = 0u; j < KB; j = j + 1u) {
            let wi = k0 + j;
            if (wi >= words) {
                break;
            }
            let ww = smem[base + j];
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
        workgroupBarrier();
    }

    let m = m0 + lid.x;
    if (m < p.m) {
        y[m] = acc;
    }
}
