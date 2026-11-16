// 三值 GEMV —— ternary 专用路径（激活二值，2 次 popc/word）
//
// 与 gemv_trit.wgsl 的区别：那个是通用位串行公式，对任意权重位宽都成立，
// 每 word 需要 4 次 popc：
//   Σ = popc(wp&xp) + popc(wn&xn) - popc(wp&xn) - popc(wn&xp)
//
// 本 kernel 利用「激活二值」这一额外约束（x ∈ {-1,+1}，无 0，故 xn = ~xp），
// 代入后代数消项：
//   |wp&~xp| = |wp| - |wp&xp|
//   |wn&~xp| = |wn| - |wn&xp|
// 得到：
//   Σ = 2*(popc(wp&xp) - popc(wn&xp)) + |wn| - |wp|
//
// 于是每 word 只需 2 次 popc，而 |wp| / |wn| 是每行的常量，可预计算后随权重
// 一起存下来（wposcnt / wnegcnt）。
struct P {
    m: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> wpos: array<u32>; // M*K/32
@group(0) @binding(1) var<storage, read> wneg: array<u32>; // M*K/32
@group(0) @binding(2) var<storage, read> xbin: array<u32>; // K/32，1 表示 +1，0 表示 -1
@group(0) @binding(3) var<storage, read> wposcnt: array<u32>; // M，每行 +1 个数
@group(0) @binding(4) var<storage, read> wnegcnt: array<u32>; // M，每行 -1 个数
@group(0) @binding(5) var<storage, read_write> y: array<i32>; // M
@group(0) @binding(6) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= p.m) {
        return;
    }
    let words = p.k / 32u;
    let base = m * words;
    var acc = 0i;
    for (var wi = 0u; wi < words; wi = wi + 1u) {
        let xp = xbin[wi];
        acc = acc
            + 2i * (i32(countOneBits(wpos[base + wi] & xp)) - i32(countOneBits(wneg[base + wi] & xp)));
    }
    acc = acc + i32(wnegcnt[m]) - i32(wposcnt[m]);
    y[m] = acc;
}
