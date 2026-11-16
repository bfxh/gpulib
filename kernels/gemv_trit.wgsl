// 三值 GEMV：y[m] = Σ_k W[m][k] * x[k]
// W 与 x 都是三值，用 pos/neg 双位平面表示（每 word 覆盖 32 个 trit）。
//
// 点积公式（三值乘法退化为位运算）：
//   Σ w_i * x_i = popc(wp & xp) + popc(wn & xn) - popc(wp & xn) - popc(wn & xp)
struct P {
    m: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> wpos: array<u32>; // M*K/32
@group(0) @binding(1) var<storage, read> wneg: array<u32>; // M*K/32
@group(0) @binding(2) var<storage, read> xpos: array<u32>; // K/32
@group(0) @binding(3) var<storage, read> xneg: array<u32>; // K/32
@group(0) @binding(4) var<storage, read_write> y: array<i32>; // M
@group(0) @binding(5) var<uniform> p: P;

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
        let wp = wpos[base + wi];
        let wn = wneg[base + wi];
        let xp = xpos[wi];
        let xn = xneg[wi];
        acc = acc
            + i32(countOneBits(wp & xp))
            + i32(countOneBits(wn & xn))
            - i32(countOneBits(wp & xn))
            - i32(countOneBits(wn & xp));
    }
    y[m] = acc;
}
