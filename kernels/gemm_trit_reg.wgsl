// 三值 GEMM（寄存器级阻塞：16 个标量累加器）
//
// 对比 gemm_trit_tiled 的失败点：那一版用 `acc: array<i32, 64>`，下标是循环变量，
// SPIR-V 里无法静态化，整体降级到 local memory（等同全局内存），慢 4 倍。
//
// 本版把累加器写成 16 个**独立标量**（R=4 行 × B=4 batch），并完全展开内层，
// 使每个下标都是编译期常量 → 能驻留寄存器。
//
//   R=4 行 / 线程，B=4 batch 一块
//   load：每 word 4 次 w + 4 次 x = 8 条，被 4×4=16 次计算复用
//   单行版 1.02 load/MAC → 本版约 8/(8+32) 计算的 8 条 load，约 0.25 load/MAC

struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<i32>;
@group(0) @binding(3) var<uniform> p: P;

const POS_MASK: u32 = 0xAAAAAAAAu;
const NEG_MASK: u32 = 0x55555555u;

// 单个 (行, batch) 的三值点积
fn dot4(wp: u32, wn: u32, xp: u32, xn: u32) -> i32 {
    return i32(countOneBits(wp & xp))
        + i32(countOneBits(wn & xn))
        - i32(countOneBits(wp & (xn << 1u)))
        - i32(countOneBits(wn & (xp >> 1u)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let words = p.k / 16u;
    let m0 = gid.x * 4u;
    if (m0 + 3u >= p.m) {
        return; // 本 kernel 要求 M 是 4 的倍数
    }

    var bb = 0u;
    loop {
        if (bb + 3u >= p.batch) {
            break; // 要求 batch 是 4 的倍数
        }

        // 16 个标量累加器（静态、可驻留寄存器）
        var a00 = 0;
        var a01 = 0;
        var a02 = 0;
        var a03 = 0;
        var a10 = 0;
        var a11 = 0;
        var a12 = 0;
        var a13 = 0;
        var a20 = 0;
        var a21 = 0;
        var a22 = 0;
        var a23 = 0;
        var a30 = 0;
        var a31 = 0;
        var a32 = 0;
        var a33 = 0;

        for (var wi = 0u; wi < words; wi = wi + 1u) {
            let w0 = w[m0 * words + wi];
            let w1 = w[(m0 + 1u) * words + wi];
            let w2 = w[(m0 + 2u) * words + wi];
            let w3 = w[(m0 + 3u) * words + wi];
            let x0 = x[bb * words + wi];
            let x1 = x[(bb + 1u) * words + wi];
            let x2 = x[(bb + 2u) * words + wi];
            let x3 = x[(bb + 3u) * words + wi];

            let wp0 = w0 & POS_MASK;
            let wn0 = w0 & NEG_MASK;
            let wp1 = w1 & POS_MASK;
            let wn1 = w1 & NEG_MASK;
            let wp2 = w2 & POS_MASK;
            let wn2 = w2 & NEG_MASK;
            let wp3 = w3 & POS_MASK;
            let wn3 = w3 & NEG_MASK;

            let xp0 = x0 & POS_MASK;
            let xn0 = x0 & NEG_MASK;
            let xp1 = x1 & POS_MASK;
            let xn1 = x1 & NEG_MASK;
            let xp2 = x2 & POS_MASK;
            let xn2 = x2 & NEG_MASK;
            let xp3 = x3 & POS_MASK;
            let xn3 = x3 & NEG_MASK;

            a00 = a00 + dot4(wp0, wn0, xp0, xn0);
            a01 = a01 + dot4(wp0, wn0, xp1, xn1);
            a02 = a02 + dot4(wp0, wn0, xp2, xn2);
            a03 = a03 + dot4(wp0, wn0, xp3, xn3);

            a10 = a10 + dot4(wp1, wn1, xp0, xn0);
            a11 = a11 + dot4(wp1, wn1, xp1, xn1);
            a12 = a12 + dot4(wp1, wn1, xp2, xn2);
            a13 = a13 + dot4(wp1, wn1, xp3, xn3);

            a20 = a20 + dot4(wp2, wn2, xp0, xn0);
            a21 = a21 + dot4(wp2, wn2, xp1, xn1);
            a22 = a22 + dot4(wp2, wn2, xp2, xn2);
            a23 = a23 + dot4(wp2, wn2, xp3, xn3);

            a30 = a30 + dot4(wp3, wn3, xp0, xn0);
            a31 = a31 + dot4(wp3, wn3, xp1, xn1);
            a32 = a32 + dot4(wp3, wn3, xp2, xn2);
            a33 = a33 + dot4(wp3, wn3, xp3, xn3);
        }

        y[m0 * p.batch + bb] = a00;
        y[m0 * p.batch + bb + 1u] = a01;
        y[m0 * p.batch + bb + 2u] = a02;
        y[m0 * p.batch + bb + 3u] = a03;

        y[(m0 + 1u) * p.batch + bb] = a10;
        y[(m0 + 1u) * p.batch + bb + 1u] = a11;
        y[(m0 + 1u) * p.batch + bb + 2u] = a12;
        y[(m0 + 1u) * p.batch + bb + 3u] = a13;

        y[(m0 + 2u) * p.batch + bb] = a20;
        y[(m0 + 2u) * p.batch + bb + 1u] = a21;
        y[(m0 + 2u) * p.batch + bb + 2u] = a22;
        y[(m0 + 2u) * p.batch + bb + 3u] = a23;

        y[(m0 + 3u) * p.batch + bb] = a30;
        y[(m0 + 3u) * p.batch + bb + 1u] = a31;
        y[(m0 + 3u) * p.batch + bb + 2u] = a32;
        y[(m0 + 3u) * p.batch + bb + 3u] = a33;

        bb = bb + 4u;
    }
}
