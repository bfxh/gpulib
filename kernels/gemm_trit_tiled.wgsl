// 三值 GEMM（线程粗化 + batch 分块）
//
// 动机（bench_gemm_diag）：完整版 43~52% 的时间在读激活上，瓶颈是**指令条数**
// 而非带宽——每线程要执行 128 × (1 + 64) = 8320 条 OpLoad。
//
// 做法：每线程一次算 R 行，x 读一次被 R 行复用；同时把 batch 切成 B 一块，
// 让累加器数量维持在 64（R × B），不爆寄存器。
//
//   单行：128 × (1 + 64) = 8320 load / 128×64 MAC = 1.02 load/MAC
//   本版：128 × (4 + 16) = 2560 load / 块，共 4 块 → 0.31 load/MAC
//
// 预期：load 减到约 1/3，若瓶颈确在指令发射，吞吐应显著上升。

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
const R: u32 = 4u;   // 每线程行数
const B: u32 = 16u;  // 每次处理的 batch 数

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let words = p.k / 16u;
    let m0 = gid.x * R;
    if (m0 >= p.m) {
        return;
    }

    var bb = 0u;
    loop {
        if (bb >= p.batch) {
            break;
        }
        let bend = min(bb + B, p.batch);

        // R × B 个累加器（= 64，与单行版相同）
        var acc: array<i32, 64>;
        // 清零
        for (var i = 0u; i < R * B; i = i + 1u) {
            acc[i] = 0;
        }

        for (var wi = 0u; wi < words; wi = wi + 1u) {
            // 读 R 行的同一个 word
            var ww: array<u32, 4>;
            for (var r = 0u; r < R; r = r + 1u) {
                let mm = m0 + r;
                if (mm < p.m) {
                    ww[r] = w[mm * words + wi];
                } else {
                    ww[r] = 0u;
                }
            }

            // 每个 batch 读一次 x，被 R 行复用
            for (var b = bb; b < bend; b = b + 1u) {
                let xx = x[b * words + wi];
                let xp = xx & POS_MASK;
                let xn = xx & NEG_MASK;
                let xns = xn << 1u;
                let xps = xp >> 1u;
                let bi = b - bb;
                for (var r = 0u; r < R; r = r + 1u) {
                    let wp = ww[r] & POS_MASK;
                    let wn = ww[r] & NEG_MASK;
                    acc[r * B + bi] = acc[r * B + bi]
                        + i32(countOneBits(wp & xp))
                        + i32(countOneBits(wn & xn))
                        - i32(countOneBits(wp & xns))
                        - i32(countOneBits(wn & xps));
                }
            }
        }

        // 写回本块
        for (var r = 0u; r < R; r = r + 1u) {
            let mm = m0 + r;
            if (mm < p.m) {
                for (var bi = 0u; bi < B; bi = bi + 1u) {
                    let b = bb + bi;
                    if (b < bend) {
                        y[mm * p.batch + b] = acc[r * B + bi];
                    }
                }
            }
        }

        bb = bb + B;
    }
}
