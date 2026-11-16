// 三值全连接层——原样迁移自 driftnet/crates/driftnet/src/gpu.rs 的 FC kernel。
// binding 顺序与 gpulib 的 dispatch(buffers) 一致：
//   0 z, 1 pos, 2 neg, 3 scale, 4 bias, 5 out, 6 uniform P
struct P { rows: u32, cols: u32, words: u32, batch: u32 };
@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read> pos: array<u32>;
@group(0) @binding(2) var<storage, read> neg: array<u32>;
@group(0) @binding(3) var<storage, read> scale: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: P;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (65535u * 64u);
    // 每线程 4 个连续行：共用同一条 z（z 只有 cols 个 f32，4 行一起用能把它的 load 摊薄 4×），
    // 并给出 4 条独立的累加链。
    let per = p.rows / 4u;
    if (idx >= p.batch * per) { return; }
    let b = idx / per;
    let r0 = (idx % per) * 4u;
    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    let zbase = b * p.cols;
    let rb = r0 * p.words;
    let full = p.cols / 32u;
    // 每个字装 32 个 trit：先取一次字，再按位无分支累加。
    for (var w = 0u; w < full; w = w + 1u) {
        let p0 = pos[rb + w];
        let n0 = neg[rb + w];
        let p1 = pos[rb + p.words + w];
        let n1 = neg[rb + p.words + w];
        let p2 = pos[rb + 2u * p.words + w];
        let n2 = neg[rb + 2u * p.words + w];
        let p3 = pos[rb + 3u * p.words + w];
        let n3 = neg[rb + 3u * p.words + w];
        for (var j = 0u; j < 32u; j = j + 1u) {
            let v = z[zbase + w * 32u + j];
            let bit = 1u << j;
            s0 = s0 + select(0.0, v, (p0 & bit) != 0u) - select(0.0, v, (n0 & bit) != 0u);
            s1 = s1 + select(0.0, v, (p1 & bit) != 0u) - select(0.0, v, (n1 & bit) != 0u);
            s2 = s2 + select(0.0, v, (p2 & bit) != 0u) - select(0.0, v, (n2 & bit) != 0u);
            s3 = s3 + select(0.0, v, (p3 & bit) != 0u) - select(0.0, v, (n3 & bit) != 0u);
        }
    }
    // cols 不是 32 的倍数时补尾巴
    for (var k = full * 32u; k < p.cols; k = k + 1u) {
        let v = z[zbase + k];
        let bit = 1u << (k % 32u);
        let w = k / 32u;
        s0 = s0 + select(0.0, v, (pos[rb + w] & bit) != 0u)
                - select(0.0, v, (neg[rb + w] & bit) != 0u);
        s1 = s1 + select(0.0, v, (pos[rb + p.words + w] & bit) != 0u)
                - select(0.0, v, (neg[rb + p.words + w] & bit) != 0u);
        s2 = s2 + select(0.0, v, (pos[rb + 2u * p.words + w] & bit) != 0u)
                - select(0.0, v, (neg[rb + 2u * p.words + w] & bit) != 0u);
        s3 = s3 + select(0.0, v, (pos[rb + 3u * p.words + w] & bit) != 0u)
                - select(0.0, v, (neg[rb + 3u * p.words + w] & bit) != 0u);
    }
    let o = b * p.rows + r0;
    out[o] = s0 * scale[r0] + bias[r0];
    out[o + 1u] = s1 * scale[r0 + 1u] + bias[r0 + 1u];
    out[o + 2u] = s2 * scale[r0 + 2u] + bias[r0 + 2u];
    out[o + 3u] = s3 * scale[r0 + 3u] + bias[r0 + 3u];
}
