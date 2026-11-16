// SWD 差值：dp 按 P 的原索引写回行主序，每列归约 loss 到 lp。
// 迁移自 driftnet/crates/trit-grad/src/gpu/swd_sort_src.rs（SWD_DIFF）。
//
// diff = 2 * (sp - sq) / count
// dp[原索引 * nproj + col] = diff
// lp[col] = Σ diff² * count * 0.25  （= Σ (sp - sq)² / count）
struct D {
    rows: u32,
    nproj: u32,
    count: f32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> sp: array<f32>;
@group(0) @binding(1) var<storage, read> sq: array<f32>;
@group(0) @binding(2) var<storage, read> ip: array<f32>;
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;
@group(0) @binding(4) var<storage, read_write> lp: array<f32>;
@group(0) @binding(5) var<uniform> d: D;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let col = wid.x;
    if (col >= d.nproj) {
        return;
    }
    var acc = 0.0;
    for (var t = 0u; t < 8u; t = t + 1u) {
        let i = lid.x + t * 256u;
        if (i >= d.rows) {
            break;
        }
        let diff = 2.0 * (sp[col * d.rows + i] - sq[col * d.rows + i]) / d.count;
        dp[u32(ip[col * d.rows + i]) * d.nproj + col] = diff;
        acc = acc + diff * diff * d.count * 0.25;
    }
    red[lid.x] = acc;
    workgroupBarrier();
    // 树形归约：log2(256) = 8 步，每步一半线程并行。
    // 原来只有线程 0 串行加 256 次，这里是 8 步并行（每步后仍需 barrier 保证可见性）。
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (lid.x < stride) {
            red[lid.x] = red[lid.x] + red[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        lp[col] = red[0];
    }
}
