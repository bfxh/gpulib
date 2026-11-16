// SWD 排序：每列一个 workgroup 的 key-value 双调排序（2048 元素上限）。
// 迁移自 driftnet/crates/trit-grad/src/gpu/swd_sort_src.rs（SWD_SORT）。
//
// 布局：输入 x 行主序 x[i * nproj + col]；输出 s / ip 列主序 [col * rows + i]。
//
// 与原 kernel 的唯一差异：原实现用
//     k[i] = select(x[i * d.nproj + col], 1e30, i >= d.rows);
// 兜底。WGSL 的 select 会先求值两个分支，当 i >= rows 时那是一次**越界读**
// （原项目靠 Vulkan 的 robustBufferAccess 才没炸）。这里改成显式 if，语义相同且不越界。
struct D {
    rows: u32,
    nproj: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> ip: array<f32>;
@group(0) @binding(3) var<uniform> d: D;

var<workgroup> k: array<f32, 2048>;
var<workgroup> v: array<f32, 2048>;

fn cs(i: u32, j: u32, asc: bool) {
    let a = k[i];
    let b = k[j];
    if ((a > b) == asc) {
        k[i] = b;
        k[j] = a;
        let t = v[i];
        v[i] = v[j];
        v[j] = t;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let col = wid.x;
    if (col >= d.nproj) {
        return;
    }
    for (var t = 0u; t < 8u; t = t + 1u) {
        let i = lid.x + t * 256u;
        if (i < d.rows) {
            k[i] = x[i * d.nproj + col];
        } else {
            k[i] = 1e30;
        }
        v[i] = f32(i);
    }
    workgroupBarrier();

    // 双调排序：升序（与 CPU 参考一致）。
    for (var size = 2u; size <= 2048u; size = size * 2u) {
        for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
            for (var t = 0u; t < 8u; t = t + 1u) {
                let i = lid.x + t * 256u;
                let j = i ^ stride;
                if (j > i) {
                    cs(i, j, (i & size) == 0u);
                }
            }
            workgroupBarrier();
        }
    }

    for (var t = 0u; t < 8u; t = t + 1u) {
        let i = lid.x + t * 256u;
        if (i < d.rows) {
            s[col * d.rows + i] = k[i];
            ip[col * d.rows + i] = v[i];
        }
    }
}
