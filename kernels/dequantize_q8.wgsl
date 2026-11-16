// int8 → f32 反量化：x = q as f32 * scale。4 个 int8 从一个 u32 解包（符号扩展）。
// 与 quantize_q8 对称：上传量压到 1/4，GPU 内部还原成 f32。
struct P { n: u32, scale: f32 };
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    let base = i * 4u;
    let packed = inp[i];
    for (var j = 0u; j < 4u; j = j + 1u) {
        let k = base + j;
        if (k < arrayLength(&out)) {
            // 取低 8 位后左移 24 再算术右移 24 → 符号扩展
            let raw = i32((packed >> (j * 8u)) & 0xffu) << 24u;
            let q = raw >> 24u;
            out[k] = f32(q) * p.scale;
        }
    }
}
