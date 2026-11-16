// f32 → fp16 打包：2 个 f16 装进 1 个 u32，把回读量压到 1/2。
//
// 与 quantize_q8 的区别：不量化、不需要 scale，保留 fp16 的 10 位尾数
// （相对误差约 5e-4），可以直接当近似 f32 用。
//
// 不用 VK_KHR_16bit_storage：storage buffer 仍是 u32 数组，靠 shader 内置的
// pack2x16float 打包，所以任何支持计算着色器的设备都能跑。
struct P {
    n: u32, // 打包后的 u32 个数
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    let base = i * 2u;
    var v = vec2<f32>(0.0, 0.0);
    // 奇数长度时最后一个 u32 的 .y 补 0；显式 if 避免越界读。
    if (base < arrayLength(&inp)) {
        v.x = inp[base];
    }
    if (base + 1u < arrayLength(&inp)) {
        v.y = inp[base + 1u];
    }
    out[i] = pack2x16float(v);
}
