// int8 定点点积：每 4 个 int8 打包成一个 u32，用硬件 dot4I8Packed 指令。
// 对齐 driftnet/src/dp4a.rs 的做法（激活 int8 + 权重三值/小整数量化）。
// NVIDIA 上映射到 dp4a（4-way int8 dot-product），不碰浮点单元。
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<i32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&a)) {
        return;
    }
    out[i] = dot4I8Packed(a[i], b[i]);
}
