// 纯二进制 kernel：逐字（32 bit）计算汉明距离 = popc(a ^ b)。
// 1 bit/元素，每 32 个元素打包成一个 u32；NVIDIA 上走 LOP3 + POPC，不碰浮点/整数乘加。
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&a)) {
        return;
    }
    out[i] = countOneBits(a[i] ^ b[i]);
}
