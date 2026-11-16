// split-K 归约：y[m][b] = sum_s partial[(m*batch+b)*S + s]
//
// 数据量小（M×batch×S 个 i32），开销应远小于主 kernel。

struct P {
    m: u32,
    k: u32,
    batch: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> partial: array<i32>;
@group(0) @binding(1) var<storage, read_write> y: array<i32>;
@group(0) @binding(2) var<uniform> p: P;

const S: u32 = 4u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let S = p.pad; // 与主 kernel 一致
    let t = gid.x;
    if (t >= p.m * p.batch) {
        return;
    }
    var sum = 0;
    for (var s = 0u; s < S; s = s + 1u) {
        sum = sum + partial[t * S + s];
    }
    y[t] = sum;
}
