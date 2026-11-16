// 三值向量点积：每 32 个 trit 打包进一个 u32（pos/neg 双位平面，与 gpu_tern 的 Pack 同布局）。
//
// 三值乘法完全用二进制位运算实现，不需要浮点乘加：
//   dot = popc(a+ & b+) + popc(a- & b-) - popc(a+ & b-) - popc(a- & b+)
// 每个线程处理一个 u32（= 32 个 trit），输出该段的局部点积。
@group(0) @binding(0) var<storage, read> a_pos: array<u32>;
@group(0) @binding(1) var<storage, read> a_neg: array<u32>;
@group(0) @binding(2) var<storage, read> b_pos: array<u32>;
@group(0) @binding(3) var<storage, read> b_neg: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<i32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&a_pos)) {
        return;
    }
    let ap = a_pos[i];
    let an = a_neg[i];
    let bp = b_pos[i];
    let bn = b_neg[i];

    let same = countOneBits(ap & bp) + countOneBits(an & bn);
    let cross = countOneBits(ap & bn) + countOneBits(an & bp);
    out[i] = i32(same) - i32(cross);
}
