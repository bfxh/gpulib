// 三进制归约：pos/neg 双位平面，每 word 覆盖 32 个 trit。
// 数据量 = int8 的 1/4（2 bit/参数 vs 8 bit/参数）。
struct P {
    n: u32, // word 数（每个 word 覆盖 32 个 trit）
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<storage, read> pos: array<u32>;
@group(0) @binding(1) var<storage, read> neg: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    // 32 个 trit 的带符号和 = popc(pos) - popc(neg)
    let pp = countOneBits(pos[i]);
    let nn = countOneBits(neg[i]);
    out[i] = u32(i32(pp) - i32(nn));
}
