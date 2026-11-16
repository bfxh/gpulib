// 共享 tile 版 fused conv（2x 上采样融合）。
// 一个 workgroup 覆盖 tile×tile 输出像素 × 32 或 128 个输出通道；
// 低分辨率输入 tile（10×10，行宽补到 12）先协作搬进 workgroup 内存，
// 之后每个 tap 从共享内存取数，砍掉「每个输出线程各自读一遍 3×3×cin 补丁」的 L2 流量。
// 线程映射与 CONV_I8_OC4 相同：每线程 8 oc × 8 px（16 个 vec4 累加器）。
struct P { cout: u32, cin: u32, h: u32, w: u32, words: u32, batch: u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wgt: array<u32>;
@group(0) @binding(2) var<storage, read> scale: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> ga: array<f32>;
@group(0) @binding(5) var<storage, read> gb: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<uniform> p: P;

// 分块通道数：16 → tile 16×10×12（7.5 KB），barrier 减半。
const CH: u32 = 16u;
const WG: u32 = 128u;
var<workgroup> tile: array<f32, 1920>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid3: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
    let tid = lid3.x;
    let tn = min(p.h, 16u);          // 8 或 16
    let ppr = tn / 8u;               // 每行像素线程数
    let pxy = tn * ppr;              // 像素线程总数：8 或 32
    let ocg = WG / pxy;              // oc 组数
    let oc_per = ocg * 8u;           // 每 workgroup 负责的通道数：128 或 32
    let blocks = p.cout / oc_per;
    let tpr = p.w / tn;
    let per_img = tpr * (p.h / tn) * blocks;
    let wid = wid3.x + wid3.y * 65535u;
    if (wid >= per_img * p.batch) { return; }

    let b = wid / per_img;
    let r0 = wid % per_img;
    let blk = r0 % blocks;
    let t = r0 / blocks;
    let ty = t / tpr;
    let tx = t % tpr;
    let oy0 = ty * tn;
    let ox0 = tx * tn;
    let oc0 = blk * oc_per + (tid / pxy) * 8u;
    let pt = tid % pxy;
    let yy = pt / ppr;
    let xx = (pt % ppr) * 8u;

    let ih = p.h / 2u;
    let iw = p.w / 2u;
    let iplane = ih * iw;
    let plane = p.h * p.w;
    let ibase = b * p.cin * iplane;
    let obase = b * p.cout * plane;
    // 输出 (oy0+yy, ox0+xx) 的 tap 落在低分辨率 (yy+ky+1)/2 行；
    // 所以 tile 左上角对应 oy0/2-1（可能为 -1，越界补 0）。
    let base_r = i32(oy0 / 2u) - 1;
    let base_c = i32(ox0 / 2u) - 1;

    // 完全展开：所有下标都是字面量，Naga 才能把累加器/权重提升到寄存器。
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);
    var acc8 = vec4<f32>(0.0);
    var acc9 = vec4<f32>(0.0);
    var acc10 = vec4<f32>(0.0);
    var acc11 = vec4<f32>(0.0);
    var acc12 = vec4<f32>(0.0);
    var acc13 = vec4<f32>(0.0);
    var acc14 = vec4<f32>(0.0);
    var acc15 = vec4<f32>(0.0);

    let nchunk = p.cin / CH;
    for (var ck = 0u; ck < nchunk; ck = ck + 1u) {
        let c0 = ck * CH;
        workgroupBarrier();
        for (var i = tid; i < CH * 100u; i = i + WG) {
            let c = i / 100u;
            let rem = i % 100u;
            let rr = rem / 10u;
            let cc = rem % 10u;
            let gy = base_r + i32(rr);
            let gx = base_c + i32(cc);
            var v = 0.0;
            if (gy >= 0 && gy < i32(ih) && gx >= 0 && gx < i32(iw)) {
                v = inp[ibase + ((c0 + c) * ih + u32(gy)) * iw + u32(gx)];
            }
            tile[c * 120u + rr * 12u + cc] = v;
        }
        workgroupBarrier();

        for (var g = 0u; g < CH * 9u / 4u; g = g + 1u) {
            let wb = c0 / 4u * 9u + g;
            let w0 = unpack4x8snorm(wgt[(oc0 + 0u) * p.words + wb]) * 127.0;
            let w1 = unpack4x8snorm(wgt[(oc0 + 1u) * p.words + wb]) * 127.0;
            let w2 = unpack4x8snorm(wgt[(oc0 + 2u) * p.words + wb]) * 127.0;
            let w3 = unpack4x8snorm(wgt[(oc0 + 3u) * p.words + wb]) * 127.0;
            let w4 = unpack4x8snorm(wgt[(oc0 + 4u) * p.words + wb]) * 127.0;
            let w5 = unpack4x8snorm(wgt[(oc0 + 5u) * p.words + wb]) * 127.0;
            let w6 = unpack4x8snorm(wgt[(oc0 + 6u) * p.words + wb]) * 127.0;
            let w7 = unpack4x8snorm(wgt[(oc0 + 7u) * p.words + wb]) * 127.0;
            {
                let k = g * 4u + 0u;
                let c = k / 9u;
                let tap = k % 9u;
                let ky = tap / 3u;
                let kx = tap % 3u;
                let dr = (yy + ky + 1u) / 2u;
                let rb = c * 120u + dr * 12u;
                let cb = xx + kx + 1u;
                let lo = vec4<f32>(
                    tile[rb + cb / 2u],
                    tile[rb + (cb + 1u) / 2u],
                    tile[rb + (cb + 2u) / 2u],
                    tile[rb + (cb + 3u) / 2u],
                );
                let hi = vec4<f32>(
                    tile[rb + (cb + 4u) / 2u],
                    tile[rb + (cb + 5u) / 2u],
                    tile[rb + (cb + 6u) / 2u],
                    tile[rb + (cb + 7u) / 2u],
                );
                acc0 = acc0 + lo * w0.x;
                acc1 = acc1 + hi * w0.x;
                acc2 = acc2 + lo * w1.x;
                acc3 = acc3 + hi * w1.x;
                acc4 = acc4 + lo * w2.x;
                acc5 = acc5 + hi * w2.x;
                acc6 = acc6 + lo * w3.x;
                acc7 = acc7 + hi * w3.x;
                acc8 = acc8 + lo * w4.x;
                acc9 = acc9 + hi * w4.x;
                acc10 = acc10 + lo * w5.x;
                acc11 = acc11 + hi * w5.x;
                acc12 = acc12 + lo * w6.x;
                acc13 = acc13 + hi * w6.x;
                acc14 = acc14 + lo * w7.x;
                acc15 = acc15 + hi * w7.x;
            }
            {
                let k = g * 4u + 1u;
                let c = k / 9u;
                let tap = k % 9u;
                let ky = tap / 3u;
                let kx = tap % 3u;
                let dr = (yy + ky + 1u) / 2u;
                let rb = c * 120u + dr * 12u;
                let cb = xx + kx + 1u;
                let lo = vec4<f32>(
                    tile[rb + cb / 2u],
                    tile[rb + (cb + 1u) / 2u],
                    tile[rb + (cb + 2u) / 2u],
                    tile[rb + (cb + 3u) / 2u],
                );
                let hi = vec4<f32>(
                    tile[rb + (cb + 4u) / 2u],
                    tile[rb + (cb + 5u) / 2u],
                    tile[rb + (cb + 6u) / 2u],
                    tile[rb + (cb + 7u) / 2u],
                );
                acc0 = acc0 + lo * w0.y;
                acc1 = acc1 + hi * w0.y;
                acc2 = acc2 + lo * w1.y;
                acc3 = acc3 + hi * w1.y;
                acc4 = acc4 + lo * w2.y;
                acc5 = acc5 + hi * w2.y;
                acc6 = acc6 + lo * w3.y;
                acc7 = acc7 + hi * w3.y;
                acc8 = acc8 + lo * w4.y;
                acc9 = acc9 + hi * w4.y;
                acc10 = acc10 + lo * w5.y;
                acc11 = acc11 + hi * w5.y;
                acc12 = acc12 + lo * w6.y;
                acc13 = acc13 + hi * w6.y;
                acc14 = acc14 + lo * w7.y;
                acc15 = acc15 + hi * w7.y;
            }
            {
                let k = g * 4u + 2u;
                let c = k / 9u;
                let tap = k % 9u;
                let ky = tap / 3u;
                let kx = tap % 3u;
                let dr = (yy + ky + 1u) / 2u;
                let rb = c * 120u + dr * 12u;
                let cb = xx + kx + 1u;
                let lo = vec4<f32>(
                    tile[rb + cb / 2u],
                    tile[rb + (cb + 1u) / 2u],
                    tile[rb + (cb + 2u) / 2u],
                    tile[rb + (cb + 3u) / 2u],
                );
                let hi = vec4<f32>(
                    tile[rb + (cb + 4u) / 2u],
                    tile[rb + (cb + 5u) / 2u],
                    tile[rb + (cb + 6u) / 2u],
                    tile[rb + (cb + 7u) / 2u],
                );
                acc0 = acc0 + lo * w0.z;
                acc1 = acc1 + hi * w0.z;
                acc2 = acc2 + lo * w1.z;
                acc3 = acc3 + hi * w1.z;
                acc4 = acc4 + lo * w2.z;
                acc5 = acc5 + hi * w2.z;
                acc6 = acc6 + lo * w3.z;
                acc7 = acc7 + hi * w3.z;
                acc8 = acc8 + lo * w4.z;
                acc9 = acc9 + hi * w4.z;
                acc10 = acc10 + lo * w5.z;
                acc11 = acc11 + hi * w5.z;
                acc12 = acc12 + lo * w6.z;
                acc13 = acc13 + hi * w6.z;
                acc14 = acc14 + lo * w7.z;
                acc15 = acc15 + hi * w7.z;
            }
            {
                let k = g * 4u + 3u;
                let c = k / 9u;
                let tap = k % 9u;
                let ky = tap / 3u;
                let kx = tap % 3u;
                let dr = (yy + ky + 1u) / 2u;
                let rb = c * 120u + dr * 12u;
                let cb = xx + kx + 1u;
                let lo = vec4<f32>(
                    tile[rb + cb / 2u],
                    tile[rb + (cb + 1u) / 2u],
                    tile[rb + (cb + 2u) / 2u],
                    tile[rb + (cb + 3u) / 2u],
                );
                let hi = vec4<f32>(
                    tile[rb + (cb + 4u) / 2u],
                    tile[rb + (cb + 5u) / 2u],
                    tile[rb + (cb + 6u) / 2u],
                    tile[rb + (cb + 7u) / 2u],
                );
                acc0 = acc0 + lo * w0.w;
                acc1 = acc1 + hi * w0.w;
                acc2 = acc2 + lo * w1.w;
                acc3 = acc3 + hi * w1.w;
                acc4 = acc4 + lo * w2.w;
                acc5 = acc5 + hi * w2.w;
                acc6 = acc6 + lo * w3.w;
                acc7 = acc7 + hi * w3.w;
                acc8 = acc8 + lo * w4.w;
                acc9 = acc9 + hi * w4.w;
                acc10 = acc10 + lo * w5.w;
                acc11 = acc11 + hi * w5.w;
                acc12 = acc12 + lo * w6.w;
                acc13 = acc13 + hi * w6.w;
                acc14 = acc14 + lo * w7.w;
                acc15 = acc15 + hi * w7.w;
            }
        }
    }

    {
        let oc = oc0 + 0u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc0;
        let hi = acc1;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 1u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc2;
        let hi = acc3;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 2u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc4;
        let hi = acc5;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 3u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc6;
        let hi = acc7;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 4u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc8;
        let hi = acc9;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 5u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc10;
        let hi = acc11;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 6u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc12;
        let hi = acc13;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
    {
        let oc = oc0 + 7u;
        let sc = scale[oc];
        let bb = bias[oc];
        let aa = ga[oc];
        let cc = gb[oc];
        let lo = acc14;
        let hi = acc15;
        let y0 = max((lo * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let y1 = max((hi * sc + vec4<f32>(bb, bb, bb, bb)) * aa + vec4<f32>(cc, cc, cc, cc), vec4<f32>(0.0));
        let base = obase + oc * plane + (oy0 + yy) * p.w + ox0 + xx;
        out[base] = y0.x;
        out[base + 1u] = y0.y;
        out[base + 2u] = y0.z;
        out[base + 3u] = y0.w;
        out[base + 4u] = y1.x;
        out[base + 5u] = y1.y;
        out[base + 6u] = y1.z;
        out[base + 7u] = y1.w;
    }
}
