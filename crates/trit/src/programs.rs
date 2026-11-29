//! 用通用 SIMT IR 组装具体程序。
//!
//! 这里不是新的手写 PTX 模板：shared 分配、tile 搬运、barrier、warp 归约
//! 全部由 `ir` 的公开 API 表达，再由 `Kernel::to_ptx()` lowering。目前有
//! shared-tile 三值 GEMM、warp-per-row 三值 GEMV（各含 f32 epilogue），
//! 以及 naive / shared-tile / vec4 写回 / vec4 pair 的 2x 上采样 3×3 conv
//! （packed i8 权重 + affine/ReLU）。

use crate::conv::Conv2xFusedSpec;
use crate::ir::{DType, Expr, Kernel, Stmt};

/// 三值 GEMM，16×16 输出块，K 按 32 word 分块搬进 shared。
///
/// 约束与手写 `lower_ptx_shared` 一致：`k % 1024 == 0`、`m/n` 任意。
/// binding 顺序：`wpos,wneg,xpos,xneg,params,y`，params 为 `[m,n,words]`。
pub fn ternary_gemm_shared(entry: &str) -> Kernel {
    gemm_shared_impl(entry, false)
}

/// 与 `ternary_gemm_shared` 同一套 tile 搬运，输出走
/// `max(acc * scale[row] + bias[row], 0)` 的 f32 epilogue。
///
/// binding 顺序：`wpos,wneg,xpos,xneg,params,scale,bias,y`；
/// `scale` / `bias` 长度均为 `m`。
pub fn ternary_gemm_shared_epilogue(entry: &str) -> Kernel {
    gemm_shared_impl(entry, true)
}

fn gemm_shared_impl(entry: &str, epilogue: bool) -> Kernel {
    let params: Vec<&str> = if epilogue {
        vec![
            "wpos", "wneg", "xpos", "xneg", "params", "scale", "bias", "y",
        ]
    } else {
        vec!["wpos", "wneg", "xpos", "xneg", "params", "y"]
    };
    let mut k = Kernel::new(entry, &params, [16, 16, 1]);

    k.body.push(Stmt::shared("swp", 16 * 33 * 4));
    k.body.push(Stmt::shared("swn", 16 * 33 * 4));
    k.body.push(Stmt::shared("sxp", 16 * 33 * 4));
    k.body.push(Stmt::shared("sxn", 16 * 33 * 4));

    let br = Expr::block_y().shl(Expr::u32(4));
    let bc = Expr::block_x().shl(Expr::u32(4));
    let tid = Expr::thread_y().shl(Expr::u32(4)).add(Expr::thread_x());
    let words = Expr::load(Expr::param(4), Expr::u32(2), DType::U32);
    let m = Expr::load(Expr::param(4), Expr::u32(0), DType::U32);
    let n = Expr::load(Expr::param(4), Expr::u32(1), DType::U32);

    k.body.push(Stmt::let_("m", m.clone()));
    k.body.push(Stmt::let_("n", n.clone()));
    k.body.push(Stmt::let_("words", words.clone()));
    k.body.push(Stmt::let_("br", br));
    k.body.push(Stmt::let_("bc", bc));
    k.body.push(Stmt::let_("tid", tid));
    k.body.push(Stmt::let_("chunks", words.shr(Expr::u32(5))));

    let load_body = {
        let i = Expr::var("i");
        let idx = Expr::var("tid").add(i.shl(Expr::u32(8)));
        let wrow = idx.clone().shr(Expr::u32(5));
        let word = idx.and(Expr::u32(31));
        let wg = Expr::var("br").add(wrow.clone());
        let xg = Expr::var("bc").add(wrow.clone());
        let chunk_word = Expr::var("chunk").shl(Expr::u32(5)).add(word.clone());
        let w_off = wg.clone().mul(Expr::var("words")).add(chunk_word.clone());
        let x_off = xg.clone().mul(Expr::var("words")).add(chunk_word);
        let s_off = wrow.mul(Expr::u32(33)).add(word);

        vec![
            Stmt::let_("wg", wg.clone()),
            Stmt::let_("xg", xg.clone()),
            Stmt::let_("w_off", w_off),
            Stmt::let_("x_off", x_off),
            Stmt::let_("s_off", s_off.clone()),
            Stmt::var("wp", DType::U32, Expr::u32(0)),
            Stmt::var("wn", DType::U32, Expr::u32(0)),
            Stmt::var("xp", DType::U32, Expr::u32(0)),
            Stmt::var("xn", DType::U32, Expr::u32(0)),
            Stmt::if_(
                wg.lt(Expr::var("m")),
                vec![
                    Stmt::assign(
                        "wp",
                        Expr::load(Expr::param(0), Expr::var("w_off"), DType::U32),
                    ),
                    Stmt::assign(
                        "wn",
                        Expr::load(Expr::param(1), Expr::var("w_off"), DType::U32),
                    ),
                ],
            ),
            Stmt::if_(
                xg.lt(Expr::var("n")),
                vec![
                    Stmt::assign(
                        "xp",
                        Expr::load(Expr::param(2), Expr::var("x_off"), DType::U32),
                    ),
                    Stmt::assign(
                        "xn",
                        Expr::load(Expr::param(3), Expr::var("x_off"), DType::U32),
                    ),
                ],
            ),
            Stmt::shared_store("swp", s_off.clone(), Expr::var("wp"), DType::U32),
            Stmt::shared_store("swn", s_off.clone(), Expr::var("wn"), DType::U32),
            Stmt::shared_store("sxp", s_off.clone(), Expr::var("xp"), DType::U32),
            Stmt::shared_store("sxn", s_off, Expr::var("xn"), DType::U32),
        ]
    };

    let compute_body = {
        let w = Expr::var("k");
        let sr = Expr::thread_y().mul(Expr::u32(33)).add(w.clone());
        let sc = Expr::thread_x().mul(Expr::u32(33)).add(w);

        vec![
            Stmt::let_("wp", Expr::shared_load("swp", sr.clone(), DType::U32)),
            Stmt::let_("wn", Expr::shared_load("swn", sr.clone(), DType::U32)),
            Stmt::let_("xp", Expr::shared_load("sxp", sc.clone(), DType::U32)),
            Stmt::let_("xn", Expr::shared_load("sxn", sc, DType::U32)),
            Stmt::assign(
                "acc",
                Expr::var("acc")
                    .add(Expr::popc(Expr::var("wp").and(Expr::var("xp"))))
                    .add(Expr::popc(Expr::var("wn").and(Expr::var("xn"))))
                    .sub(Expr::popc(Expr::var("wp").and(Expr::var("xn"))))
                    .sub(Expr::popc(Expr::var("wn").and(Expr::var("xp")))),
            ),
        ]
    };

    k.body.push(Stmt::var("acc", DType::I32, Expr::i32(0)));
    k.body.push(Stmt::for_(
        "chunk",
        Expr::u32(0),
        Expr::var("chunks"),
        vec![
            Stmt::for_("i", Expr::u32(0), Expr::u32(2), load_body),
            Stmt::Barrier,
            Stmt::for_("k", Expr::u32(0), Expr::u32(32), compute_body),
            Stmt::Barrier,
        ],
    ));

    let orow = Expr::var("br").add(Expr::thread_y());
    let ocol = Expr::var("bc").add(Expr::thread_x());
    let y_off = orow.clone().mul(Expr::var("n")).add(ocol.clone());

    let out_stmt = if epilogue {
        let row = orow.clone();
        let value = Expr::var("acc")
            .to_f32()
            .mul(Expr::load(Expr::param(5), row.clone(), DType::F32))
            .add(Expr::load(Expr::param(6), row, DType::F32))
            .max(Expr::f32(0.0));
        Stmt::store(Expr::param(7), y_off, value, DType::F32)
    } else {
        Stmt::store(Expr::param(5), y_off, Expr::var("acc"), DType::I32)
    };

    k.body.push(Stmt::if_(
        orow.lt(Expr::var("m")),
        vec![Stmt::if_(ocol.lt(Expr::var("n")), vec![out_stmt])],
    ));

    k
}

/// 三值 GEMV：一个 warp 处理一行，lane 按 32 word 步长遍历，
/// `shfl.sync.down` 归约后由 lane0 写 `i32`。
///
/// binding 顺序：`wpos,wneg,xpos,xneg,params,y`；params 为 `[m,words]`；
/// workgroup 256（8 warps），grid 为 `ceil(m/8)`。
pub fn ternary_gemv(entry: &str) -> Kernel {
    gemv_impl(entry, false)
}

/// 与 `ternary_gemv` 同一套 warp 归约，lane0 写
/// `max(acc * scale[row] + bias[row], 0)` 的 f32。
///
/// binding 顺序：`wpos,wneg,xpos,xneg,params,scale,bias,y`；
/// `scale` / `bias` 长度均为 `m`。
pub fn ternary_gemv_epilogue(entry: &str) -> Kernel {
    gemv_impl(entry, true)
}

fn gemv_impl(entry: &str, epilogue: bool) -> Kernel {
    let params: Vec<&str> = if epilogue {
        vec![
            "wpos", "wneg", "xpos", "xneg", "params", "scale", "bias", "y",
        ]
    } else {
        vec!["wpos", "wneg", "xpos", "xneg", "params", "y"]
    };
    let mut k = Kernel::new(entry, &params, [256, 1, 1]);

    let m = Expr::load(Expr::param(4), Expr::u32(0), DType::U32);
    let words = Expr::load(Expr::param(4), Expr::u32(1), DType::U32);
    let tid = Expr::thread_x();
    let lane = tid.clone().and(Expr::u32(31));
    let warp = tid.shr(Expr::u32(5));
    let row = Expr::block_x().shl(Expr::u32(3)).add(warp);

    k.body.push(Stmt::let_("m", m.clone()));
    k.body.push(Stmt::let_("words", words.clone()));
    k.body.push(Stmt::let_("lane", lane.clone()));
    k.body.push(Stmt::let_("row", row.clone()));
    k.body.push(Stmt::var("acc", DType::I32, Expr::i32(0)));

    let loop_body = {
        let base = Expr::var("row").mul(Expr::var("words"));
        let woff = base.add(Expr::var("i"));
        vec![
            Stmt::let_("wp", Expr::load(Expr::param(0), woff.clone(), DType::U32)),
            Stmt::let_("wn", Expr::load(Expr::param(1), woff, DType::U32)),
            Stmt::let_("xp", Expr::load(Expr::param(2), Expr::var("i"), DType::U32)),
            Stmt::let_("xn", Expr::load(Expr::param(3), Expr::var("i"), DType::U32)),
            Stmt::assign(
                "acc",
                Expr::var("acc")
                    .add(Expr::popc(Expr::var("wp").and(Expr::var("xp"))))
                    .add(Expr::popc(Expr::var("wn").and(Expr::var("xn"))))
                    .sub(Expr::popc(Expr::var("wp").and(Expr::var("xn"))))
                    .sub(Expr::popc(Expr::var("wn").and(Expr::var("xp")))),
            ),
        ]
    };

    let mut inner = vec![Stmt::for_step(
        "i",
        Expr::var("lane"),
        Expr::var("words"),
        Expr::u32(32),
        loop_body,
    )];
    for (name, delta) in [("s16", 16), ("s8", 8), ("s4", 4), ("s2", 2), ("s1", 1)] {
        inner.push(Stmt::let_(
            name,
            Expr::var("acc").shfl_down(Expr::u32(delta)),
        ));
        inner.push(Stmt::assign("acc", Expr::var("acc").add(Expr::var(name))));
    }

    let out_stmt = if epilogue {
        let value = Expr::var("acc")
            .to_f32()
            .mul(Expr::load(Expr::param(5), Expr::var("row"), DType::F32))
            .add(Expr::load(Expr::param(6), Expr::var("row"), DType::F32))
            .max(Expr::f32(0.0));
        Stmt::store(Expr::param(7), Expr::var("row"), value, DType::F32)
    } else {
        Stmt::store(
            Expr::param(5),
            Expr::var("row"),
            Expr::var("acc"),
            DType::I32,
        )
    };
    inner.push(Stmt::if_(
        Expr::var("lane").eq(Expr::u32(0)),
        vec![out_stmt],
    ));

    k.body.push(Stmt::if_(row.lt(Expr::var("m")), inner));

    k
}

/// naive 2x 上采样 3×3 conv + `max((acc*scale+bias)*ga+gb,0)`。
///
/// 一个线程算一个输出像素，直接读全局内存；packed i8 权重用 `bfe.s32`。
/// binding 顺序：`inp,wgt,scale,bias,ga,gb,out`。
/// 约束：`h/w` 为偶数、`cin % 4 == 0`、`cin*9` 能被 4 整除。
pub fn conv2x_naive(entry: &str, spec: Conv2xFusedSpec) -> Kernel {
    let mut k = Kernel::new(
        entry,
        &["inp", "wgt", "scale", "bias", "ga", "gb", "out"],
        [256, 1, 1],
    );

    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let words = spec.words();
    let total = spec.cout * spec.h * spec.w;
    let h = spec.h;
    let w = spec.w;

    let out_idx = Expr::block_x().mul(Expr::u32(256)).add(Expr::thread_x());
    k.body.push(Stmt::let_("out_idx", out_idx.clone()));

    let x = out_idx.clone().rem(Expr::u32(w as u32));
    let flat = out_idx.clone().div(Expr::u32(w as u32));
    let oc = flat.clone().div(Expr::u32(h as u32));
    let oy = flat.rem(Expr::u32(h as u32));

    k.body.push(Stmt::if_(
        out_idx.clone().lt(Expr::u32(total as u32)),
        vec![
            Stmt::let_("x", x),
            Stmt::let_("oc", oc.clone()),
            Stmt::let_("oy", oy),
            Stmt::var("acc", DType::F32, Expr::f32(0.0)),
            Stmt::for_(
                "c",
                Expr::u32(0),
                Expr::u32(spec.cin as u32),
                vec![Stmt::for_(
                    "ky",
                    Expr::u32(0),
                    Expr::u32(3),
                    vec![Stmt::for_(
                        "kx",
                        Expr::u32(0),
                        Expr::u32(3),
                        vec![
                            Stmt::let_(
                                "tap",
                                Expr::var("ky").mul(Expr::u32(3)).add(Expr::var("kx")),
                            ),
                            Stmt::let_(
                                "k_index",
                                Expr::var("c").mul(Expr::u32(9)).add(Expr::var("tap")),
                            ),
                            Stmt::let_("word", Expr::var("k_index").clone().div(Expr::u32(4))),
                            Stmt::let_(
                                "shift",
                                Expr::var("k_index").rem(Expr::u32(4)).shl(Expr::u32(3)),
                            ),
                            Stmt::let_(
                                "iy1",
                                Expr::var("oy")
                                    .add(Expr::var("ky"))
                                    .add(Expr::u32(1))
                                    .shr(Expr::u32(1)),
                            ),
                            Stmt::let_(
                                "ix1",
                                Expr::var("x")
                                    .add(Expr::var("kx"))
                                    .add(Expr::u32(1))
                                    .shr(Expr::u32(1)),
                            ),
                            Stmt::if_(
                                Expr::var("iy1").clone().ge(Expr::u32(1)),
                                vec![Stmt::if_(
                                    Expr::var("iy1").lt(Expr::u32((ih + 1) as u32)),
                                    vec![Stmt::if_(
                                        Expr::var("ix1").clone().ge(Expr::u32(1)),
                                        vec![Stmt::if_(
                                            Expr::var("ix1").lt(Expr::u32((iw + 1) as u32)),
                                            vec![
                                                Stmt::let_(
                                                    "in_off",
                                                    Expr::var("c")
                                                        .mul(Expr::u32((ih * iw) as u32))
                                                        .add(
                                                            Expr::var("iy1")
                                                                .sub(Expr::u32(1))
                                                                .mul(Expr::u32(iw as u32)),
                                                        )
                                                        .add(Expr::var("ix1").sub(Expr::u32(1))),
                                                ),
                                                Stmt::let_(
                                                    "w_off",
                                                    Expr::var("oc")
                                                        .mul(Expr::u32(words as u32))
                                                        .add(Expr::var("word")),
                                                ),
                                                Stmt::let_(
                                                    "value",
                                                    Expr::load(
                                                        Expr::param(0),
                                                        Expr::var("in_off"),
                                                        DType::F32,
                                                    ),
                                                ),
                                                Stmt::let_(
                                                    "weight",
                                                    Expr::load(
                                                        Expr::param(1),
                                                        Expr::var("w_off"),
                                                        DType::U32,
                                                    )
                                                    .bfe_s32(Expr::var("shift"), 8)
                                                    .to_f32(),
                                                ),
                                                Stmt::assign(
                                                    "acc",
                                                    Expr::var("acc").add(
                                                        Expr::var("value").mul(Expr::var("weight")),
                                                    ),
                                                ),
                                            ],
                                        )],
                                    )],
                                )],
                            ),
                        ],
                    )],
                )],
            ),
            Stmt::let_(
                "scale",
                Expr::load(Expr::param(2), Expr::var("oc"), DType::F32),
            ),
            Stmt::let_(
                "bias",
                Expr::load(Expr::param(3), Expr::var("oc"), DType::F32),
            ),
            Stmt::let_(
                "ga",
                Expr::load(Expr::param(4), Expr::var("oc"), DType::F32),
            ),
            Stmt::let_(
                "gb",
                Expr::load(Expr::param(5), Expr::var("oc"), DType::F32),
            ),
            Stmt::let_(
                "out_value",
                Expr::var("acc")
                    .mul(Expr::var("scale"))
                    .add(Expr::var("bias"))
                    .mul(Expr::var("ga"))
                    .add(Expr::var("gb"))
                    .max(Expr::f32(0.0)),
            ),
            Stmt::store(Expr::param(6), out_idx, Expr::var("out_value"), DType::F32),
        ],
    ));

    k
}

/// tiled 2x 上采样 3×3 conv：16×16 输出 tile，一个 block 一个输出通道，
/// 输入 tile（cin×10×10）和该通道权重先搬进 shared memory。
///
/// 约束：`h/w` 是 16 的倍数、`cin % 4 == 0`、shared ≤ 48 KB；
/// grid 的 z 维为 `cout`，workgroup 256。
pub fn conv2x_tiled(entry: &str, spec: Conv2xFusedSpec) -> Kernel {
    assert!(
        spec.h % 16 == 0 && spec.w % 16 == 0,
        "tiled conv 要求 h/w 是 16 的倍数"
    );
    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let words = spec.words();
    let cin = spec.cin;
    let total_in = cin * 100;
    let total_w = cin * 9;
    assert!(
        (total_in + total_w) * 4 <= 48 * 1024,
        "tiled conv shared memory 超过 48 KB"
    );

    let mut k = Kernel::new(
        entry,
        &["inp", "wgt", "scale", "bias", "ga", "gb", "out"],
        [256, 1, 1],
    );
    k.body.push(Stmt::shared("s_in", total_in * 4));
    k.body.push(Stmt::shared("s_w", total_w * 4));

    let oc = Expr::block_z();
    k.body.push(Stmt::let_("oc", oc.clone()));

    let load_in = {
        let i = Expr::var("i");
        let c = i.clone().div(Expr::u32(100));
        let rem = i.rem(Expr::u32(100));
        let r = rem.clone().div(Expr::u32(10));
        let cc = rem.rem(Expr::u32(10));
        let gy1 = Expr::block_y().shl(Expr::u32(3)).add(r.clone());
        let gx1 = Expr::block_x().shl(Expr::u32(3)).add(cc.clone());
        let sidx = c
            .clone()
            .mul(Expr::u32(100))
            .add(r.clone().mul(Expr::u32(10)))
            .add(cc.clone());

        vec![
            Stmt::let_("lc", c.clone()),
            Stmt::let_("lr", r.clone()),
            Stmt::let_("lcc", cc),
            Stmt::let_("gy1", gy1.clone()),
            Stmt::let_("gx1", gx1.clone()),
            Stmt::var("lval", DType::F32, Expr::f32(0.0)),
            Stmt::if_(
                gy1.clone().ge(Expr::u32(1)),
                vec![Stmt::if_(
                    gy1.lt(Expr::u32((ih + 1) as u32)),
                    vec![Stmt::if_(
                        gx1.clone().ge(Expr::u32(1)),
                        vec![Stmt::if_(
                            gx1.lt(Expr::u32((iw + 1) as u32)),
                            vec![Stmt::assign(
                                "lval",
                                Expr::load(
                                    Expr::param(0),
                                    c.mul(Expr::u32((ih * iw) as u32))
                                        .add(
                                            Expr::var("gy1")
                                                .sub(Expr::u32(1))
                                                .mul(Expr::u32(iw as u32)),
                                        )
                                        .add(Expr::var("gx1").sub(Expr::u32(1))),
                                    DType::F32,
                                ),
                            )],
                        )],
                    )],
                )],
            ),
            Stmt::shared_store("s_in", sidx, Expr::var("lval"), DType::F32),
        ]
    };

    k.body.push(Stmt::for_step(
        "i",
        Expr::thread_x(),
        Expr::u32(total_in as u32),
        Expr::u32(256),
        load_in,
    ));

    let load_w = {
        let j = Expr::var("j");
        let c = j.clone().div(Expr::u32(9));
        let word = j.clone().div(Expr::u32(4));
        let shift = j.clone().rem(Expr::u32(4)).shl(Expr::u32(3));
        vec![
            Stmt::let_("wc", c),
            Stmt::let_(
                "wval",
                Expr::load(
                    Expr::param(1),
                    Expr::var("oc")
                        .mul(Expr::u32(words as u32))
                        .add(word),
                    DType::U32,
                )
                .bfe_s32(shift, 8)
                .to_f32(),
            ),
            Stmt::shared_store("s_w", j, Expr::var("wval"), DType::F32),
        ]
    };

    k.body.push(Stmt::for_step(
        "j",
        Expr::thread_x(),
        Expr::u32(total_w as u32),
        Expr::u32(256),
        load_w,
    ));
    k.body.push(Stmt::Barrier);

    let tid = Expr::thread_x();
    let ty = tid.clone().shr(Expr::u32(4));
    let tx = tid.and(Expr::u32(15));
    k.body.push(Stmt::let_("ty", ty));
    k.body.push(Stmt::let_("tx", tx));
    k.body.push(Stmt::var("acc", DType::F32, Expr::f32(0.0)));

    let compute = {
        let c = Expr::var("c");
        let ky = Expr::var("ky");
        let kx = Expr::var("kx");
        let ir = Expr::var("ty")
            .add(ky.clone())
            .add(Expr::u32(1))
            .shr(Expr::u32(1));
        let ic = Expr::var("tx")
            .add(kx.clone())
            .add(Expr::u32(1))
            .shr(Expr::u32(1));
        vec![
            Stmt::let_(
                "in_idx",
                c.clone()
                    .mul(Expr::u32(100))
                    .add(ir.mul(Expr::u32(10)))
                    .add(ic),
            ),
            Stmt::let_(
                "w_idx",
                c.mul(Expr::u32(9))
                    .add(ky.mul(Expr::u32(3)))
                    .add(kx),
            ),
            Stmt::let_(
                "ival",
                Expr::shared_load("s_in", Expr::var("in_idx"), DType::F32),
            ),
            Stmt::let_(
                "wval",
                Expr::shared_load("s_w", Expr::var("w_idx"), DType::F32),
            ),
            Stmt::assign(
                "acc",
                Expr::var("acc").add(Expr::var("ival").mul(Expr::var("wval"))),
            ),
        ]
    };

    k.body.push(Stmt::for_(
        "c",
        Expr::u32(0),
        Expr::u32(cin as u32),
        vec![Stmt::for_(
            "ky",
            Expr::u32(0),
            Expr::u32(3),
            vec![Stmt::for_("kx", Expr::u32(0), Expr::u32(3), compute)],
        )],
    ));

    let oy = Expr::block_y()
        .shl(Expr::u32(4))
        .add(Expr::var("ty"));
    let ox = Expr::block_x()
        .shl(Expr::u32(4))
        .add(Expr::var("tx"));
    let out_idx = Expr::var("oc")
        .mul(Expr::u32((spec.h * spec.w) as u32))
        .add(oy.mul(Expr::u32(spec.w as u32)))
        .add(ox);

    k.body.push(Stmt::let_(
        "scale",
        Expr::load(Expr::param(2), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "bias",
        Expr::load(Expr::param(3), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "ga",
        Expr::load(Expr::param(4), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "gb",
        Expr::load(Expr::param(5), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "out_value",
        Expr::var("acc")
            .mul(Expr::var("scale"))
            .add(Expr::var("bias"))
            .mul(Expr::var("ga"))
            .add(Expr::var("gb"))
            .max(Expr::f32(0.0)),
    ));
    k.body.push(Stmt::store(
        Expr::param(6),
        out_idx,
        Expr::var("out_value"),
        DType::F32,
    ));

    k
}

/// tiled conv 的向量写回版：一个 block 4 个输出通道，64 个像素线程，
/// 每线程算 4 个连续输出 x，最后一条 `st.global.v4.f32` 写回。
///
/// 约束：`cout % 4 == 0`、`h/w` 是 16 的倍数、`cin % 4 == 0`、shared ≤ 48 KB。
pub fn conv2x_tiled_vec4(entry: &str, spec: Conv2xFusedSpec) -> Kernel {
    assert!(
        spec.cout % 4 == 0 && spec.h % 16 == 0 && spec.w % 16 == 0,
        "vec4 conv 要求 cout%4==0 且 h/w%16==0"
    );
    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let words = spec.words();
    let cin = spec.cin;
    let per_oc = cin * 9;
    let total_in = cin * 100;
    let total_w = 4 * per_oc;
    assert!(
        (total_in + total_w) * 4 <= 48 * 1024,
        "vec4 conv shared memory 超过 48 KB"
    );

    let mut k = Kernel::new(
        entry,
        &["inp", "wgt", "scale", "bias", "ga", "gb", "out"],
        [256, 1, 1],
    );
    k.body.push(Stmt::shared("s_in", total_in * 4));
    k.body.push(Stmt::shared("s_w", total_w * 4));

    let oc_base = Expr::block_z().shl(Expr::u32(2));
    k.body.push(Stmt::let_("oc_base", oc_base));

    let load_in = {
        let i = Expr::var("i");
        let c = i.clone().div(Expr::u32(100));
        let rem = i.rem(Expr::u32(100));
        let r = rem.clone().div(Expr::u32(10));
        let cc = rem.rem(Expr::u32(10));
        let gy1 = Expr::block_y().shl(Expr::u32(3)).add(r.clone());
        let gx1 = Expr::block_x().shl(Expr::u32(3)).add(cc.clone());
        let sidx = c
            .clone()
            .mul(Expr::u32(100))
            .add(r.clone().mul(Expr::u32(10)))
            .add(cc.clone());
        vec![
            Stmt::let_("lc", c.clone()),
            Stmt::let_("lr", r),
            Stmt::let_("lcc", cc),
            Stmt::let_("gy1", gy1.clone()),
            Stmt::let_("gx1", gx1.clone()),
            Stmt::var("lval", DType::F32, Expr::f32(0.0)),
            Stmt::if_(
                gy1.clone().ge(Expr::u32(1)),
                vec![Stmt::if_(
                    gy1.lt(Expr::u32((ih + 1) as u32)),
                    vec![Stmt::if_(
                        gx1.clone().ge(Expr::u32(1)),
                        vec![Stmt::if_(
                            gx1.lt(Expr::u32((iw + 1) as u32)),
                            vec![Stmt::assign(
                                "lval",
                                Expr::load(
                                    Expr::param(0),
                                    c.mul(Expr::u32((ih * iw) as u32))
                                        .add(
                                            Expr::var("gy1")
                                                .sub(Expr::u32(1))
                                                .mul(Expr::u32(iw as u32)),
                                        )
                                        .add(Expr::var("gx1").sub(Expr::u32(1))),
                                    DType::F32,
                                ),
                            )],
                        )],
                    )],
                )],
            ),
            Stmt::shared_store("s_in", sidx, Expr::var("lval"), DType::F32),
        ]
    };
    k.body.push(Stmt::for_step(
        "i",
        Expr::thread_x(),
        Expr::u32(total_in as u32),
        Expr::u32(256),
        load_in,
    ));

    let load_w = {
        let j = Expr::var("j");
        let ocl = j.clone().div(Expr::u32(per_oc as u32));
        let kk = j.clone().rem(Expr::u32(per_oc as u32));
        let word = kk.clone().div(Expr::u32(4));
        let shift = kk.rem(Expr::u32(4)).shl(Expr::u32(3));
        vec![
            Stmt::let_("ocl", ocl.clone()),
            Stmt::let_(
                "wval",
                Expr::load(
                    Expr::param(1),
                    Expr::var("oc_base")
                        .add(ocl)
                        .mul(Expr::u32(words as u32))
                        .add(word),
                    DType::U32,
                )
                .bfe_s32(shift, 8)
                .to_f32(),
            ),
            Stmt::shared_store("s_w", j, Expr::var("wval"), DType::F32),
        ]
    };
    k.body.push(Stmt::for_step(
        "j",
        Expr::thread_x(),
        Expr::u32(total_w as u32),
        Expr::u32(256),
        load_w,
    ));
    k.body.push(Stmt::Barrier);

    let tid = Expr::thread_x();
    let ocl = tid.clone().shr(Expr::u32(6));
    let pix = tid.and(Expr::u32(63));
    let py = pix.clone().shr(Expr::u32(2));
    let pxg = pix.and(Expr::u32(3));
    let ox0 = pxg.clone().shl(Expr::u32(2));
    k.body.push(Stmt::let_("ocl", ocl.clone()));
    k.body.push(Stmt::let_("py", py));
    k.body.push(Stmt::let_("pxg", pxg.clone()));
    k.body.push(Stmt::let_("ox0", ox0.clone()));
    k.body.push(Stmt::let_(
        "oc",
        Expr::var("oc_base").add(ocl),
    ));
    for j in 0..4 {
        k.body
            .push(Stmt::var(&format!("acc{j}"), DType::F32, Expr::f32(0.0)));
    }

    let strip_body = {
        let c = Expr::var("c");
        let ky = Expr::var("ky");
        let ir = Expr::var("py")
            .add(ky.clone())
            .add(Expr::u32(1))
            .shr(Expr::u32(1));
        let in_base = c
            .clone()
            .mul(Expr::u32(100))
            .add(ir.mul(Expr::u32(10)))
            .add(Expr::var("pxg").mul(Expr::u32(2)));

        let mut body = vec![
            Stmt::let_("in_base", in_base.clone()),
            Stmt::shared_vec_load2("iv", "s_in", in_base.clone(), DType::F32),
            Stmt::shared_vec_load2(
                "iw",
                "s_in",
                in_base.add(Expr::u32(2)),
                DType::F32,
            ),
        ];

        // kx 在 Rust 侧展开，这样条带下标是编译期常量，能直接选 iv0..3。
        for kx in 0..3 {
            let w_idx = Expr::var("ocl")
                .mul(Expr::u32(per_oc as u32))
                .add(c.clone().mul(Expr::u32(9)))
                .add(ky.clone().mul(Expr::u32(3)))
                .add(Expr::u32(kx as u32));
            body.push(Stmt::let_("w_idx", w_idx));
            body.push(Stmt::let_(
                "wval",
                Expr::shared_load("s_w", Expr::var("w_idx"), DType::F32),
            ));
            for j in 0..4 {
                let off = ((j + kx + 1) >> 1) as usize;
                let strip = if off < 2 {
                    Expr::var(&format!("iv{off}"))
                } else {
                    Expr::var(&format!("iw{}", off - 2))
                };
                body.push(Stmt::assign(
                    &format!("acc{j}"),
                    Expr::var(&format!("acc{j}"))
                        .add(strip.mul(Expr::var("wval"))),
                ));
            }
        }
        body
    };

    k.body.push(Stmt::for_(
        "c",
        Expr::u32(0),
        Expr::u32(cin as u32),
        vec![Stmt::for_(
            "ky",
            Expr::u32(0),
            Expr::u32(3),
            strip_body,
        )],
    ));

    let oy = Expr::block_y()
        .shl(Expr::u32(4))
        .add(Expr::var("py"));
    let ox = Expr::block_x()
        .shl(Expr::u32(4))
        .add(ox0);
    let out_idx = Expr::var("oc")
        .mul(Expr::u32((spec.h * spec.w) as u32))
        .add(oy.mul(Expr::u32(spec.w as u32)))
        .add(ox);

    k.body.push(Stmt::let_(
        "scale",
        Expr::load(Expr::param(2), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "bias",
        Expr::load(Expr::param(3), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "ga",
        Expr::load(Expr::param(4), Expr::var("oc"), DType::F32),
    ));
    k.body.push(Stmt::let_(
        "gb",
        Expr::load(Expr::param(5), Expr::var("oc"), DType::F32),
    ));
    for j in 0..4 {
        k.body.push(Stmt::let_(
            &format!("v{j}"),
            Expr::var(&format!("acc{j}"))
                .mul(Expr::var("scale"))
                .add(Expr::var("bias"))
                .mul(Expr::var("ga"))
                .add(Expr::var("gb"))
                .max(Expr::f32(0.0)),
        ));
    }
    let values = std::array::from_fn(|j| Expr::var(&format!("v{j}")));
    k.body
        .push(Stmt::vec_store4(Expr::param(6), out_idx, values, DType::F32));

    k
}

/// vec4 conv 的 pair 版：一个 block 8 个输出通道、256 线程，
/// 每线程算 4 个连续输出 × 2 个 oc；输入条带在两个 oc 之间复用，
/// 两条 `st.global.v4.f32` 写回。
///
/// 约束：`cout % 8 == 0`、`h/w` 是 16 的倍数、`cin % 4 == 0`、shared ≤ 48 KB。
pub fn conv2x_tiled_vec4_pair(entry: &str, spec: Conv2xFusedSpec) -> Kernel {
    assert!(
        spec.cout % 8 == 0 && spec.h % 16 == 0 && spec.w % 16 == 0,
        "pair conv 要求 cout%8==0 且 h/w%16==0"
    );
    let ih = spec.h / 2;
    let iw = spec.w / 2;
    let words = spec.words();
    let cin = spec.cin;
    let per_oc = cin * 9;
    let total_in = cin * 100;
    let total_w = 8 * per_oc;
    assert!(
        (total_in + total_w) * 4 <= 48 * 1024,
        "pair conv shared memory 超过 48 KB"
    );

    let mut k = Kernel::new(
        entry,
        &["inp", "wgt", "scale", "bias", "ga", "gb", "out"],
        [256, 1, 1],
    );
    k.body.push(Stmt::shared("s_in", total_in * 4));
    k.body.push(Stmt::shared("s_w", total_w * 4));

    let oc_base = Expr::block_z().shl(Expr::u32(3));
    k.body.push(Stmt::let_("oc_base", oc_base));

    let load_in = {
        let i = Expr::var("i");
        let c = i.clone().div(Expr::u32(100));
        let rem = i.rem(Expr::u32(100));
        let r = rem.clone().div(Expr::u32(10));
        let cc = rem.rem(Expr::u32(10));
        let gy1 = Expr::block_y().shl(Expr::u32(3)).add(r.clone());
        let gx1 = Expr::block_x().shl(Expr::u32(3)).add(cc.clone());
        let sidx = c
            .clone()
            .mul(Expr::u32(100))
            .add(r.clone().mul(Expr::u32(10)))
            .add(cc.clone());
        vec![
            Stmt::let_("lc", c.clone()),
            Stmt::let_("lr", r),
            Stmt::let_("lcc", cc),
            Stmt::let_("gy1", gy1.clone()),
            Stmt::let_("gx1", gx1.clone()),
            Stmt::var("lval", DType::F32, Expr::f32(0.0)),
            Stmt::if_(
                gy1.clone().ge(Expr::u32(1)),
                vec![Stmt::if_(
                    gy1.lt(Expr::u32((ih + 1) as u32)),
                    vec![Stmt::if_(
                        gx1.clone().ge(Expr::u32(1)),
                        vec![Stmt::if_(
                            gx1.lt(Expr::u32((iw + 1) as u32)),
                            vec![Stmt::assign(
                                "lval",
                                Expr::load(
                                    Expr::param(0),
                                    c.mul(Expr::u32((ih * iw) as u32))
                                        .add(
                                            Expr::var("gy1")
                                                .sub(Expr::u32(1))
                                                .mul(Expr::u32(iw as u32)),
                                        )
                                        .add(Expr::var("gx1").sub(Expr::u32(1))),
                                    DType::F32,
                                ),
                            )],
                        )],
                    )],
                )],
            ),
            Stmt::shared_store("s_in", sidx, Expr::var("lval"), DType::F32),
        ]
    };
    k.body.push(Stmt::for_step(
        "i",
        Expr::thread_x(),
        Expr::u32(total_in as u32),
        Expr::u32(256),
        load_in,
    ));

    let load_w = {
        let j = Expr::var("j");
        let ocl = j.clone().div(Expr::u32(per_oc as u32));
        let kk = j.clone().rem(Expr::u32(per_oc as u32));
        let word = kk.clone().div(Expr::u32(4));
        let shift = kk.rem(Expr::u32(4)).shl(Expr::u32(3));
        vec![
            Stmt::let_("ocl", ocl.clone()),
            Stmt::let_(
                "wval",
                Expr::load(
                    Expr::param(1),
                    Expr::var("oc_base")
                        .add(ocl)
                        .mul(Expr::u32(words as u32))
                        .add(word),
                    DType::U32,
                )
                .bfe_s32(shift, 8)
                .to_f32(),
            ),
            Stmt::shared_store("s_w", j, Expr::var("wval"), DType::F32),
        ]
    };
    k.body.push(Stmt::for_step(
        "j",
        Expr::thread_x(),
        Expr::u32(total_w as u32),
        Expr::u32(256),
        load_w,
    ));
    k.body.push(Stmt::Barrier);

    let tid = Expr::thread_x();
    let ocg = tid.clone().shr(Expr::u32(6));
    let pix = tid.and(Expr::u32(63));
    let py = pix.clone().shr(Expr::u32(2));
    let pxg = pix.and(Expr::u32(3));
    let ox0 = pxg.clone().shl(Expr::u32(2));
    k.body.push(Stmt::let_("ocg", ocg.clone()));
    k.body.push(Stmt::let_("py", py));
    k.body.push(Stmt::let_("pxg", pxg.clone()));
    k.body.push(Stmt::let_("ox0", ox0.clone()));
    k.body.push(Stmt::let_(
        "oc0",
        Expr::var("oc_base").add(ocg.mul(Expr::u32(2))),
    ));
    k.body.push(Stmt::let_(
        "oc1",
        Expr::var("oc0").add(Expr::u32(1)),
    ));
    for j in 0..4 {
        k.body.push(Stmt::var(
            &format!("acc0_{j}"),
            DType::F32,
            Expr::f32(0.0),
        ));
        k.body.push(Stmt::var(
            &format!("acc1_{j}"),
            DType::F32,
            Expr::f32(0.0),
        ));
    }

    let strip_body = {
        let c = Expr::var("c");
        let ky = Expr::var("ky");
        let ir = Expr::var("py")
            .add(ky.clone())
            .add(Expr::u32(1))
            .shr(Expr::u32(1));
        let in_base = c
            .clone()
            .mul(Expr::u32(100))
            .add(ir.mul(Expr::u32(10)))
            .add(Expr::var("pxg").mul(Expr::u32(2)));

        let mut body = vec![
            Stmt::let_("in_base", in_base.clone()),
            Stmt::shared_vec_load2("iv", "s_in", in_base.clone(), DType::F32),
            Stmt::shared_vec_load2(
                "iw",
                "s_in",
                in_base.add(Expr::u32(2)),
                DType::F32,
            ),
        ];

        for kx in 0..3 {
            let w_idx0 = Expr::var("ocg")
                .mul(Expr::u32((2 * per_oc) as u32))
                .add(c.clone().mul(Expr::u32(9)))
                .add(ky.clone().mul(Expr::u32(3)))
                .add(Expr::u32(kx as u32));
            body.push(Stmt::let_("w_idx0", w_idx0.clone()));
            body.push(Stmt::let_(
                "w0",
                Expr::shared_load("s_w", w_idx0, DType::F32),
            ));
            body.push(Stmt::let_(
                "w_idx1",
                Expr::var("w_idx0").add(Expr::u32(per_oc as u32)),
            ));
            body.push(Stmt::let_(
                "w1",
                Expr::shared_load("s_w", Expr::var("w_idx1"), DType::F32),
            ));
            for j in 0..4 {
                let off = ((j + kx + 1) >> 1) as usize;
                let strip = if off < 2 {
                    Expr::var(&format!("iv{off}"))
                } else {
                    Expr::var(&format!("iw{}", off - 2))
                };
                body.push(Stmt::assign(
                    &format!("acc0_{j}"),
                    Expr::var(&format!("acc0_{j}"))
                        .add(strip.clone().mul(Expr::var("w0"))),
                ));
                body.push(Stmt::assign(
                    &format!("acc1_{j}"),
                    Expr::var(&format!("acc1_{j}"))
                        .add(strip.mul(Expr::var("w1"))),
                ));
            }
        }
        body
    };

    k.body.push(Stmt::for_(
        "c",
        Expr::u32(0),
        Expr::u32(cin as u32),
        vec![Stmt::for_(
            "ky",
            Expr::u32(0),
            Expr::u32(3),
            strip_body,
        )],
    ));

    let oy = Expr::block_y()
        .shl(Expr::u32(4))
        .add(Expr::var("py"));
    let ox = Expr::block_x()
        .shl(Expr::u32(4))
        .add(ox0);
    let out_idx0 = Expr::var("oc0")
        .mul(Expr::u32((spec.h * spec.w) as u32))
        .add(oy.mul(Expr::u32(spec.w as u32)))
        .add(ox);
    k.body.push(Stmt::let_("out_idx0", out_idx0));
    k.body.push(Stmt::let_(
        "out_idx1",
        Expr::var("out_idx0").add(Expr::u32((spec.h * spec.w) as u32)),
    ));

    for o in 0..2 {
        k.body.push(Stmt::let_(
            &format!("scale{o}"),
            Expr::load(Expr::param(2), Expr::var(&format!("oc{o}")), DType::F32),
        ));
        k.body.push(Stmt::let_(
            &format!("bias{o}"),
            Expr::load(Expr::param(3), Expr::var(&format!("oc{o}")), DType::F32),
        ));
        k.body.push(Stmt::let_(
            &format!("ga{o}"),
            Expr::load(Expr::param(4), Expr::var(&format!("oc{o}")), DType::F32),
        ));
        k.body.push(Stmt::let_(
            &format!("gb{o}"),
            Expr::load(Expr::param(5), Expr::var(&format!("oc{o}")), DType::F32),
        ));
        for j in 0..4 {
            k.body.push(Stmt::let_(
                &format!("v{o}_{j}"),
                Expr::var(&format!("acc{o}_{j}"))
                    .mul(Expr::var(&format!("scale{o}")))
                    .add(Expr::var(&format!("bias{o}")))
                    .mul(Expr::var(&format!("ga{o}")))
                    .add(Expr::var(&format!("gb{o}")))
                    .max(Expr::f32(0.0)),
            ));
        }
    }

    for o in 0..2 {
        let values = std::array::from_fn(|j| Expr::var(&format!("v{o}_{j}")));
        k.body.push(Stmt::vec_store4(
            Expr::param(6),
            Expr::var(&format!("out_idx{o}")),
            values,
            DType::F32,
        ));
    }

    k
}
