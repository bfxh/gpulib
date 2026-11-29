//! 用通用 SIMT IR 组装具体程序。
//!
//! 这里不是新的手写 PTX 模板：shared 分配、tile 搬运、barrier、归约全部由
//! `ir` 的公开 API 表达，再由 `Kernel::to_ptx()` lowering。目前只有三值
//! GEMM 的 shared 版本，用来证明 IR 能承载带 shared tile 的 kernel。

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
