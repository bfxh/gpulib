//! 通用 SIMT IR 生成 ternary GEMM：IR → PTX → CUDA，CPU 精确对照。
//! 这条路径不调用 gemm.rs 的字符串模板，验证 IR 能表达 reduction + 边界判断。
use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_cuda::CudaDevice;
use gpulib_trit::ir::{DType, Expr, Kernel as IrKernel, Stmt};

fn random_trits(n: usize, seed0: u64) -> Vec<i8> {
    let mut seed = seed0;
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match (seed >> 33) % 3 {
                0 => 1,
                1 => -1,
                _ => 0,
            }
        })
        .collect()
}

fn pack_rows(trits: &[i8], rows: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let words = k / 32;
    let mut pos = vec![0u32; rows * words];
    let mut neg = vec![0u32; rows * words];
    for r in 0..rows {
        for w in 0..words {
            for bit in 0..32 {
                let t = trits[r * k + w * 32 + bit];
                if t > 0 {
                    pos[r * words + w] |= 1u32 << bit;
                } else if t < 0 {
                    neg[r * words + w] |= 1u32 << bit;
                }
            }
        }
    }
    (pos, neg)
}

fn pack_cols(trits: &[i8], cols: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let words = k / 32;
    let mut pos = vec![0u32; cols * words];
    let mut neg = vec![0u32; cols * words];
    for c in 0..cols {
        for w in 0..words {
            for bit in 0..32 {
                let t = trits[c * k + w * 32 + bit];
                if t > 0 {
                    pos[c * words + w] |= 1u32 << bit;
                } else if t < 0 {
                    neg[c * words + w] |= 1u32 << bit;
                }
            }
        }
    }
    (pos, neg)
}

#[test]
fn ir_generated_gemm_matches_cpu() {
    let m = 33usize;
    let n = 27usize;
    let k = 128usize;
    let words = k / 32;

    let mut program = IrKernel::new(
        "ir_gemm",
        &["wpos", "wneg", "xpos", "xneg", "params", "y"],
        [16, 16, 1],
    );

    let row = Expr::block_y().mul(Expr::u32(16)).add(Expr::thread_y());
    let col = Expr::block_x().mul(Expr::u32(16)).add(Expr::thread_x());
    let m_expr = Expr::load(Expr::param(4), Expr::u32(0), DType::U32);
    let n_expr = Expr::load(Expr::param(4), Expr::u32(1), DType::U32);
    let words_expr = Expr::load(Expr::param(4), Expr::u32(2), DType::U32);

    program.body.push(Stmt::let_("row", row));
    program.body.push(Stmt::let_("col", col));
    program.body.push(Stmt::let_("m", m_expr));
    program.body.push(Stmt::let_("n", n_expr));
    program.body.push(Stmt::let_("words", words_expr));
    program.body.push(Stmt::var("acc", DType::I32, Expr::i32(0)));

    let w_off = Expr::var("row")
        .mul(Expr::var("words"))
        .add(Expr::var("kk"));
    let x_off = Expr::var("col")
        .mul(Expr::var("words"))
        .add(Expr::var("kk"));

    let reduction = Stmt::for_(
        "kk",
        Expr::u32(0),
        Expr::var("words"),
        vec![
            Stmt::let_("wp", Expr::load(Expr::param(0), w_off.clone(), DType::U32)),
            Stmt::let_("wn", Expr::load(Expr::param(1), w_off, DType::U32)),
            Stmt::let_("xp", Expr::load(Expr::param(2), x_off.clone(), DType::U32)),
            Stmt::let_("xn", Expr::load(Expr::param(3), x_off, DType::U32)),
            Stmt::assign(
                "acc",
                Expr::var("acc")
                    .add(
                        Expr::var("wp")
                            .and(Expr::var("xp"))
                            .popc()
                            .add(Expr::var("wn").and(Expr::var("xn")).popc()),
                    )
                    .sub(
                        Expr::var("wp")
                            .and(Expr::var("xn"))
                            .popc()
                            .add(Expr::var("wn").and(Expr::var("xp")).popc()),
                    ),
            ),
        ],
    );
    let guard_row = Stmt::if_(
        Expr::var("row").lt(Expr::var("m")),
        vec![Stmt::if_(
            Expr::var("col").lt(Expr::var("n")),
            vec![Stmt::store(
                Expr::param(5),
                Expr::var("row")
                    .mul(Expr::var("n"))
                    .add(Expr::var("col")),
                Expr::var("acc"),
                DType::I32,
            )],
        )],
    );

    program.body.push(reduction);
    program.body.push(guard_row);

    let ptx = program.to_ptx().expect("IR -> PTX");

    let dev = match CudaDevice::new() {
        Ok(dev) => dev,
        Err(e) => {
            eprintln!("skip IR gemm：{e}");
            return;
        }
    };

    let w = random_trits(m * k, 0x1234_5678);
    let x = random_trits(n * k, 0x9abc_def0);
    let (wpos, wneg) = pack_rows(&w, m, k);
    let (xpos, xneg) = pack_cols(&x, n, k);

    let mut expect = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0i32;
            for kk in 0..k {
                acc += w[r * k + kk] as i32 * x[c * k + kk] as i32;
            }
            expect.push(acc);
        }
    }

    let bwp = dev.create_buffer(m * words * 4).expect("wpos");
    let bwn = dev.create_buffer(m * words * 4).expect("wneg");
    let bxp = dev.create_buffer(n * words * 4).expect("xpos");
    let bxn = dev.create_buffer(n * words * 4).expect("xneg");
    let bp = dev.create_buffer(12).expect("params");
    let by = dev.create_buffer(m * n * 4).expect("y");
    dev.upload(bwp, bytemuck::cast_slice(&wpos)).expect("upload wpos");
    dev.upload(bwn, bytemuck::cast_slice(&wneg)).expect("upload wneg");
    dev.upload(bxp, bytemuck::cast_slice(&xpos)).expect("upload xpos");
    dev.upload(bxn, bytemuck::cast_slice(&xneg)).expect("upload xneg");
    dev.upload(
        bp,
        bytemuck::cast_slice(&[m as u32, n as u32, words as u32]),
    )
    .expect("upload params");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::Ptx(ptx),
            entry: "ir_gemm".into(),
            workgroup: [16, 16, 1],
            bindings: vec![BindingKind::Storage; 6],
        })
        .expect("compile IR gemm");

    let groups = [
        (n as u32).div_ceil(16),
        (m as u32).div_ceil(16),
        1,
    ];
    dev.dispatch(pipe, &[bwp, bwn, bxp, bxn, bp, by], groups)
        .expect("dispatch");
    dev.sync().expect("sync");

    let got: Vec<i32> = bytemuck::cast_slice(&dev.download(by).expect("download")).to_vec();
    assert_eq!(got.len(), expect.len());
    for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
        assert_eq!(g, e, "index {i}: gpu={g} cpu={e}");
    }

    for b in [bwp, bwn, bxp, bxn, bp, by] {
        dev.destroy_buffer(b).expect("destroy");
    }
    println!("IR -> PTX ternary GEMM：{m}×{n}×{k} 精确一致");
}
