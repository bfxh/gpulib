//! warp 协作 GEMV：用 naga IR 生成带 subgroupAdd 的 SPIR-V。
//!
//! 动机：现有 GEMV 是一个线程算一整行，该线程要顺序读完整 1 KB（128 word），
//! warp 内 32 个线程地址相隔 1 KB，合并效率极低。实测最好只用到纯读上界的
//! 67%（129.5 / 192.6 GB/s）。
//!
//! 改法：**一个 warp 协作算一行**。lane 读该行的 lane、lane+32、lane+64、lane+96
//! 这四个 word，warp 内 32 个线程在每次迭代正好覆盖连续 32 word（128 字节），
//! 完全合并；最后用 subgroupAdd 归约，lane 0 写回。
//!
//! 语义（等价 WGSL，但前端不支持 `enable subgroups`）：
//! ```wgsl
//! enable subgroups;
//! @compute @workgroup_size(256)
//! fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
//!     let m = gid.x / 32u;
//!     let lane = gid.x % 32u;
//!     let base = m * 128u;
//!     var acc = 0i;
//!     for (var i = 0u; i < 4u; i = i + 1u) {
//!         let wi = lane + i * 32u;
//!         let wp = wpos[base + wi]; let wn = wneg[base + wi];
//!         let xp = xpos[wi];        let xn = xneg[wi];
//!         acc += popc(wp&xp) + popc(wn&xn) - popc(wp&xn) - popc(wn&xp);
//!     }
//!     let total = subgroupAdd(acc);
//!     if (lane == 0u) { y[m] = total; }
//! }
//! ```
//!
//! 形状硬编码为 M=K=4096（words=128、每线程 4 个 word、dispatch 512 组）。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, BinaryOperator, Binding, BuiltIn, CollectiveOperation, EntryPoint,
    Expression, Function, FunctionArgument, GlobalVariable, Literal, MathFunction, Module,
    ResourceBinding, Scalar, ScalarKind, ShaderStage, Statement, StorageAccess, SubgroupOperation,
    Type, TypeInner, VectorSize,
};

const M: usize = 4096;
const K: usize = 4096;
const WORDS: usize = K / 32; // 128
const PER_THREAD: usize = WORDS / 32; // 4

fn build_spv(readonly: bool) -> Vec<u32> {
    let mut module = Module::default();

    let u32s = Scalar {
        kind: ScalarKind::Uint,
        width: 4,
    };
    let i32s = Scalar {
        kind: ScalarKind::Sint,
        width: 4,
    };
    let ty_u32 = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(u32s),
        },
        Default::default(),
    );
    let ty_i32 = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(i32s),
        },
        Default::default(),
    );
    // GlobalInvocationId 是 vec3<u32>
    let ty_vec3_u32 = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: u32s,
            },
        },
        Default::default(),
    );

    let mk_arr = |n: usize, base| {
        Type {
            name: None,
            inner: TypeInner::Array {
                base,
                size: ArraySize::Constant(std::num::NonZeroU32::new(n as u32).unwrap()),
                stride: 4,
            },
        }
    };
    let ty_w = module
        .types
        .insert(mk_arr(M * WORDS, ty_u32), Default::default());
    let ty_x = module
        .types
        .insert(mk_arr(WORDS, ty_u32), Default::default());
    let ty_y = module
        .types
        .insert(mk_arr(M, ty_i32), Default::default());

    let mut gv = |name: &str, ty, binding: u32, store: bool| {
        let access = if store {
            StorageAccess::LOAD | StorageAccess::STORE
        } else {
            StorageAccess::LOAD
        };
        module.global_variables.append(
            GlobalVariable {
                name: Some(name.into()),
                space: AddressSpace::Storage { access },
                binding: Some(ResourceBinding {
                    group: 0,
                    binding,
                }),
                ty,
                init: None,
                memory_decorations: Default::default(),
            },
            Default::default(),
        )
    };

    let v_wpos = gv("wpos", ty_w, 0, false);
    let v_wneg = gv("wneg", ty_w, 1, false);
    let v_xpos = gv("xpos", ty_x, 2, false);
    let v_xneg = gv("xneg", ty_x, 3, false);
    let v_y = gv("y", ty_y, 4, true);

    let mut f = Function {
        name: Some("main".into()),
        arguments: vec![FunctionArgument {
            name: Some("gid".into()),
            ty: ty_vec3_u32,
            binding: Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)),
        }],
        result: None,
        local_variables: Default::default(),
        expressions: Default::default(),
        named_expressions: Default::default(),
        body: Default::default(),
        diagnostic_filter_leaf: None,
    };

    // ---- 叶子表达式（不能进 Emit 范围）----
    let l0 = f
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Default::default());
    let l32 = f
        .expressions
        .append(Expression::Literal(Literal::U32(32)), Default::default());
    let l128 = f
        .expressions
        .append(Expression::Literal(Literal::U32(128)), Default::default());
    // GlobalInvocationId 是 vec3<u32>
    let gid_vec = f
        .expressions
        .append(Expression::FunctionArgument(0), Default::default());

    let g_wpos = f
        .expressions
        .append(Expression::GlobalVariable(v_wpos), Default::default());
    let g_wneg = f
        .expressions
        .append(Expression::GlobalVariable(v_wneg), Default::default());
    let g_xpos = f
        .expressions
        .append(Expression::GlobalVariable(v_xpos), Default::default());
    let g_xneg = f
        .expressions
        .append(Expression::GlobalVariable(v_xneg), Default::default());
    let g_y = f
        .expressions
        .append(Expression::GlobalVariable(v_y), Default::default());

    // 所有叶子（Literal / FunctionArgument / GlobalVariable）都已排在前：
    // 计算表达式从此刻起连续排布，便于用一个 Emit 区间覆盖。
    let compute_start = f.expressions.len() as u32;
    // gid.x
    let gid_x = f.expressions.append(
        Expression::Access {
            base: gid_vec,
            index: l0,
        },
        Default::default(),
    );

    // ---- 计算表达式 ----
    let mut bin = |f: &mut Function, op, l, r| {
        f.expressions
            .append(Expression::Binary { op, left: l, right: r }, Default::default())
    };

    let m = bin(&mut f, BinaryOperator::Divide, gid_x, l32);
    let lane = bin(&mut f, BinaryOperator::Modulo, gid_x, l32);
    let base = bin(&mut f, BinaryOperator::Multiply, m, l128);
    let mut woff = bin(&mut f, BinaryOperator::Add, base, lane);
    let mut xoff = lane;

    let mut acc: Option<naga::Handle<Expression>> = None;

    for i in 0..PER_THREAD {
        // 读 4 组位平面
        let rd = |f: &mut Function, gv: naga::Handle<Expression>, off| {
            let p = f
                .expressions
                .append(Expression::Access { base: gv, index: off }, Default::default());
            f.expressions
                .append(Expression::Load { pointer: p }, Default::default())
        };
        let v_wp = rd(&mut f, g_wpos, woff);
        let v_wn = rd(&mut f, g_wneg, woff);

        let popc = |f: &mut Function, a, b| {
            let and = f.expressions.append(
                Expression::Binary {
                    op: BinaryOperator::And,
                    left: a,
                    right: b,
                },
                Default::default(),
            );
            let math = f.expressions.append(
                Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: and,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
                Default::default(),
            );
            f.expressions.append(
                Expression::As {
                    expr: math,
                    kind: ScalarKind::Sint,
                    convert: None,
                },
                Default::default(),
            )
        };

        // readonly 变体：只读权重做 2 次 popc，用来分辨访存与 ALU 谁是瓶颈
        let s3 = if readonly {
            let m1 = f.expressions.append(
                Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: v_wp,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
                Default::default(),
            );
            let m2 = f.expressions.append(
                Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: v_wn,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
                Default::default(),
            );
            let a1 = f.expressions.append(
                Expression::As {
                    expr: m1,
                    kind: ScalarKind::Sint,
                    convert: None,
                },
                Default::default(),
            );
            let a2 = f.expressions.append(
                Expression::As {
                    expr: m2,
                    kind: ScalarKind::Sint,
                    convert: None,
                },
                Default::default(),
            );
            bin(&mut f, BinaryOperator::Subtract, a1, a2)
        } else {
            let v_xp = rd(&mut f, g_xpos, xoff);
            let v_xn = rd(&mut f, g_xneg, xoff);
            let p1 = popc(&mut f, v_wp, v_xp);
            let p2 = popc(&mut f, v_wn, v_xn);
            let p3 = popc(&mut f, v_wp, v_xn);
            let p4 = popc(&mut f, v_wn, v_xp);
            let s1 = bin(&mut f, BinaryOperator::Add, p1, p2);
            let s2 = bin(&mut f, BinaryOperator::Subtract, s1, p3);
            bin(&mut f, BinaryOperator::Subtract, s2, p4)
        };

        acc = Some(match acc {
            None => s3,
            Some(prev) => bin(&mut f, BinaryOperator::Add, prev, s3),
        });

        // 推进偏移
        if i + 1 < PER_THREAD {
            woff = bin(&mut f, BinaryOperator::Add, woff, l32);
            xoff = bin(&mut f, BinaryOperator::Add, xoff, l32);
        }
    }
    let acc = acc.expect("至少一次迭代");

    // lane == 0
    let cond = bin(&mut f, BinaryOperator::Equal, lane, l0);
    // &y[m]
    let yptr = f
        .expressions
        .append(Expression::Access { base: g_y, index: m }, Default::default());

    // 归约结果（由语句产生，不放进 Emit 范围）
    let res = f.expressions.append(
        Expression::SubgroupOperationResult { ty: ty_i32 },
        Default::default(),
    );
    let res_index = res.index() as u32;

    // Emit 覆盖全部计算表达式，但排除 res
    let emit = naga::Range::from_index_range(compute_start..res_index, &f.expressions);
    f.body.push(Statement::Emit(emit), Default::default());

    f.body.push(
        Statement::SubgroupCollectiveOperation {
            op: SubgroupOperation::Add,
            collective_op: CollectiveOperation::Reduce,
            argument: acc,
            result: res,
        },
        Default::default(),
    );

    f.body.push(
        Statement::If {
            condition: cond,
            accept: naga::Block::from_vec(vec![Statement::Store {
                pointer: yptr,
                value: res,
            }]),
            reject: naga::Block::new(),
        },
        Default::default(),
    );

    module.entry_points.push(EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [256, 1, 1],
        workgroup_size_overrides: None,
        incoming_ray_payload: None,
        mesh_info: None,
        task_payload: None,
        function: f,
    });

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(&module).expect("naga 验证失败");
    spv::write_vec(&module, &info, &spv::Options::default(), None).expect("SPIR-V 生成失败")
}

fn main() {
    let words = build_spv(false);
    println!("✓ 生成 warp 协作 GEMV 的 SPIR-V：{} 字", words.len());

    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // ---- 数据：随机三值 ----
    let mut seed = 0xDEAD_BEEF_CAFE_1234u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let w: Vec<i8> = (0..M * K)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let x: Vec<i8> = (0..K)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();

    let mut wpos = vec![0u32; M * WORDS];
    let mut wneg = vec![0u32; M * WORDS];
    for i in 0..M * K {
        let bit = 1u32 << (i % 32);
        match w[i] {
            1 => wpos[i / 32] |= bit,
            -1 => wneg[i / 32] |= bit,
            _ => {}
        }
    }
    let mut xpos = vec![0u32; WORDS];
    let mut xneg = vec![0u32; WORDS];
    for i in 0..K {
        let bit = 1u32 << (i % 32);
        match x[i] {
            1 => xpos[i / 32] |= bit,
            -1 => xneg[i / 32] |= bit,
            _ => {}
        }
    }

    let mk = |data: &[u32]| {
        let b = dev.create_buffer(data.len() * 4).expect("buf");
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(b, &raw).expect("上传");
        b
    };
    let b_wpos = mk(&wpos);
    let b_wneg = mk(&wneg);
    let b_xpos = mk(&xpos);
    let b_xneg = mk(&xneg);
    let b_y = dev.create_buffer(M * 4).expect("y");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(words),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
            ],
        })
        .expect("编译 warp 协作 kernel");

    let groups = [(M as u32).div_ceil(8), 1, 1]; // 每 workgroup 8 个 warp
    dev.dispatch(pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
        .expect("派发");
    dev.sync().expect("同步");

    // ---- 校验 ----
    let raw = dev.download(b_y).expect("回读");
    let got: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut bad = 0usize;
    for r in 0..M {
        let mut s = 0i32;
        for c in 0..K {
            s += (w[r * K + c] as i32) * (x[c] as i32);
        }
        if got[r] != s {
            bad += 1;
        }
    }
    println!(
        "\n正确性：{} 行，{bad} 行不匹配（{}）",
        M,
        if bad == 0 { "OK" } else { "FAIL" }
    );
    assert_eq!(bad, 0, "warp 协作 GEMV 结果与标量参考不一致");

    // ---- 基准：批处理口径 ----
    let n = 32usize;
    let bench = |iters: usize, f: &dyn Fn()| -> f64 {
        f();
        let mut best = f64::INFINITY;
        for _ in 0..iters {
            let t = std::time::Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64());
        }
        best
    };
    let t = bench(15, &|| {
        for _ in 0..n {
            dev.dispatch(pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) * 1e6
        / n as f64;

    let weight_mb = (M * WORDS * 4 * 2) as f64 / 1e6;
    println!(
        "\n批处理 N={n}：{:.2} µs/次｜有效带宽 {:.1} GB/s（权重 {:.1} MB）",
        t,
        weight_mb / (t / 1e6) / 1e3,
        weight_mb
    );
    println!("  对比：现有双数组 33.67 µs / 124.6 GB/s｜真实纯读上界 902.2 GB/s");
    println!("  理论（按 902.2 GB/s）：{:.1} µs", weight_mb / 902.2 * 1e3);

    // ---- 诊断：只读不乘（2 popc/word），分辨访存与 ALU ----
    let ro_pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(build_spv(true)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
            ],
        })
        .expect("编译 readonly kernel");
    let t_ro = bench(15, &|| {
        for _ in 0..n {
            dev.dispatch(ro_pipe, &[b_wpos, b_wneg, b_xpos, b_xneg, b_y], groups)
                .expect("派发");
        }
        dev.sync().expect("同步");
    }) * 1e6
        / n as f64;

    println!(
        "\n  只读不乘（2 popc/word）：{:.2} µs/次｜{:.1} GB/s",
        t_ro,
        weight_mb / (t_ro / 1e6) / 1e3
    );
    println!(
        "  => 4-popc 的 ALU 成本：{:.2} µs（占 {:.1}%）",
        t - t_ro,
        (t - t_ro) / t * 100.0
    );
}
