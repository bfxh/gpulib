//! 用 naga IR 直接构造 SPIR-V 的 kernel 生成器。
//!
//! 这是「自研后端」的第一块砖：不经过 WGSL 前端，直接构造 naga IR 并生成
//! SPIR-V。动机很具体——WGSL 前端的 `enable subgroups` 在 naga 29 仍被拒绝
//! （`the subgroups enable-extension is not yet supported`），但 SPIR-V 后端
//! 支持 `OpGroupNonUniformIAdd`。绕过前端就能写出 WGSL 表达不了的 kernel。
//!
//! 第一个落地成果：warp 协作三值 GEMV，相对「每线程一行」的写法提速 4.95×
//! （33.67 µs → 6.81 µs，M=K=4096，批处理口径）。
//!
//! # 约束
//!
//! 生成器按「一个 warp（32 lane）协作算一行」组织：
//! - 每 lane 负责该行的 `k/1024` 个 word（K=4096 时是 4 个）
//! - 因此要求 `k % 1024 == 0`
//! - 每 workgroup 256 线程 = 8 个 warp，dispatch 组数为 `ceil(m / 8)`

pub mod binary;
pub mod control_flow;
pub mod dataflow;
pub mod edit;
pub mod types;
pub mod rewrite;

use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, BinaryOperator, Binding, BuiltIn, CollectiveOperation, EntryPoint,
    Expression, Function, FunctionArgument, GlobalVariable, Handle, Literal, MathFunction, Module,
    ResourceBinding, Scalar, ScalarKind, ShaderStage, Statement, StorageAccess, SubgroupOperation,
    Type, TypeInner, VectorSize,
};

/// 三值 GEMV 的两种变体。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GemvMode {
    /// 完整乘加：每 word 4 次 `countOneBits`。
    Full,
    /// 只读不乘：每 word 2 次 `countOneBits`，不做激活读取。
    /// 用于分辨「访存」与「ALU」谁是瓶颈。
    ReadOnly,
}

/// 生成 warp 协作三值 GEMV 的 SPIR-V。
///
/// 数据布局与 `gemv_trit.wgsl` 一致：pos/neg 双位平面，每 word 32 个 trit。
/// 输出 `y[i32]`，每行一个和。
///
/// 绑定顺序：`wpos, wneg, xpos, xneg, y`（`ReadOnly` 模式下 `xpos/xneg`
/// 保持声明但未读取，便于复用同一套 buffer 绑定）。
pub fn build_trit_gemv_warp(m: usize, k: usize, mode: GemvMode) -> Vec<u32> {
    assert!(m > 0, "M 必须大于 0");
    assert!(
        k % 1024 == 0,
        "K 必须是 1024 的倍数（每 lane 至少处理 1 个 word），收到 {k}"
    );

    let words = k / 32; // 每行的 word 数
    let per_thread = words / 32; // 每 lane 处理几个 word
    let readonly = mode == GemvMode::ReadOnly;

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

    let mk_arr = |n: usize, base| Type {
        name: None,
        inner: TypeInner::Array {
            base,
            size: ArraySize::Constant(
                std::num::NonZeroU32::new(n as u32).expect("数组长度不能为 0"),
            ),
            stride: 4,
        },
    };
    let ty_w = module
        .types
        .insert(mk_arr(m * words, ty_u32), Default::default());
    let ty_x = module
        .types
        .insert(mk_arr(words, ty_u32), Default::default());
    let ty_y = module
        .types
        .insert(mk_arr(m, ty_i32), Default::default());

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

    // ---- 叶子表达式：Literal / FunctionArgument / GlobalVariable ----
    // 它们已在作用域内，不能出现在 Emit 区间里。
    let l0 = f
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Default::default());
    let l32 = f
        .expressions
        .append(Expression::Literal(Literal::U32(32)), Default::default());
    let l_words = f.expressions.append(
        Expression::Literal(Literal::U32(words as u32)),
        Default::default(),
    );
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

    // ---- 计算表达式从这里开始连续排布 ----
    let compute_start = f.expressions.len() as u32;

    let bin = |f: &mut Function, op, l, r| {
        f.expressions.append(
            Expression::Binary {
                op,
                left: l,
                right: r,
            },
            Default::default(),
        )
    };

    let gid_x = f.expressions.append(
        Expression::Access {
            base: gid_vec,
            index: l0,
        },
        Default::default(),
    );
    let row = bin(&mut f, BinaryOperator::Divide, gid_x, l32);
    let lane = bin(&mut f, BinaryOperator::Modulo, gid_x, l32);
    let base = bin(&mut f, BinaryOperator::Multiply, row, l_words);
    let mut woff = bin(&mut f, BinaryOperator::Add, base, lane);
    let mut xoff = lane;

    let mut acc: Option<Handle<Expression>> = None;

    for i in 0..per_thread {
        let rd = |f: &mut Function, gv: Handle<Expression>, off| {
            let p = f.expressions.append(
                Expression::Access { base: gv, index: off },
                Default::default(),
            );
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

        let s3 = if readonly {
            // 2 次 popc：popc(wp) - popc(wn)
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

        if i + 1 < per_thread {
            woff = bin(&mut f, BinaryOperator::Add, woff, l32);
            xoff = bin(&mut f, BinaryOperator::Add, xoff, l32);
        }
    }
    let acc = acc.expect("per_thread 至少为 1");

    let cond = bin(&mut f, BinaryOperator::Equal, lane, l0);
    let yptr = f.expressions.append(
        Expression::Access {
            base: g_y,
            index: row,
        },
        Default::default(),
    );

    // 归约结果由语句产生，不放进 Emit 区间
    let res = f.expressions.append(
        Expression::SubgroupOperationResult { ty: ty_i32 },
        Default::default(),
    );
    let res_index = res.index() as u32;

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

/// 该 kernel 需要的 dispatch 组数（每 workgroup 8 个 warp，每 warp 一行）。
pub fn dispatch_groups(m: usize) -> u32 {
    m.div_ceil(8) as u32
}
