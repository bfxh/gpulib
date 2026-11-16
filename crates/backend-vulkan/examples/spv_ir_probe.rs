//! 最小验证：用 naga IR 直接构造带 `subgroupBallot` 的 compute shader。
//!
//! 目的：WGSL 前端把 `enable subgroups` 标成 Unimplemented，但 **SPIR-V 后端支持**
//! `OpGroupNonUniformBallot`。所以绕过前端、直接构造 IR，就能生成带 subgroup 的 SPIR-V。
//!
//! 如果这个能生成 SPIR-V 并被 Vulkan 驱动接受，就证明「自研后端」这条路可行。
//!
//! 生成的 shader 语义：
//! ```wgsl
//! @group(0) @binding(0) var<storage, read_write> out: array<vec4<u32>>;
//! @compute @workgroup_size(64)
//! fn main(@builtin(local_invocation_index) lid: u32) {
//!     let pred = lid < 32u;
//!     out[0] = subgroupBallot(pred);
//! }
//! ```

use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, Binding, BinaryOperator, BuiltIn, EntryPoint, Expression, Function,
    FunctionArgument, GlobalVariable, Literal, Module, ResourceBinding, Scalar, ScalarKind,
    ShaderStage, Statement, StorageAccess, Type, TypeInner, VectorSize,
};

fn main() {
    let mut module = Module::default();

    let scalar_u32 = Scalar {
        kind: ScalarKind::Uint,
        width: 4,
    };
    let scalar_bool = Scalar {
        kind: ScalarKind::Bool,
        width: 1,
    };

    let ty_u32 = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(scalar_u32),
        },
        Default::default(),
    );
    let _ty_bool = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(scalar_bool),
        },
        Default::default(),
    );
    let ty_vec4_u32 = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: scalar_u32,
            },
        },
        Default::default(),
    );
    let ty_arr = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: ty_vec4_u32,
                size: ArraySize::Constant(std::num::NonZeroU32::new(64).unwrap()),
                stride: 16,
            },
        },
        Default::default(),
    );

    let out_var = module.global_variables.append(
        GlobalVariable {
            name: Some("out".into()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: ty_arr,
            init: None,
            memory_decorations: Default::default(),
        },
        Default::default(),
    );

    let mut function = Function {
        name: Some("main".into()),
        arguments: vec![FunctionArgument {
            name: Some("lid".into()),
            ty: ty_u32,
            binding: Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)),
        }],
        result: None,
        local_variables: Default::default(),
        expressions: Default::default(),
        named_expressions: Default::default(),
        body: Default::default(),
        diagnostic_filter_leaf: None,
    };

    // pred = lid < 32u
    let lid_expr = function
        .expressions
        .append(Expression::FunctionArgument(0), Default::default());
    let lit32 = function.expressions.append(
        Expression::Literal(Literal::U32(32)),
        Default::default(),
    );
    let pred = function.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Less,
            left: lid_expr,
            right: lit32,
        },
        Default::default(),
    );

    // ballot = subgroupBallot(pred)
    let ballot_result = function
        .expressions
        .append(Expression::SubgroupBallotResult, Default::default());
    // naga 要求显式声明「哪些表达式在当前语句点可见」（WGSL 前端会自动加 Emit）。
    // 注意：FunctionArgument / Literal 这类叶子表达式自动在作用域内，只需 Emit 计算结果。
    let emit_pre = naga::Range::from_index_range(2u32..3u32, &function.expressions);
    function.body.push(Statement::Emit(emit_pre), Default::default());
    function.body.push(
        Statement::SubgroupBallot {
            result: ballot_result,
            predicate: Some(pred),
        },
        Default::default(),
    );

    // out[0] = ballot
    let out_expr = function.expressions.append(
        Expression::GlobalVariable(out_var),
        Default::default(),
    );
    let zero = function
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Default::default());
    let access = function.expressions.append(
        Expression::Access {
            base: out_expr,
            index: zero,
        },
        Default::default(),
    );
    let emit_post = naga::Range::from_index_range(6u32..7u32, &function.expressions);
    function.body.push(Statement::Emit(emit_post), Default::default());
    function.body.push(
        Statement::Store {
            pointer: access,
            value: ballot_result,
        },
        Default::default(),
    );

    module.entry_points.push(EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [64, 1, 1],
        workgroup_size_overrides: None,
        incoming_ray_payload: None,
        mesh_info: None,
        task_payload: None,
        function,
    });

    // 验证 + 生成 SPIR-V
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(&module).expect("naga 验证失败");
    let options = spv::Options::default();
    let words = spv::write_vec(&module, &info, &options, None).expect("SPIR-V 生成失败");

    println!(
        "✓ 用 naga IR 直接构造，生成带 subgroupBallot 的 SPIR-V：{} 字（{} 字节）",
        words.len(),
        words.len() * 4
    );
    println!("  这证明：WGSL 前端的 enable subgroups 限制可以绕过。");
}
