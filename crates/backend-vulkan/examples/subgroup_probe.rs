//! 最小验证：用 naga IR 构造 `subgroupAdd`（OpGroupNonUniformIAdd），
//! 生成 SPIR-V 后直接在 GPU 上运行并校验结果。
//!
//! 语义（等价 WGSL，但前端不支持 `enable subgroups`）：
//! ```wgsl
//! enable subgroups;
//! @compute @workgroup_size(64)
//! fn main(@builtin(local_invocation_index) lid: u32) {
//!     out[lid] = subgroupAdd(i32(lid));
//! }
//! ```
//!
//! 期望：warp 0 的 32 个线程各写 0+1+...+31 = 496，
//!       warp 1 的 32 个线程各写 32+33+...+63 = 1520。
//!
//! 验证要点：naga 能生成该指令 + 4060 Ti 驱动接受 + 数值正确 + 子组大小为 32。

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, Binding, BuiltIn, CollectiveOperation, EntryPoint, Expression,
    Function, FunctionArgument, GlobalVariable, Module, ResourceBinding, Scalar, ScalarKind,
    ShaderStage, Statement, StorageAccess, SubgroupOperation, Type, TypeInner,
};

const N: usize = 64;

fn build_spv() -> Vec<u32> {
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
    let ty_arr = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: ty_i32,
                size: ArraySize::Constant(std::num::NonZeroU32::new(N as u32).unwrap()),
                stride: 4,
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

    // 0: lid
    let lid = function
        .expressions
        .append(Expression::FunctionArgument(0), Default::default());
    // 1: v = i32(lid)
    let v = function.expressions.append(
        Expression::As {
            expr: lid,
            kind: ScalarKind::Sint,
            convert: None,
        },
        Default::default(),
    );
    // 2: res = subgroupAdd(v)
    let res = function.expressions.append(
        Expression::SubgroupOperationResult { ty: ty_i32 },
        Default::default(),
    );

    // Emit 只需要包含「计算表达式」；FunctionArgument 是叶子，自动可见。
    let emit_pre = naga::Range::from_index_range(1u32..2u32, &function.expressions);
    function.body.push(Statement::Emit(emit_pre), Default::default());
    function.body.push(
        Statement::SubgroupCollectiveOperation {
            op: SubgroupOperation::Add,
            collective_op: CollectiveOperation::Reduce,
            argument: v,
            result: res,
        },
        Default::default(),
    );

    // 3: out 变量，4: out[lid]
    let out_e = function.expressions.append(
        Expression::GlobalVariable(out_var),
        Default::default(),
    );
    let acc = function.expressions.append(
        Expression::Access {
            base: out_e,
            index: lid,
        },
        Default::default(),
    );
    // GlobalVariable 与 FunctionArgument 同属叶子，已在作用域内，只需 Emit Access
    let emit_post = naga::Range::from_index_range(4u32..5u32, &function.expressions);
    function.body.push(Statement::Emit(emit_post), Default::default());
    function.body.push(
        Statement::Store {
            pointer: acc,
            value: res,
        },
        Default::default(),
    );

    module.entry_points.push(EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [N as u32, 1, 1],
        workgroup_size_overrides: None,
        incoming_ray_payload: None,
        mesh_info: None,
        task_payload: None,
        function,
    });

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(&module).expect("naga 验证失败");
    spv::write_vec(&module, &info, &spv::Options::default(), None).expect("SPIR-V 生成失败")
}

fn main() {
    let words = build_spv();
    println!("✓ 生成带 subgroupAdd 的 SPIR-V：{} 字", words.len());

    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    let b_out = dev.create_buffer(N * 4).expect("分配 out");
    dev.upload(b_out, &vec![0u8; N * 4]).expect("清零");

    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(words),
            entry: "main".to_string(),
            workgroup: [N as u32, 1, 1],
            bindings: vec![BindingKind::Storage],
        })
        .expect("编译 subgroupAdd kernel");

    dev.dispatch(pipe, &[b_out], [1, 1, 1]).expect("派发");
    dev.sync().expect("同步");

    let raw = dev.download(b_out).expect("回读");
    let got: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let expect0 = (0..32).sum::<i32>(); // 496
    let expect1 = (32..64).sum::<i32>(); // 1520

    let ok0 = got[..32].iter().all(|&v| v == expect0);
    let ok1 = got[32..].iter().all(|&v| v == expect1);

    println!("\nsubgroupAdd 结果：");
    println!("  warp0 期望 {expect0}，实得 {} —— {}", got[0], if ok0 { "OK" } else { "FAIL" });
    println!("  warp1 期望 {expect1}，实得 {} —— {}", got[32], if ok1 { "OK" } else { "FAIL" });
    println!("  前 8 个值：{:?}", &got[..8]);

    assert!(ok0 && ok1, "subgroupAdd 结果不正确");
    println!("\n✓ 驱动接受 subgroup 算术指令，且子组划分与预期一致（每 32 线程一组）");
}
