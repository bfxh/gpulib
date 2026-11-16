//! 类型推导：`%id` 是什么类型。
//!
//! `dataflow` 能回答「谁用了我」，但回答不了「我是什么类型」。识别三值点积
//! 模式需要后者——比如要判断两个 `OpBitCount` 的结果能否直接相加，就得知道
//! 它们是 `u32` 还是 `i32`（SPIR-V 不隐式转换，类型不符的 `OpIAdd` 根本不
//! 会存在，但优化器需要先知道自己面对的是哪种）。
//!
//! SPIR-V 是显式类型的：每条指令的结果类型就是操作数里的某个 `%type_id`。
//! 所以「推导」其实是两件事：
//!   1. 解析 `OpType*` 指令，建立 `%type_id → Type` 表
//!   2. 对每条有结果的指令，记下 `%value_id → %type_id`
//!
//! 不做真正的类型**推导**（不从操作数反推），只做类型**查表**——因为 SPIR-V
//! 已经把所有类型信息写死了。

use crate::binary::{op, RawModule};
use crate::dataflow::layout;
use std::collections::HashMap;

/// SPIR-V 类型。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Void,
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { component: u32, count: u32 },
    Array { element: u32, length: u32 },
    Struct { members: Vec<u32> },
    Pointer { storage: u32, pointee: u32 },
    /// 未专门处理的类型，保留 opcode 便于排查。
    Other(u16),
}

impl Type {
    pub fn describe(&self) -> String {
        match self {
            Type::Void => "void".into(),
            Type::Bool => "bool".into(),
            Type::Int { width, signed } => {
                format!("{}{}", if *signed { "i" } else { "u" }, width * 8)
            }
            Type::Float { width } => format!("f{}", width * 8),
            Type::Vector { component, count } => format!("vec{count}<%{component}>"),
            Type::Array { element, length } => format!("array<%{element}, %{length}>"),
            Type::Struct { members } => format!("struct<{} 个成员>", members.len()),
            Type::Pointer { storage, pointee } => {
                format!("ptr<{storage}, %{pointee}>")
            }
            Type::Other(op) => format!("op{op}"),
        }
    }
}

/// 类型表 + 值到类型的映射。
#[derive(Debug, Default, Clone)]
pub struct TypeTable {
    /// `%type_id` → 类型
    pub types: HashMap<u32, Type>,
    /// `%value_id` → `%type_id`
    pub value_types: HashMap<u32, u32>,
}

impl TypeTable {
    /// 值（或变量的指针）对应的类型 id。
    pub fn type_id_of(&self, value_id: u32) -> Option<u32> {
        self.value_types.get(&value_id).copied()
    }

    /// 值的类型。
    pub fn type_of(&self, value_id: u32) -> Option<&Type> {
        let tid = self.type_id_of(value_id)?;
        self.types.get(&tid)
    }

    /// 值的整数宽度与符号性（仅当它是整型或整型向量分量时）。
    pub fn int_of(&self, value_id: u32) -> Option<(u32, bool)> {
        match self.type_of(value_id)? {
            Type::Int { width, signed } => Some((*width, *signed)),
            Type::Vector { component, .. } => match self.types.get(component)? {
                Type::Int { width, signed } => Some((*width, *signed)),
                _ => None,
            },
            _ => None,
        }
    }

    /// 是否为有符号整数（标量或向量）。
    pub fn is_signed(&self, value_id: u32) -> Option<bool> {
        self.int_of(value_id).map(|(_, s)| s)
    }

    /// 指针指向的类型 id（对 `OpVariable` / `OpAccessChain` 结果有意义）。
    pub fn pointee_of(&self, value_id: u32) -> Option<u32> {
        match self.type_of(value_id)? {
            Type::Pointer { pointee, .. } => Some(*pointee),
            _ => None,
        }
    }
}

impl RawModule {
    /// 构建类型表。
    pub fn types(&self) -> TypeTable {
        let mut tt = TypeTable::default();

        // 1) 解析所有 OpType*
        for inst in &self.instructions {
            let o = &inst.operands;
            let Some(&result) = o.first() else { continue };
            let ty = match inst.opcode {
                op::TYPE_VOID => Type::Void,
                op::TYPE_BOOL => Type::Bool,
                op::TYPE_INT => {
                    let width = o.get(1).copied().unwrap_or(4);
                    let signed = o.get(2).copied().unwrap_or(0) != 0;
                    Type::Int { width, signed }
                }
                op::TYPE_FLOAT => Type::Float {
                    width: o.get(1).copied().unwrap_or(4),
                },
                op::TYPE_VECTOR => Type::Vector {
                    component: o.get(1).copied().unwrap_or(0),
                    count: o.get(2).copied().unwrap_or(0),
                },
                op::TYPE_ARRAY => Type::Array {
                    element: o.get(1).copied().unwrap_or(0),
                    length: o.get(2).copied().unwrap_or(0),
                },
                op::TYPE_STRUCT => Type::Struct {
                    members: o[1..].to_vec(),
                },
                op::TYPE_POINTER => Type::Pointer {
                    storage: o.get(1).copied().unwrap_or(0),
                    pointee: o.get(2).copied().unwrap_or(0),
                },
                op::TYPE_FUNCTION | op::TYPE_IMAGE | op::TYPE_SAMPLED_IMAGE => {
                    Type::Other(inst.opcode)
                }
                _ => continue,
            };
            tt.types.insert(result, ty);
        }

        // 2) 建立 value → type 映射
        for inst in &self.instructions {
            let Some(l) = layout(inst.opcode) else {
                continue;
            };
            let (Some(rp), Some(tp)) = (l.result, l.result_type) else {
                continue;
            };
            if let (Some(&value), Some(&ty)) = (inst.operands.get(rp), inst.operands.get(tp)) {
                tt.value_types.insert(value, ty);
            }
        }

        tt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::Instruction;

    fn module_with(insts: Vec<Instruction>) -> RawModule {
        RawModule {
            header: Default::default(),
            instructions: insts,
        }
    }

    #[test]
    fn resolves_int_and_vector_types() {
        let m = module_with(vec![
            // %10 = OpTypeInt 32 0      → u32
            Instruction::new(op::TYPE_INT, vec![10, 32, 0]),
            // %11 = OpTypeInt 32 1      → i32
            Instruction::new(op::TYPE_INT, vec![11, 32, 1]),
            // %12 = OpTypeVector %10 3  → vec3<u32>
            Instruction::new(op::TYPE_VECTOR, vec![12, 10, 3]),
            // %1 = OpVariable %10 ...   → 值的类型是 u32（这里借用 VARIABLE 布局）
            Instruction::new(op::VARIABLE, vec![10, 1, 2]),
        ]);
        let tt = m.types();

        assert_eq!(tt.type_of(1), Some(&Type::Int { width: 32, signed: false }));
        assert_eq!(tt.int_of(1), Some((32, false)));
        assert_eq!(tt.is_signed(1), Some(false));

        assert_eq!(
            tt.types.get(&11),
            Some(&Type::Int { width: 32, signed: true })
        );
        assert_eq!(
            tt.types.get(&12),
            Some(&Type::Vector { component: 10, count: 3 })
        );
        // 向量的分量类型是 u32
        assert_eq!(tt.types.get(&12).map(|t| t.describe()), Some("vec3<%10>".into()));
    }

    #[test]
    fn pointer_pointee_is_accessible() {
        let m = module_with(vec![
            Instruction::new(op::TYPE_INT, vec![10, 32, 0]),
            // %13 = OpTypePointer StorageBuffer %10
            Instruction::new(op::TYPE_POINTER, vec![13, 12, 10]),
            Instruction::new(op::VARIABLE, vec![13, 1, 12]),
        ]);
        let tt = m.types();
        assert_eq!(tt.pointee_of(1), Some(10));
    }

    #[test]
    fn unknown_value_has_no_type() {
        let m = module_with(vec![Instruction::new(op::TYPE_INT, vec![10, 32, 0])]);
        let tt = m.types();
        assert_eq!(tt.type_of(999), None);
    }
}
