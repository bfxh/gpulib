//! SSA 数据流分析：def-use 图。
//!
//! `binary` 模块只认识「指令流」，不知道谁定义了哪个 `%id`、谁又用了它。
//! 做任何真正的优化（死代码消除、公共子表达式消除、指令替换）都要先有这张图。
//!
//! # 怎么知道哪一位是 id
//!
//! SPIR-V 每条指令的格式不同：有的第 0 位是结果类型、第 1 位是结果 id，
//! 有的只有结果 id，有的是纯字面量。这里用一张显式的布局表覆盖常用指令，
//! **未列出的指令保守跳过**（不参与分析），避免把字面量误当成 id。
//!
//! 这是「结构级」到「数据流级」的第一步：还不够做类型推导，但足以回答
//! 「这条指令的结果有没有人用」。

use crate::binary::{op, RawModule};
use std::collections::HashMap;

/// 一条指令的操作数布局。
#[derive(Debug, Clone, Copy)]
pub struct Layout {
    /// `operands` 里结果 id 的位置；无结果则为 `None`。
    pub result: Option<usize>,
    /// `operands` 里结果类型 id 的位置。
    pub result_type: Option<usize>,
    /// 其余作为 id 的操作数位置（不含结果与结果类型）。
    pub id_operands: &'static [usize],
}

const fn lay(result: Option<usize>, result_type: Option<usize>, ids: &'static [usize]) -> Layout {
    Layout {
        result,
        result_type,
        id_operands: ids,
    }
}

/// 返回该 opcode 的操作数布局；未收录的返回 `None`。
pub fn layout(opcode: u16) -> Option<Layout> {
    use op::*;
    Some(match opcode {
        // ---- 无结果 id ----
        CAPABILITY | MEMORY_MODEL | FUNCTION_END => lay(None, None, &[]),
        EXT_INST_IMPORT => lay(Some(0), None, &[]),
        TYPE_INT => lay(Some(0), None, &[]),
        TYPE_VECTOR => lay(Some(0), None, &[1]),
        TYPE_ARRAY => lay(Some(0), None, &[1, 2]),
        TYPE_STRUCT => lay(Some(0), None, &[1, 2, 3, 4, 5, 6, 7]),
        TYPE_POINTER => lay(Some(0), None, &[2]),
        CONSTANT => lay(Some(0), None, &[]),
        VARIABLE => lay(Some(1), Some(0), &[]),
        FUNCTION_PARAMETER => lay(Some(1), Some(0), &[]),
        LABEL => lay(Some(0), None, &[]),
        DECORATE => lay(None, None, &[0]),

        // ---- 有结果 id ----
        ENTRY_POINT => lay(None, None, &[1]),
        EXECUTION_MODE => lay(None, None, &[0]),
        LOAD | BIT_COUNT => lay(Some(1), Some(0), &[2]),
        BITCAST => lay(Some(1), Some(0), &[2]),
        LOGICAL_OR => lay(Some(1), Some(0), &[2, 3]),
        RETURN => lay(None, None, &[]),
        TYPE_VOID | TYPE_BOOL => lay(Some(0), None, &[]),
        TYPE_FUNCTION => lay(Some(0), None, &[1, 2, 3, 4, 5, 6, 7]),

        I_ADD | I_SUB | I_MUL | U_DIV | U_MOD | S_DIV | S_MOD | S_LESS_THAN | U_LESS_THAN
        | I_EQUAL | LOGICAL_AND | SHIFT_LEFT_LOGICAL | SHIFT_RIGHT_LOGICAL | BITWISE_AND
        | BITWISE_OR | BITWISE_XOR => lay(Some(1), Some(0), &[2, 3]),

        ACCESS_CHAIN => lay(Some(1), Some(0), &[2, 3, 4, 5, 6, 7]),
        COMPOSITE_EXTRACT => lay(Some(1), Some(0), &[2]),
        GROUP_NON_UNIFORM_I_ADD => lay(Some(1), Some(0), &[4]),

        STORE => lay(None, None, &[0, 1]),
        BRANCH => lay(None, None, &[0]),
        BRANCH_CONDITIONAL => lay(None, None, &[0]),
        SELECTION_MERGE => lay(None, None, &[0]),
        LOOP_MERGE => lay(None, None, &[0]),

        FUNCTION => lay(Some(1), Some(0), &[3]),

        _ => return None,
    })
}

/// `%id` → 定义它的指令索引；`%id` → 使用它的 (指令索引, 操作数位置) 列表。
#[derive(Debug, Default, Clone)]
pub struct DefUse {
    pub def: HashMap<u32, usize>,
    pub uses: HashMap<u32, Vec<(usize, usize)>>,
}

impl DefUse {
    /// 定义该 id 的指令索引。
    pub fn def_of(&self, id: u32) -> Option<usize> {
        self.def.get(&id).copied()
    }

    /// 使用该 id 的位置列表。
    pub fn uses_of(&self, id: u32) -> &[(usize, usize)] {
        self.uses.get(&id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// 使用次数。
    pub fn use_count(&self, id: u32) -> usize {
        self.uses.get(&id).map(|v| v.len()).unwrap_or(0)
    }

    /// 有定义但没有任何使用者的 id（死代码候选）。
    pub fn unused_ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .def
            .keys()
            .filter(|id| self.use_count(**id) == 0)
            .copied()
            .collect();
        v.sort_unstable();
        v
    }
}

impl RawModule {
    /// 构建 def-use 图。未收录布局的指令会被跳过（保守）。
    pub fn def_use(&self) -> DefUse {
        let mut du = DefUse::default();
        for (idx, inst) in self.instructions.iter().enumerate() {
            let Some(l) = layout(inst.opcode) else {
                continue;
            };
            if let Some(rp) = l.result {
                if let Some(&id) = inst.operands.get(rp) {
                    du.def.insert(id, idx);
                }
            }
            for &op_pos in l.id_operands {
                if let Some(&id) = inst.operands.get(op_pos) {
                    du.uses.entry(id).or_default().push((idx, op_pos));
                }
            }
        }
        du
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{Instruction, RawModule};

    fn module_with(insts: Vec<Instruction>) -> RawModule {
        RawModule {
            header: Default::default(),
            instructions: insts,
        }
    }

    #[test]
    fn builds_def_use_for_load_and_bitcount() {
        // %1 = OpVariable ...（结果在第 1 位）
        // %2 = OpLoad %uint %1        → 定义 %2，使用 %1
        // %3 = OpBitCount %uint %2    → 定义 %3，使用 %2
        let m = module_with(vec![
            Instruction::new(op::VARIABLE, vec![100, 1, 2]),   // type=100, res=1
            Instruction::new(op::LOAD, vec![100, 2, 1]),       // type=100, res=2, ptr=1
            Instruction::new(op::BIT_COUNT, vec![100, 3, 2]),  // type=100, res=3, arg=2
        ]);
        let du = m.def_use();

        assert_eq!(du.def_of(1), Some(0));
        assert_eq!(du.def_of(2), Some(1));
        assert_eq!(du.def_of(3), Some(2));

        assert_eq!(du.uses_of(1), &[(1, 2)]);
        assert_eq!(du.uses_of(2), &[(2, 2)]);
        assert_eq!(du.use_count(3), 0, "%3 无人使用");
        assert_eq!(du.unused_ids(), vec![3]);
    }

    #[test]
    fn subgroup_add_skips_scope_and_group_op_literals() {
        // [type, result, execution_scope(literal), group_op(literal), value(id)]
        let m = module_with(vec![Instruction::new(
            op::GROUP_NON_UNIFORM_I_ADD,
            vec![100, 5, 3, 0, 4],
        )]);
        let du = m.def_use();
        assert_eq!(du.def_of(5), Some(0));
        // 只有 value（位置 4）被当作使用，scope=3 / group_op=0 是字面量
        assert_eq!(du.uses_of(4), &[(0, 4)]);
        assert_eq!(du.use_count(3), 0);
        assert_eq!(du.use_count(0), 0);
    }

    #[test]
    fn unknown_opcode_is_skipped() {
        let m = module_with(vec![Instruction::new(0xFFFE, vec![1, 2, 3])]);
        let du = m.def_use();
        assert!(du.def.is_empty(), "未收录的指令不应被分析");
        assert!(du.uses.is_empty());
    }
}
