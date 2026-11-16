//! 指令编辑：插入 / 删除 / id 分配 / 引用修正。
//!
//! 这是自动改写的前置能力。现在 `RawModule` 只能改已有操作数（改 workgroup
//! size 就是这么做的），不能增删指令。而「识别 4-popc 序列并替换」必然要：
//!   1. 插入新指令（先分配 id）
//!   2. 删除旧指令
//!   3. 更新所有对被删 id 的引用
//!
//! # 危险提示
//!
//! 删除一条指令不会自动清理它的使用者。如果被删指令的结果仍被引用，产出的
//! SPIR-V 就是坏的（驱动会拒绝，或者更糟：行为未定义）。调用方要么自己保证
//! 引用已处理，要么用 `replace_uses` 把引用改到别处。
//!
//! `bound` 必须大于所有 id——`alloc_id` 会维护它，但手工构造 id 时就没人管了。

use crate::binary::{Instruction, RawModule};
use crate::dataflow::layout;

impl RawModule {
    /// 分配一个新的唯一 id，并同步抬高 `header.bound`。
    ///
    /// SPIR-V 要求所有 id 小于 bound，否则驱动直接拒绝模块。
    pub fn alloc_id(&mut self) -> u32 {
        let id = self.header.bound.max(1);
        self.header.bound = id + 1;
        id
    }

    /// 在 `at` 处插入一条指令。
    ///
    /// 注意：插入会让其后所有指令的索引后移，调用方若持有索引需要自行调整。
    pub fn insert(&mut self, at: usize, inst: Instruction) {
        let at = at.min(self.instructions.len());
        self.instructions.insert(at, inst);
    }

    /// 删除 `at` 处的指令并返回它。
    ///
    /// 不会检查是否有人引用它的结果——见模块文档的警告。
    pub fn remove(&mut self, at: usize) -> Option<Instruction> {
        if at < self.instructions.len() {
            Some(self.instructions.remove(at))
        } else {
            None
        }
    }

    /// 把 `old_id` 的所有使用替换为 `new_id`，返回替换处数。
    ///
    /// 只替换 `layout` 明确标注为 id 的操作数位置，避免误改字面量
    /// （例如 `OpGroupNonUniformIAdd` 的 execution_scope）。
    pub fn replace_uses(&mut self, old_id: u32, new_id: u32) -> usize {
        let mut count = 0;
        for inst in &mut self.instructions {
            let Some(l) = layout(inst.opcode) else {
                continue;
            };
            for &pos in l.id_operands {
                if let Some(slot) = inst.operands.get_mut(pos) {
                    if *slot == old_id {
                        *slot = new_id;
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// 该 id 是否仍被任何指令使用。
    pub fn is_used(&self, id: u32) -> bool {
        self.instructions.iter().any(|inst| {
            let Some(l) = layout(inst.opcode) else {
                return false;
            };
            l.id_operands
                .iter()
                .any(|&pos| inst.operands.get(pos).copied() == Some(id))
        })
    }

    /// 找出定义该 id 的指令索引。
    pub fn defining_index(&self, id: u32) -> Option<usize> {
        self.instructions.iter().position(|inst| {
            let Some(l) = layout(inst.opcode) else {
                return false;
            };
            l.result
                .and_then(|pos| inst.operands.get(pos).copied())
                == Some(id)
        })
    }

    /// 安全的删除：仅当该 id 已无人使用时才删，返回是否删除成功。
    ///
    /// 这是改写场景里最常用的形式——先去引用、再删定义。
    pub fn remove_if_dead(&mut self, id: u32) -> bool {
        if self.is_used(id) {
            return false;
        }
        match self.defining_index(id) {
            Some(idx) => {
                self.remove(idx);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::op;

    fn module_with(insts: Vec<Instruction>) -> RawModule {
        RawModule {
            header: Default::default(),
            instructions: insts,
        }
    }

    #[test]
    fn alloc_id_keeps_bound_above_all_ids() {
        let mut m = module_with(vec![Instruction::new(op::TYPE_INT, vec![10, 32, 0])]);
        m.header.bound = 11;
        let a = m.alloc_id();
        let b = m.alloc_id();
        assert_eq!(a, 11);
        assert_eq!(b, 12);
        assert_eq!(m.header.bound, 13, "bound 必须大于所有已分配 id");
    }

    #[test]
    fn insert_and_remove_keep_order() {
        let mut m = module_with(vec![
            Instruction::new(op::LABEL, vec![1]),
            Instruction::new(op::RETURN, vec![]),
        ]);
        m.insert(1, Instruction::new(op::BRANCH, vec![2]));
        assert_eq!(m.instructions[1].opcode, op::BRANCH);

        let removed = m.remove(1).expect("应能删除");
        assert_eq!(removed.opcode, op::BRANCH);
        assert_eq!(m.instructions.len(), 2);
    }

    #[test]
    fn replace_uses_skips_literals() {
        // OpGroupNonUniformIAdd: [type, result, scope(字面量), group_op(字面量), value(id)]
        let mut m = module_with(vec![
            Instruction::new(op::GROUP_NON_UNIFORM_I_ADD, vec![100, 5, 3, 0, 4]),
            Instruction::new(op::BITCAST, vec![100, 6, 5]),
        ]);
        // 把 value id 4 换成 7
        let n = m.replace_uses(4, 7);
        assert_eq!(n, 1);
        assert_eq!(m.instructions[0].operands[4], 7);

        // 把 result id 5 换成 8（被 OpBitcast 使用）
        let n = m.replace_uses(5, 8);
        assert_eq!(n, 1);
        assert_eq!(m.instructions[1].operands[2], 8);

        // 字面量 3 不应被换成 8
        m.replace_uses(3, 8);
        assert_eq!(m.instructions[0].operands[2], 3, "字面量不应被当作 id 替换");
    }

    #[test]
    fn remove_if_dead_only_when_unused() {
        let mut m = module_with(vec![
            Instruction::new(op::BIT_COUNT, vec![100, 5, 4]),
            Instruction::new(op::BITCAST, vec![100, 6, 5]),
        ]);
        // %5 被 %6 使用 → 不能删
        assert!(!m.remove_if_dead(5));
        assert_eq!(m.instructions.len(), 2);

        // 先断开引用，再删
        m.replace_uses(5, 6);
        assert!(m.remove_if_dead(5));
        assert_eq!(m.instructions.len(), 1);
    }

    #[test]
    fn insert_then_remove_round_trips_bytes() {
        let mut m = module_with(vec![
            Instruction::new(op::LABEL, vec![1]),
            Instruction::new(op::RETURN, vec![]),
        ]);
        let before = m.to_bytes();

        let id = m.alloc_id();
        m.insert(1, Instruction::new(op::BITCAST, vec![2, id, 1]));
        assert_ne!(m.to_bytes(), before);

        m.remove(1);
        // bound 已被抬高，字节不会完全一致，但指令流应恢复
        let after = crate::binary::RawModule::parse(&m.to_bytes()).expect("应可解析");
        assert_eq!(after.instructions.len(), 2);
        assert_eq!(after.instructions[1].opcode, op::RETURN);
    }
}
