//! 控制流图：基本块划分、前驱/后继、回边识别。
//!
//! `dataflow` 的 def-use 是**全局**统计的，它分不清「这个使用发生在循环内还是
//! 循环外」。而 GEMV 的全部计算都在一个 4 次迭代的循环里——不懂控制流，就看不懂
//! 这个 kernel。
//!
//! 本模块做三件事：
//!   1. 按 `OpLabel` 划分基本块
//!   2. 解析 `OpBranch` / `OpBranchConditional` 建立前驱后继
//!   3. 用「边指向靠前的块」识别回边，从而圈出循环
//!
//! 还没做支配树（严格判定循环需要它），回边判定用的是 SPIR-V 指令顺序这一
//! 结构性启发——对结构化控制流（编译器生成的代码基本都是）成立。

use crate::binary::{op, RawModule};
use std::collections::HashMap;

/// 一个基本块：从 `OpLabel` 之后，到下一条控制流指令为止。
#[derive(Debug, Clone)]
pub struct BasicBlock {
    /// `OpLabel` 的结果 id。
    pub label: u32,
    /// 在 `module.instructions` 里的起始索引（`OpLabel` 之后）。
    pub start: usize,
    /// 结束索引（不含）。
    pub end: usize,
    /// 后继块的 label。
    pub successors: Vec<u32>,
}

impl BasicBlock {
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 控制流图。
#[derive(Debug, Default)]
pub struct Cfg {
    pub blocks: Vec<BasicBlock>,
    /// label → 块索引
    pub index_of: HashMap<u32, usize>,
    /// label → 前驱 label 列表
    pub predecessors: HashMap<u32, Vec<u32>>,
}

impl Cfg {
    pub fn block(&self, label: u32) -> Option<&BasicBlock> {
        self.index_of.get(&label).map(|i| &self.blocks[*i])
    }

    /// 回边（`from → to`，且 `to` 的块索引不大于 `from`）。
    pub fn back_edges(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for b in &self.blocks {
            let (Some(&fi), Some(_)) = (self.index_of.get(&b.label), Some(())) else {
                continue;
            };
            for succ in &b.successors {
                if let Some(&ti) = self.index_of.get(succ) {
                    if ti <= fi {
                        out.push((b.label, *succ));
                    }
                }
            }
        }
        out
    }

    /// 循环头集合（回边的目标）。
    pub fn loop_headers(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.back_edges().into_iter().map(|(_, to)| to).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// 判定某个块是否位于某个循环内。
    ///
    /// 简化规则：块索引落在「循环头 … 其回边源」之间即视为循环体。对结构化
    /// 单层循环成立；嵌套循环需要支配树才能精确判定。
    pub fn in_loop(&self, label: u32) -> bool {
        let Some(&idx) = self.index_of.get(&label) else {
            return false;
        };
        for (from, to) in self.back_edges() {
            let (Some(&hi), Some(&fi)) = (self.index_of.get(&to), self.index_of.get(&from)) else {
                continue;
            };
            if idx >= hi && idx <= fi {
                return true;
            }
        }
        false
    }
}

impl RawModule {
    /// 构建控制流图。
    pub fn cfg(&self) -> Cfg {
        // 1) 按 OpLabel 切块
        let mut blocks: Vec<BasicBlock> = Vec::new();
        let mut cur: Option<(u32, usize)> = None;
        for (idx, inst) in self.instructions.iter().enumerate() {
            if inst.opcode == op::LABEL {
                if let Some((label, start)) = cur.take() {
                    blocks.push(BasicBlock {
                        label,
                        start,
                        end: idx,
                        successors: Vec::new(),
                    });
                }
                if let Some(&label) = inst.operands.first() {
                    cur = Some((label, idx + 1));
                }
            }
        }
        if let Some((label, start)) = cur {
            blocks.push(BasicBlock {
                label,
                start,
                end: self.instructions.len(),
                successors: Vec::new(),
            });
        }

        let index_of: HashMap<u32, usize> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.label, i))
            .collect();

        // 2) 解析每个块末尾的分支，填后继
        for b in &mut blocks {
            // 块内最后一条控制流指令
            for inst in &self.instructions[b.start..b.end] {
                match inst.opcode {
                    op::BRANCH => {
                        if let Some(&t) = inst.operands.first() {
                            b.successors.push(t);
                        }
                    }
                    op::BRANCH_CONDITIONAL => {
                        // [cond, true_label, false_label]
                        if let Some(&t) = inst.operands.get(1) {
                            b.successors.push(t);
                        }
                        if let Some(&f) = inst.operands.get(2) {
                            b.successors.push(f);
                        }
                    }
                    _ => {}
                }
            }
        }

        // 3) 前驱表
        let mut predecessors: HashMap<u32, Vec<u32>> = HashMap::new();
        for b in &blocks {
            for s in &b.successors {
                predecessors.entry(*s).or_default().push(b.label);
            }
        }

        Cfg {
            blocks,
            index_of,
            predecessors,
        }
    }

    /// 某条指令（全局索引）落在哪个块里。
    pub fn block_of_instruction(&self, cfg: &Cfg, idx: usize) -> Option<u32> {
        cfg.blocks
            .iter()
            .find(|b| idx >= b.start && idx < b.end)
            .map(|b| b.label)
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
    fn splits_blocks_and_links_successors() {
        // %1: 入口，无条件跳到 %2
        // %2: 条件跳转到 %3 / %4
        // %3: 跳回 %2（回边）
        // %4: 返回
        let m = module_with(vec![
            Instruction::new(op::LABEL, vec![1]),
            Instruction::new(op::BRANCH, vec![2]),
            Instruction::new(op::LABEL, vec![2]),
            Instruction::new(op::BRANCH_CONDITIONAL, vec![99, 3, 4]),
            Instruction::new(op::LABEL, vec![3]),
            Instruction::new(op::BRANCH, vec![2]),
            Instruction::new(op::LABEL, vec![4]),
            Instruction::new(op::RETURN, vec![]),
        ]);
        let cfg = m.cfg();

        assert_eq!(cfg.blocks.len(), 4);
        assert_eq!(cfg.blocks[0].successors, vec![2]);
        assert_eq!(cfg.blocks[1].successors, vec![3, 4]);
        assert_eq!(cfg.blocks[2].successors, vec![2]);

        // %2 有两个前驱：%1 和 %3（%3 的边是回边）
        let mut preds = cfg.predecessors[&2].clone();
        preds.sort_unstable();
        assert_eq!(preds, vec![1, 3]);

        // 回边：%3 → %2
        assert_eq!(cfg.back_edges(), vec![(3, 2)]);
        assert_eq!(cfg.loop_headers(), vec![2]);

        // 循环体：%3 在循环内，%4 不在
        assert!(cfg.in_loop(3));
        assert!(!cfg.in_loop(4));
        assert!(cfg.in_loop(2), "循环头自身也算在循环内");
    }

    #[test]
    fn block_of_instruction_finds_owner() {
        let m = module_with(vec![
            Instruction::new(op::LABEL, vec![1]),
            Instruction::new(op::BRANCH, vec![2]),
            Instruction::new(op::LABEL, vec![2]),
            Instruction::new(op::RETURN, vec![]),
        ]);
        let cfg = m.cfg();
        assert_eq!(m.block_of_instruction(&cfg, 1), Some(1));
        assert_eq!(m.block_of_instruction(&cfg, 3), Some(2));
    }
}
