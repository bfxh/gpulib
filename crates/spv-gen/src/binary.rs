//! 自己的 SPIR-V 读写层：解析 / 序列化 / 指令级改写。
//!
//! 为什么不用 naga：`naga` 的 `spv-in` 对含 subgroup 算术的 module 不是幂等的
//! ——实测每往返一次 `globals` +1、`functions` +3，SPIR-V 从 918 字线性涨到
//! 1468 字。做 Layer 需要反复处理 shader，这条路走不通。
//!
//! 本模块只做**结构级**处理（包头 + 指令流），不做语义分析（SSA、类型推导）。
//! 代价是改写能力有限，收益是：`parse` → `to_bytes` 字节级幂等，长度不变。
//!
//! ```text
//! ┌─────────┬──────────────┬──────────────┬─────┐
//! │ header  │ instruction  │ instruction  │ ... │
//! │ 5 words │ wc<<16|op    │ wc<<16|op    │     │
//! └─────────┴──────────────┴──────────────┴─────┘
//! ```

/// SPIR-V 包头（5 个 word）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub magic: u32,
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub schema: u32,
}

impl Default for Header {
    fn default() -> Self {
        Self {
            magic: 0x0723_0203, // SPIR-V 魔数
            version: 0x0001_0000, // 1.0
            generator: 0,
            bound: 0,
            schema: 0,
        }
    }
}

/// 一条指令：opcode + 操作数（不含首字里的 word count）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    pub opcode: u16,
    pub operands: Vec<u32>,
}

impl Instruction {
    pub fn new(opcode: u16, operands: Vec<u32>) -> Self {
        Self { opcode, operands }
    }

    /// 这条指令占几个 word（含首字）。
    pub fn word_count(&self) -> usize {
        1 + self.operands.len()
    }
}

/// 结构化后的 module。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawModule {
    pub header: Header,
    pub instructions: Vec<Instruction>,
}

impl RawModule {
    /// 从字节流解析。失败时给出可定位的错误信息。
    pub fn parse(bytes: &[u8]) -> Result<RawModule, String> {
        if bytes.len() % 4 != 0 {
            return Err(format!("SPIR-V 长度不是 4 的倍数：{}", bytes.len()));
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words.len() < 5 {
            return Err(format!("SPIR-V 头不足 5 个字：{}", words.len()));
        }
        if words[0] != 0x0723_0203 {
            return Err(format!("SPIR-V 魔数不正确：{:#010x}", words[0]));
        }

        let header = Header {
            magic: words[0],
            version: words[1],
            generator: words[2],
            bound: words[3],
            schema: words[4],
        };

        let mut instructions = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let first = words[i];
            let wc = (first >> 16) as usize;
            let opcode = (first & 0xFFFF) as u16;
            if wc == 0 {
                return Err(format!("偏移 {i}：指令 word count 为 0"));
            }
            if i + wc > words.len() {
                return Err(format!(
                    "偏移 {i}：指令越界（需要 {wc} 字，只剩 {}）",
                    words.len() - i
                ));
            }
            instructions.push(Instruction {
                opcode,
                operands: words[i + 1..i + wc].to_vec(),
            });
            i += wc;
        }

        Ok(RawModule {
            header,
            instructions,
        })
    }

    /// 序列化回字节。
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut words = Vec::with_capacity(
            5 + self
                .instructions
                .iter()
                .map(|i| i.word_count())
                .sum::<usize>(),
        );
        words.push(self.header.magic);
        words.push(self.header.version);
        words.push(self.header.generator);
        words.push(self.header.bound);
        words.push(self.header.schema);
        for inst in &self.instructions {
            words.push(((inst.word_count() as u32) << 16) | inst.opcode as u32);
            words.extend_from_slice(&inst.operands);
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// 按 opcode 查找（只读）。
    pub fn find(&self, opcode: u16) -> impl Iterator<Item = (usize, &Instruction)> {
        self.instructions
            .iter()
            .enumerate()
            .filter(move |(_, i)| i.opcode == opcode)
    }

    /// 按 opcode 查找（可改）。
    pub fn find_mut(&mut self, opcode: u16) -> impl Iterator<Item = &mut Instruction> {
        self.instructions
            .iter_mut()
            .filter(move |i| i.opcode == opcode)
    }

    /// 统计某 opcode 出现次数。
    pub fn count(&self, opcode: u16) -> usize {
        self.instructions
            .iter()
            .filter(|i| i.opcode == opcode)
            .count()
    }
}

/// 常用 opcode（SPIR-V 规范第 3 章）。
pub mod op {
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_STRUCT: u16 = 30;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const DECORATE: u16 = 71;
    pub const BIT_COUNT: u16 = 205;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const BITCAST: u16 = 124;
    pub const LOGICAL_OR: u16 = 169;

    // ---- 数据流分析需要的结果位置信息 ----
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const I_ADD: u16 = 128;
    pub const I_SUB: u16 = 130;
    pub const I_MUL: u16 = 132;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const U_MOD: u16 = 137;
    pub const S_MOD: u16 = 139;
    pub const LOGICAL_AND: u16 = 168;
    pub const I_EQUAL: u16 = 170;
    pub const U_LESS_THAN: u16 = 172;
    pub const S_LESS_THAN: u16 = 177;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
}

/// 常用 ExecutionMode。
pub mod mode {
    pub const LOCAL_SIZE: u32 = 17;
}

/// 常用 Decoration。
pub mod decoration {
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const BUILT_IN: u32 = 11;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_write_is_byte_identical() {
        // 构造一个最小 module：header + 一条 MemoryModel + 一条 EntryPoint
        let header = Header::default();
        let insts = vec![
            Instruction::new(op::MEMORY_MODEL, vec![1, 1]),
            Instruction::new(op::ENTRY_POINT, vec![4, 1, 0, 0, 0]),
            Instruction::new(op::EXECUTION_MODE, vec![4, 17, 256, 1, 1]),
        ];
        let m = RawModule {
            header,
            instructions: insts,
        };
        let bytes = m.to_bytes();
        let back = RawModule::parse(&bytes).expect("应能解析");
        assert_eq!(back, m, "parse → to_bytes 应字节级幂等");
        assert_eq!(back.to_bytes(), bytes);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = RawModule {
            header: Header::default(),
            instructions: vec![],
        }
        .to_bytes();
        bytes[0] = 0;
        assert!(RawModule::parse(&bytes).is_err());
    }

    #[test]
    fn rejects_truncated_instruction() {
        let mut bytes = RawModule {
            header: Header::default(),
            instructions: vec![Instruction::new(op::MEMORY_MODEL, vec![1, 1])],
        }
        .to_bytes();
        // 把 word count 改成 5（实际只有 3）
        let wc_word = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let bad = (5u32 << 16) | (wc_word & 0xFFFF);
        bytes[20..24].copy_from_slice(&bad.to_le_bytes());
        assert!(RawModule::parse(&bytes).is_err());
    }
}
