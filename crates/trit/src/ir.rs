//! 通用 SIMT IR：显式 block/thread 映射、循环、全局 load/store、整数/浮点
//! 表达式，lowering 成一个 PTX entry。
//!
//! 这一层刻意不做 tile/layout inference：调用方决定 `blockIdx` / `threadIdx`
//! 怎么映射到输出。因此它已经能生成任意 pointwise / reduction kernel，
//! 不再是某个 op 手写一份 PTX；conv/gemm 的 shared tile 可以在此之上继续加
//! `Barrier` / shared buffer，而不需要新的字符串拼接器。
//!
//! 约束：
//! - 参数全是 `u64` buffer 指针；
//! - 支持 U32/I32/F32 标量、全局/共享内存、显式 `v4` load/store、
//!   shared `v2` load、`and` / `popc` / `max` / 比较；
//! - shared 只支持静态字节数组和 `bar.sync`，没有 swizzle / 动态分配；
//! - 没有原子操作、函数调用；这些是下一层。

use gpulib_core::{Error, Result};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U32,
    I32,
    F32,
    U64,
    Bool,
}

#[derive(Clone, Debug)]
pub enum Expr {
    U32(u32),
    I32(i32),
    F32(f32),
    Var(String),
    Param(usize),
    BlockX,
    BlockY,
    BlockZ,
    ThreadX,
    ThreadY,
    ThreadZ,
    Load {
        base: Box<Expr>,
        index: Box<Expr>,
        dtype: DType,
    },
    SharedLoad {
        name: String,
        index: Box<Expr>,
        dtype: DType,
    },
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Rem(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Shr(Box<Expr>, Box<Expr>),
    Shl(Box<Expr>, Box<Expr>),
    Popc(Box<Expr>),
    BfeS32(Box<Expr>, Box<Expr>, u32),
    I32ToF32(Box<Expr>),
    ShflDown(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Lt(Box<Expr>, Box<Expr>),
    Ge(Box<Expr>, Box<Expr>),
    Eq(Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn u32(v: u32) -> Self {
        Expr::U32(v)
    }
    pub fn i32(v: i32) -> Self {
        Expr::I32(v)
    }
    pub fn f32(v: f32) -> Self {
        Expr::F32(v)
    }
    pub fn var(name: &str) -> Self {
        Expr::Var(name.to_string())
    }
    pub fn param(i: usize) -> Self {
        Expr::Param(i)
    }
    pub fn block_x() -> Self {
        Expr::BlockX
    }
    pub fn block_y() -> Self {
        Expr::BlockY
    }
    pub fn block_z() -> Self {
        Expr::BlockZ
    }
    pub fn thread_x() -> Self {
        Expr::ThreadX
    }
    pub fn thread_y() -> Self {
        Expr::ThreadY
    }
    pub fn load(base: Expr, index: Expr, dtype: DType) -> Self {
        Expr::Load {
            base: Box::new(base),
            index: Box::new(index),
            dtype,
        }
    }
    pub fn shared_load(name: &str, index: Expr, dtype: DType) -> Self {
        Expr::SharedLoad {
            name: name.to_string(),
            index: Box::new(index),
            dtype,
        }
    }
    pub fn add(self, rhs: Expr) -> Self {
        Expr::Add(Box::new(self), Box::new(rhs))
    }
    pub fn sub(self, rhs: Expr) -> Self {
        Expr::Sub(Box::new(self), Box::new(rhs))
    }
    pub fn mul(self, rhs: Expr) -> Self {
        Expr::Mul(Box::new(self), Box::new(rhs))
    }
    pub fn div(self, rhs: Expr) -> Self {
        Expr::Div(Box::new(self), Box::new(rhs))
    }
    pub fn rem(self, rhs: Expr) -> Self {
        Expr::Rem(Box::new(self), Box::new(rhs))
    }
    pub fn and(self, rhs: Expr) -> Self {
        Expr::And(Box::new(self), Box::new(rhs))
    }
    pub fn shr(self, rhs: Expr) -> Self {
        Expr::Shr(Box::new(self), Box::new(rhs))
    }
    pub fn shl(self, rhs: Expr) -> Self {
        Expr::Shl(Box::new(self), Box::new(rhs))
    }
    pub fn popc(self) -> Self {
        Expr::Popc(Box::new(self))
    }
    pub fn to_f32(self) -> Self {
        Expr::I32ToF32(Box::new(self))
    }
    pub fn shfl_down(self, delta: Expr) -> Self {
        Expr::ShflDown(Box::new(self), Box::new(delta))
    }
    pub fn bfe_s32(self, offset: Expr, bits: u32) -> Self {
        Expr::BfeS32(Box::new(self), Box::new(offset), bits)
    }
    pub fn max(self, rhs: Expr) -> Self {
        Expr::Max(Box::new(self), Box::new(rhs))
    }
    pub fn lt(self, rhs: Expr) -> Self {
        Expr::Lt(Box::new(self), Box::new(rhs))
    }
    pub fn ge(self, rhs: Expr) -> Self {
        Expr::Ge(Box::new(self), Box::new(rhs))
    }
    pub fn eq(self, rhs: Expr) -> Self {
        Expr::Eq(Box::new(self), Box::new(rhs))
    }
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Var {
        name: String,
        dtype: DType,
        init: Expr,
    },
    Let {
        name: String,
        value: Expr,
    },
    Assign {
        name: String,
        value: Expr,
    },
    Store {
        base: Expr,
        index: Expr,
        value: Expr,
        dtype: DType,
    },
    Shared {
        name: String,
        bytes: usize,
    },
    SharedStore {
        name: String,
        index: Expr,
        value: Expr,
        dtype: DType,
    },
    VecLoad {
        names: [String; 4],
        base: Expr,
        index: Expr,
        dtype: DType,
    },
    VecStore {
        base: Expr,
        index: Expr,
        values: [Expr; 4],
        dtype: DType,
    },
    SharedVecLoad {
        name: String,
        index: Expr,
        names: [String; 4],
        dtype: DType,
    },
    SharedVecLoad2 {
        name: String,
        index: Expr,
        names: [String; 2],
        dtype: DType,
    },
    SharedVecStore {
        name: String,
        index: Expr,
        values: [Expr; 4],
        dtype: DType,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        body: Vec<Stmt>,
    },
    ForStep {
        var: String,
        start: Expr,
        end: Expr,
        step: Expr,
        body: Vec<Stmt>,
    },
    If {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Barrier,
}

impl Stmt {
    pub fn var(name: &str, dtype: DType, init: Expr) -> Self {
        Stmt::Var {
            name: name.to_string(),
            dtype,
            init,
        }
    }
    pub fn let_(name: &str, value: Expr) -> Self {
        Stmt::Let {
            name: name.to_string(),
            value,
        }
    }
    pub fn assign(name: &str, value: Expr) -> Self {
        Stmt::Assign {
            name: name.to_string(),
            value,
        }
    }
    pub fn store(base: Expr, index: Expr, value: Expr, dtype: DType) -> Self {
        Stmt::Store {
            base,
            index,
            value,
            dtype,
        }
    }
    pub fn shared(name: &str, bytes: usize) -> Self {
        Stmt::Shared {
            name: name.to_string(),
            bytes,
        }
    }
    pub fn shared_store(name: &str, index: Expr, value: Expr, dtype: DType) -> Self {
        Stmt::SharedStore {
            name: name.to_string(),
            index,
            value,
            dtype,
        }
    }
    /// 一次 128-bit 全局 load，结果写进 `prefix0..prefix3` 四个变量。
    /// `index` 是元素下标，必须 4 对齐。
    pub fn vec_load4(prefix: &str, base: Expr, index: Expr, dtype: DType) -> Self {
        Stmt::VecLoad {
            names: std::array::from_fn(|i| format!("{prefix}{i}")),
            base,
            index,
            dtype,
        }
    }
    /// 一次 128-bit 全局 store，`values` 必须同 dtype。
    pub fn vec_store4(base: Expr, index: Expr, values: [Expr; 4], dtype: DType) -> Self {
        Stmt::VecStore {
            base,
            index,
            values,
            dtype,
        }
    }
    pub fn shared_vec_load4(prefix: &str, name: &str, index: Expr, dtype: DType) -> Self {
        Stmt::SharedVecLoad {
            name: name.to_string(),
            index,
            names: std::array::from_fn(|i| format!("{prefix}{i}")),
            dtype,
        }
    }
    /// 一次 64-bit shared load，结果写进 `prefix0..prefix1`；`index` 必须 2 对齐。
    pub fn shared_vec_load2(prefix: &str, name: &str, index: Expr, dtype: DType) -> Self {
        Stmt::SharedVecLoad2 {
            name: name.to_string(),
            index,
            names: std::array::from_fn(|i| format!("{prefix}{i}")),
            dtype,
        }
    }
    pub fn shared_vec_store4(name: &str, index: Expr, values: [Expr; 4], dtype: DType) -> Self {
        Stmt::SharedVecStore {
            name: name.to_string(),
            index,
            values,
            dtype,
        }
    }
    pub fn for_(var: &str, start: Expr, end: Expr, body: Vec<Stmt>) -> Self {
        Stmt::For {
            var: var.to_string(),
            start,
            end,
            body,
        }
    }
    pub fn for_step(var: &str, start: Expr, end: Expr, step: Expr, body: Vec<Stmt>) -> Self {
        Stmt::ForStep {
            var: var.to_string(),
            start,
            end,
            step,
            body,
        }
    }
    pub fn if_(cond: Expr, body: Vec<Stmt>) -> Self {
        Stmt::If { cond, body }
    }
}

#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    pub workgroup: [u32; 3],
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
}

impl Kernel {
    pub fn new(name: &str, params: &[&str], workgroup: [u32; 3]) -> Self {
        Self {
            name: name.to_string(),
            workgroup,
            params: params.iter().map(|s| s.to_string()).collect(),
            body: Vec::new(),
        }
    }

    pub fn to_ptx(&self) -> Result<String> {
        if !valid_ident(&self.name) {
            return Err(Error::Invalid(format!(
                "PTX entry 名非法：{}（只允许字母/数字/下划线）",
                self.name
            )));
        }
        if self.params.len() > 64 {
            return Err(Error::Invalid("IR 参数超过 64 个".into()));
        }
        let shared = collect_shared(&self.body)?;
        let mut em = Emitter::new(self.params.len(), shared);
        em.emit_prologue();
        for stmt in &self.body {
            em.emit_stmt(stmt)?;
        }
        em.check_capacity()?;
        Ok(em.finish_header(&self.name))
    }
}

fn valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn collect_shared(stmts: &[Stmt]) -> Result<HashMap<String, usize>> {
    fn walk(stmts: &[Stmt], out: &mut HashMap<String, usize>) -> Result<()> {
        for stmt in stmts {
            match stmt {
                Stmt::Shared { name, bytes } => {
                    if !valid_ident(name) {
                        return Err(Error::Invalid(format!(
                            "shared 名非法：{name}（只允许字母/数字/下划线）"
                        )));
                    }
                    if *bytes == 0 || bytes % 4 != 0 {
                        return Err(Error::Invalid(format!(
                            "shared {name} 的字节数必须是 4 的正倍数：{bytes}"
                        )));
                    }
                    if out.insert(name.clone(), *bytes).is_some() {
                        return Err(Error::Invalid(format!("shared 重复声明：{name}")));
                    }
                }
                Stmt::For { body, .. } | Stmt::ForStep { body, .. } | Stmt::If { body, .. } => {
                    walk(body, out)?
                }
                _ => {}
            }
        }
        Ok(())
    }

    let mut out = HashMap::new();
    walk(stmts, &mut out)?;
    Ok(out)
}

#[derive(Clone, Debug)]
struct Val {
    dtype: DType,
    reg: String,
}

struct Emitter {
    params: usize,
    env: HashMap<String, Val>,
    body: String,
    shared: HashMap<String, usize>,
    shared_decls: String,
    next_r: usize,
    next_s: usize,
    next_f: usize,
    next_rd: usize,
    next_p: usize,
    next_label: usize,
}

impl Emitter {
    fn new(params: usize, shared: HashMap<String, usize>) -> Self {
        let mut shared_decls = String::new();
        for (name, bytes) in &shared {
            shared_decls.push_str(&format!("    .shared .align 16 .b8 {name}[{bytes}];\n"));
        }
        Self {
            params,
            env: HashMap::new(),
            body: String::new(),
            shared,
            shared_decls,
            next_r: 0,
            next_s: 0,
            next_f: 0,
            next_rd: 0,
            next_p: 0,
            next_label: 0,
        }
    }

    fn new_r(&mut self) -> String {
        self.next_r += 1;
        format!("%r{}", self.next_r)
    }
    fn new_s(&mut self) -> String {
        self.next_s += 1;
        format!("%s{}", self.next_s)
    }
    fn new_f(&mut self) -> String {
        self.next_f += 1;
        format!("%f{}", self.next_f)
    }
    fn new_rd(&mut self) -> String {
        self.next_rd += 1;
        format!("%rd{}", self.next_rd)
    }
    fn new_p(&mut self) -> String {
        self.next_p += 1;
        format!("%p{}", self.next_p)
    }
    fn new_label(&mut self) -> usize {
        self.next_label += 1;
        self.next_label
    }

    fn shared_addr(&mut self, name: &str, index: &Val) -> Result<String> {
        if !self.shared.contains_key(name) {
            return Err(Error::Invalid(format!("未声明 shared：{name}")));
        }
        let off = self.new_rd();
        let addr = self.new_rd();
        self.line(format!("    mul.wide.u32 {off}, {}, 4;", index.reg));
        self.line(format!("    mov.u64 {addr}, {name};"));
        self.line(format!("    add.u64 {addr}, {addr}, {off};"));
        Ok(addr)
    }

    fn global_addr(&mut self, base: &Val, index: &Val) -> String {
        let addr = self.new_rd();
        self.line(format!("    mul.wide.u32 {addr}, {}, 4;", index.reg));
        self.line(format!("    add.u64 {addr}, {}, {addr};", base.reg));
        addr
    }

    fn check_capacity(&self) -> Result<()> {
        if self.next_r > 512 || self.next_s > 512 || self.next_f > 512 || self.next_rd > 512 {
            return Err(Error::Invalid(
                "IR 生成的虚拟寄存器超过 512，拒绝生成非法 PTX".into(),
            ));
        }
        if self.next_p > 64 {
            return Err(Error::Invalid(
                "IR 生成的 predicate 超过 64，拒绝生成非法 PTX".into(),
            ));
        }
        Ok(())
    }

    fn line(&mut self, s: impl AsRef<str>) {
        self.body.push_str(s.as_ref());
        self.body.push('\n');
    }

    fn emit_prologue(&mut self) {
        for i in 0..self.params {
            let rd = self.new_rd();
            self.line(format!("    ld.param.u64 {rd}, [p{i}];"));
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::Var { name, dtype, init } => {
                let v = self.emit_expr(init)?;
                if v.dtype != *dtype {
                    return Err(self.type_err("Var", *dtype, v.dtype));
                }
                let reg = self.new_reg(*dtype);
                self.line(format!("    mov.{} {reg}, {};", mov_suffix(*dtype)?, v.reg));
                self.env.insert(name.clone(), Val { dtype: *dtype, reg });
            }
            Stmt::Let { name, value } => {
                let v = self.emit_expr(value)?;
                self.env.insert(name.clone(), v);
            }
            Stmt::Assign { name, value } => {
                let v = self.emit_expr(value)?;
                let target = self
                    .env
                    .get(name)
                    .cloned()
                    .ok_or_else(|| Error::Invalid(format!("Assign 未定义变量：{name}")))?;
                if target.dtype != v.dtype {
                    return Err(self.type_err("Assign", target.dtype, v.dtype));
                }
                self.line(format!(
                    "    mov.{} {}, {};",
                    mov_suffix(target.dtype)?,
                    target.reg,
                    v.reg
                ));
            }
            Stmt::Store {
                base,
                index,
                value,
                dtype,
            } => {
                let base = self.expect(base, DType::U64)?;
                let index = self.expect(index, DType::U32)?;
                let value = self.expect(value, *dtype)?;
                let addr = self.new_rd();
                self.line(format!("    mul.wide.u32 {addr}, {}, 4;", index.reg));
                self.line(format!("    add.u64 {addr}, {}, {addr};", base.reg));
                self.line(format!(
                    "    st.global.{} [{}], {};",
                    st_suffix(*dtype)?,
                    addr,
                    value.reg
                ));
            }
            Stmt::Shared { .. } => {
                // 声明在 entry 头部统一生成；这里只做占位。
            }
            Stmt::SharedStore {
                name,
                index,
                value,
                dtype,
            } => {
                let index = self.expect(index, DType::U32)?;
                let value = self.expect(value, *dtype)?;
                let addr = self.shared_addr(name, &index)?;
                self.line(format!(
                    "    st.shared.{} [{}], {};",
                    st_suffix(*dtype)?,
                    addr,
                    value.reg
                ));
            }
            Stmt::VecLoad {
                names,
                base,
                index,
                dtype,
            } => {
                let base = self.expect(base, DType::U64)?;
                let index = self.expect(index, DType::U32)?;
                let addr = self.global_addr(&base, &index);
                let mut regs = Vec::with_capacity(4);
                for name in names {
                    let reg = self.new_reg(*dtype);
                    self.env.insert(
                        name.clone(),
                        Val {
                            dtype: *dtype,
                            reg: reg.clone(),
                        },
                    );
                    regs.push(reg);
                }
                self.line(format!(
                    "    ld.global.{} {{{}}}, [{}];",
                    vec_suffix(*dtype)?,
                    regs.join(", "),
                    addr
                ));
            }
            Stmt::VecStore {
                base,
                index,
                values,
                dtype,
            } => {
                let base = self.expect(base, DType::U64)?;
                let index = self.expect(index, DType::U32)?;
                let addr = self.global_addr(&base, &index);
                let mut regs = Vec::with_capacity(4);
                for value in values {
                    regs.push(self.expect(value, *dtype)?.reg);
                }
                self.line(format!(
                    "    st.global.{} [{}], {{{}}};",
                    vec_suffix(*dtype)?,
                    addr,
                    regs.join(", ")
                ));
            }
            Stmt::SharedVecLoad {
                name,
                index,
                names,
                dtype,
            } => {
                let index = self.expect(index, DType::U32)?;
                let addr = self.shared_addr(name, &index)?;
                let mut regs = Vec::with_capacity(4);
                for name in names {
                    let reg = self.new_reg(*dtype);
                    self.env.insert(
                        name.clone(),
                        Val {
                            dtype: *dtype,
                            reg: reg.clone(),
                        },
                    );
                    regs.push(reg);
                }
                self.line(format!(
                    "    ld.shared.{} {{{}}}, [{}];",
                    vec_suffix(*dtype)?,
                    regs.join(", "),
                    addr
                ));
            }
            Stmt::SharedVecLoad2 {
                name,
                index,
                names,
                dtype,
            } => {
                let index = self.expect(index, DType::U32)?;
                let addr = self.shared_addr(name, &index)?;
                let mut regs = Vec::with_capacity(2);
                for name in names {
                    let reg = self.new_reg(*dtype);
                    self.env.insert(
                        name.clone(),
                        Val {
                            dtype: *dtype,
                            reg: reg.clone(),
                        },
                    );
                    regs.push(reg);
                }
                self.line(format!(
                    "    ld.shared.{} {{{}}}, [{}];",
                    vec_suffix2(*dtype)?,
                    regs.join(", "),
                    addr
                ));
            }
            Stmt::SharedVecStore {
                name,
                index,
                values,
                dtype,
            } => {
                let index = self.expect(index, DType::U32)?;
                let addr = self.shared_addr(name, &index)?;
                let mut regs = Vec::with_capacity(4);
                for value in values {
                    regs.push(self.expect(value, *dtype)?.reg);
                }
                self.line(format!(
                    "    st.shared.{} [{}], {{{}}};",
                    vec_suffix(*dtype)?,
                    addr,
                    regs.join(", ")
                ));
            }
            Stmt::For {
                var,
                start,
                end,
                body,
            } => {
                let start = self.expect(start, DType::U32)?;
                let end = self.expect(end, DType::U32)?;
                let loop_reg = self.new_r();
                let head = self.new_label();
                let done = self.new_label();
                self.line(format!("    mov.u32 {loop_reg}, {};", start.reg));
                self.line(format!("L{head}:"));
                let pred = self.new_p();
                self.line(format!("    setp.ge.u32 {pred}, {loop_reg}, {};", end.reg));
                self.line(format!("    @{pred} bra L{done};"));
                self.env.insert(
                    var.clone(),
                    Val {
                        dtype: DType::U32,
                        reg: loop_reg.clone(),
                    },
                );
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.line(format!("    add.u32 {loop_reg}, {loop_reg}, 1;"));
                self.line(format!("    bra L{head};"));
                self.line(format!("L{done}:"));
            }
            Stmt::ForStep {
                var,
                start,
                end,
                step,
                body,
            } => {
                let start = self.expect(start, DType::U32)?;
                let end = self.expect(end, DType::U32)?;
                let step = self.expect(step, DType::U32)?;
                let loop_reg = self.new_r();
                let head = self.new_label();
                let done = self.new_label();
                self.line(format!("    mov.u32 {loop_reg}, {};", start.reg));
                self.line(format!("L{head}:"));
                let pred = self.new_p();
                self.line(format!("    setp.ge.u32 {pred}, {loop_reg}, {};", end.reg));
                self.line(format!("    @{pred} bra L{done};"));
                self.env.insert(
                    var.clone(),
                    Val {
                        dtype: DType::U32,
                        reg: loop_reg.clone(),
                    },
                );
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.line(format!("    add.u32 {loop_reg}, {loop_reg}, {};", step.reg));
                self.line(format!("    bra L{head};"));
                self.line(format!("L{done}:"));
            }
            Stmt::If { cond, body } => {
                let pred = self.expect(cond, DType::Bool)?;
                let end = self.new_label();
                self.line(format!("    @!{} bra L{end};", pred.reg));
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.line(format!("L{end}:"));
            }
            Stmt::Barrier => self.line("    bar.sync 0;"),
        }
        Ok(())
    }

    fn expect(&mut self, e: &Expr, want: DType) -> Result<Val> {
        let v = self.emit_expr(e)?;
        if v.dtype != want {
            return Err(self.type_err("表达式", want, v.dtype));
        }
        Ok(v)
    }

    fn emit_expr(&mut self, e: &Expr) -> Result<Val> {
        match e {
            Expr::U32(v) => {
                let reg = self.new_r();
                self.line(format!("    mov.u32 {reg}, {v};"));
                Ok(Val {
                    dtype: DType::U32,
                    reg,
                })
            }
            Expr::I32(v) => {
                let reg = self.new_s();
                self.line(format!("    mov.s32 {reg}, {v};"));
                Ok(Val {
                    dtype: DType::I32,
                    reg,
                })
            }
            Expr::F32(v) => {
                let reg = self.new_f();
                self.line(format!("    mov.f32 {reg}, 0f{:08X};", v.to_bits()));
                Ok(Val {
                    dtype: DType::F32,
                    reg,
                })
            }
            Expr::Var(name) => self
                .env
                .get(name)
                .cloned()
                .ok_or_else(|| Error::Invalid(format!("未定义变量：{name}"))),
            Expr::Param(i) => {
                if *i >= self.params {
                    return Err(Error::Invalid(format!(
                        "Param({i}) 超出参数数量 {}",
                        self.params
                    )));
                }
                Ok(Val {
                    dtype: DType::U64,
                    reg: format!("%rd{}", i + 1),
                })
            }
            Expr::BlockX
            | Expr::BlockY
            | Expr::BlockZ
            | Expr::ThreadX
            | Expr::ThreadY
            | Expr::ThreadZ => {
                let builtin = match e {
                    Expr::BlockX => "%ctaid.x",
                    Expr::BlockY => "%ctaid.y",
                    Expr::BlockZ => "%ctaid.z",
                    Expr::ThreadX => "%tid.x",
                    Expr::ThreadY => "%tid.y",
                    _ => "%tid.z",
                };
                let reg = self.new_r();
                self.line(format!("    mov.u32 {reg}, {builtin};"));
                Ok(Val {
                    dtype: DType::U32,
                    reg,
                })
            }
            Expr::Load { base, index, dtype } => {
                let base = self.expect(base, DType::U64)?;
                let index = self.expect(index, DType::U32)?;
                let addr = self.new_rd();
                self.line(format!("    mul.wide.u32 {addr}, {}, 4;", index.reg));
                self.line(format!("    add.u64 {addr}, {}, {addr};", base.reg));
                let out = self.new_reg(*dtype);
                self.line(format!(
                    "    ld.global.{} {out}, [{}];",
                    ld_suffix(*dtype)?,
                    addr
                ));
                Ok(Val {
                    dtype: *dtype,
                    reg: out,
                })
            }
            Expr::SharedLoad { name, index, dtype } => {
                let index = self.expect(index, DType::U32)?;
                let addr = self.shared_addr(name, &index)?;
                let out = self.new_reg(*dtype);
                self.line(format!(
                    "    ld.shared.{} {out}, [{}];",
                    ld_suffix(*dtype)?,
                    addr
                ));
                Ok(Val {
                    dtype: *dtype,
                    reg: out,
                })
            }
            Expr::Add(a, b) => self.binop(a, b, "add"),
            Expr::Sub(a, b) => self.binop(a, b, "sub"),
            Expr::Mul(a, b) => self.binop(a, b, "mul"),
            Expr::Div(a, b) => self.binop(a, b, "div"),
            Expr::Rem(a, b) => self.binop(a, b, "rem"),
            Expr::And(a, b) => {
                let a = self.expect(a, DType::U32)?;
                let b = self.expect(b, DType::U32)?;
                let out = self.new_r();
                self.line(format!("    and.b32 {out}, {}, {};", a.reg, b.reg));
                Ok(Val {
                    dtype: DType::U32,
                    reg: out,
                })
            }
            Expr::Shr(a, b) => {
                let a = self.expect(a, DType::U32)?;
                let b = self.expect(b, DType::U32)?;
                let out = self.new_r();
                self.line(format!("    shr.u32 {out}, {}, {};", a.reg, b.reg));
                Ok(Val {
                    dtype: DType::U32,
                    reg: out,
                })
            }
            Expr::Shl(a, b) => {
                let a = self.expect(a, DType::U32)?;
                let b = self.expect(b, DType::U32)?;
                let out = self.new_r();
                self.line(format!("    shl.b32 {out}, {}, {};", a.reg, b.reg));
                Ok(Val {
                    dtype: DType::U32,
                    reg: out,
                })
            }
            Expr::Popc(a) => {
                let a = self.expect(a, DType::U32)?;
                let out = self.new_s();
                self.line(format!("    popc.b32 {out}, {};", a.reg));
                Ok(Val {
                    dtype: DType::I32,
                    reg: out,
                })
            }
            Expr::BfeS32(value, offset, bits) => {
                let value = self.expect(value, DType::U32)?;
                let offset = self.expect(offset, DType::U32)?;
                if *bits == 0 || *bits > 32 {
                    return Err(Error::Invalid(format!("bfe 位宽非法：{bits}")));
                }
                let out = self.new_s();
                self.line(format!(
                    "    bfe.s32 {out}, {}, {}, {bits};",
                    value.reg, offset.reg
                ));
                Ok(Val {
                    dtype: DType::I32,
                    reg: out,
                })
            }
            Expr::I32ToF32(a) => {
                let a = self.expect(a, DType::I32)?;
                let out = self.new_f();
                self.line(format!("    cvt.rn.f32.s32 {out}, {};", a.reg));
                Ok(Val {
                    dtype: DType::F32,
                    reg: out,
                })
            }
            Expr::ShflDown(value, delta) => {
                let value = self.emit_expr(value)?;
                let delta = self.expect(delta, DType::U32)?;
                if !matches!(value.dtype, DType::I32 | DType::U32) {
                    return Err(Error::Invalid(format!(
                        "shfl.down 只支持 I32/U32，收到 {:?}",
                        value.dtype
                    )));
                }
                let out = self.new_reg(value.dtype);
                self.line(format!(
                    "    shfl.sync.down.b32 {out}, {}, {}, 0x1f, 0xffffffff;",
                    value.reg, delta.reg
                ));
                Ok(Val {
                    dtype: value.dtype,
                    reg: out,
                })
            }
            Expr::Max(a, b) => {
                let a = self.expect(a, DType::F32)?;
                let b = self.expect(b, DType::F32)?;
                let out = self.new_f();
                self.line(format!("    max.f32 {out}, {}, {};", a.reg, b.reg));
                Ok(Val {
                    dtype: DType::F32,
                    reg: out,
                })
            }
            Expr::Lt(a, b) => self.cmp(a, b, "lt"),
            Expr::Ge(a, b) => self.cmp(a, b, "ge"),
            Expr::Eq(a, b) => self.cmp(a, b, "eq"),
        }
    }

    fn binop(&mut self, a: &Expr, b: &Expr, op: &str) -> Result<Val> {
        let a = self.emit_expr(a)?;
        let b = self.emit_expr(b)?;
        if a.dtype != b.dtype {
            return Err(self.type_err(op, a.dtype, b.dtype));
        }
        let suffix = match a.dtype {
            DType::F32 => "f32",
            DType::I32 => "s32",
            DType::U32 => "u32",
            _ => return Err(Error::Invalid(format!("{op} 不支持类型 {:?}", a.dtype))),
        };
        let out = self.new_reg(a.dtype);
        let instruction = if op == "mul" && a.dtype != DType::F32 {
            format!("mul.lo.{suffix}")
        } else {
            format!("{op}.{suffix}")
        };
        self.line(format!("    {instruction} {out}, {}, {};", a.reg, b.reg));
        Ok(Val {
            dtype: a.dtype,
            reg: out,
        })
    }

    fn cmp(&mut self, a: &Expr, b: &Expr, op: &str) -> Result<Val> {
        let a = self.emit_expr(a)?;
        let b = self.emit_expr(b)?;
        if a.dtype != b.dtype {
            return Err(self.type_err("cmp", a.dtype, b.dtype));
        }
        let suffix = match a.dtype {
            DType::F32 => "f32",
            DType::I32 => "s32",
            DType::U32 => "u32",
            _ => return Err(Error::Invalid(format!("cmp 不支持类型 {:?}", a.dtype))),
        };
        let out = self.new_p();
        self.line(format!(
            "    setp.{op}.{suffix} {out}, {}, {};",
            a.reg, b.reg
        ));
        Ok(Val {
            dtype: DType::Bool,
            reg: out,
        })
    }

    fn new_reg(&mut self, dtype: DType) -> String {
        match dtype {
            DType::U32 => self.new_r(),
            DType::I32 => self.new_s(),
            DType::F32 => self.new_f(),
            DType::U64 => self.new_rd(),
            DType::Bool => self.new_p(),
        }
    }

    fn type_err(&self, what: &str, want: DType, got: DType) -> Error {
        Error::Invalid(format!("{what} 类型不匹配：期望 {want:?}，实际 {got:?}"))
    }

    fn finish_header(&self, name: &str) -> String {
        let mut params = String::new();
        for i in 0..self.params {
            params.push_str(&format!("    .param .u64 p{i},\n"));
        }
        if params.ends_with(",\n") {
            params.truncate(params.len() - 2);
            params.push('\n');
        }
        format!(
            ".version 8.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry {name}(\n{params})\n\
{{\n\
    .reg .pred %p<64>;\n\
    .reg .u32 %r<512>;\n\
    .reg .s32 %s<512>;\n\
    .reg .u64 %rd<512>;\n\
    .reg .f32 %f<512>;\n\
{}    {}ret;\n}}\n",
            self.shared_decls, self.body
        )
    }
}

fn mov_suffix(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::U32 => Ok("u32"),
        DType::I32 => Ok("s32"),
        DType::F32 => Ok("f32"),
        DType::U64 => Ok("u64"),
        DType::Bool => Err(Error::Invalid("Bool 不能 mov 到普通寄存器".into())),
    }
}

fn ld_suffix(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::U32 => Ok("u32"),
        DType::I32 => Ok("s32"),
        DType::F32 => Ok("f32"),
        _ => Err(Error::Invalid(format!("Load 不支持类型 {dtype:?}"))),
    }
}

fn st_suffix(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::U32 => Ok("u32"),
        // 与现有 GEMM 一致：32 位有符号累加器按 u32 存，位宽相同。
        DType::I32 => Ok("u32"),
        DType::F32 => Ok("f32"),
        _ => Err(Error::Invalid(format!("Store 不支持类型 {dtype:?}"))),
    }
}

fn vec_suffix(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::U32 => Ok("v4.u32"),
        DType::I32 => Ok("v4.u32"),
        DType::F32 => Ok("v4.f32"),
        _ => Err(Error::Invalid(format!("vector load/store 不支持类型 {dtype:?}"))),
    }
}

fn vec_suffix2(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::U32 => Ok("v2.u32"),
        DType::I32 => Ok("v2.u32"),
        DType::F32 => Ok("v2.f32"),
        _ => Err(Error::Invalid(format!("vector load2 不支持类型 {dtype:?}"))),
    }
}
