//! 元素级融合 IR 的最小 lowering。
//!
//! 这不是完整 Trit 编译器；它只做一件事：把 `Add/Sub/Mul/Relu` 表达式树
//! lowering 成一个 CUDA PTX kernel，让“多个小 kernel 的链”变成“一次 launch”。
//!
//! 约束：
//! - 只支持 f32；
//! - 每个输入是独立的 storage buffer；
//! - 输出一个 storage buffer，n 通过 uniform buffer 传入（与现有 CUDA 后端一致）；
//! - 默认不做 CSE / tiling；`lower_ptx_cse` / `lower_ptx_q8_cse` 可选做公共子表达式消除。

use crate::ir;
use gpulib_core::{Error, Result};
use std::collections::HashMap;
use std::fmt::Write;

/// 元素级表达式树；`Input(i)` 对应 kernel 的第 i 个 storage buffer。
#[derive(Clone, Debug, PartialEq)]
pub enum ElementwiseExpr {
    Input(usize),
    Const(f32),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Relu(Box<Self>),
}

impl ElementwiseExpr {
    pub fn add(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }

    pub fn sub(a: Self, b: Self) -> Self {
        Self::Sub(Box::new(a), Box::new(b))
    }

    pub fn mul(a: Self, b: Self) -> Self {
        Self::Mul(Box::new(a), Box::new(b))
    }

    pub fn relu(a: Self) -> Self {
        Self::Relu(Box::new(a))
    }

    /// 表达式引用到的输入数量（最大 index + 1）。
    pub fn input_count(&self) -> usize {
        fn walk(e: &ElementwiseExpr, max: &mut usize) {
            match e {
                ElementwiseExpr::Input(i) => *max = (*max).max(i + 1),
                ElementwiseExpr::Const(_) => {}
                ElementwiseExpr::Add(a, b)
                | ElementwiseExpr::Sub(a, b)
                | ElementwiseExpr::Mul(a, b) => {
                    walk(a, max);
                    walk(b, max);
                }
                ElementwiseExpr::Relu(a) => walk(a, max),
            }
        }
        let mut max = 0;
        walk(self, &mut max);
        max
    }

    /// 校验输入 index 是否都在 `inputs` 范围内，并检查表达式非空。
    pub fn validate(&self, inputs: usize) -> Result<()> {
        if inputs == 0 {
            return Err(Error::Invalid("融合表达式至少需要一个输入".into()));
        }
        fn walk(e: &ElementwiseExpr, inputs: usize) -> Result<()> {
            match e {
                ElementwiseExpr::Input(i) if *i < inputs => Ok(()),
                ElementwiseExpr::Input(i) => Err(Error::Invalid(format!(
                    "输入 index {i} 超出范围（inputs={inputs}）"
                ))),
                ElementwiseExpr::Const(_) => Ok(()),
                ElementwiseExpr::Add(a, b)
                | ElementwiseExpr::Sub(a, b)
                | ElementwiseExpr::Mul(a, b) => {
                    walk(a, inputs)?;
                    walk(b, inputs)
                }
                ElementwiseExpr::Relu(a) => walk(a, inputs),
            }
        }
        walk(self, inputs)
    }

    /// lowering 成 CUDA PTX。`entry` 是 PTX 入口名。
    pub fn lower_ptx(&self, entry: &str, inputs: usize) -> Result<String> {
        self.lower_with_output(entry, inputs, Output::F32, false)
    }

    /// 先 lowering 成通用 SIMT IR，再由 `ir::Kernel::to_ptx()` 生成 PTX。
    ///
    /// 和 `lower_ptx` 输出等价，区别是表达式树先变成 `ir::Expr` / `Stmt`，
    /// 不再由 `fusion` 自己拼 PTX。CSE 仍只在手写路径里做。
    pub fn lower_ptx_via_ir(&self, entry: &str, inputs: usize) -> Result<String> {
        self.lower_simt_ir(entry, inputs)?.to_ptx()
    }

    /// 把元素级表达式树 lowering 成通用 SIMT IR kernel。
    pub fn lower_simt_ir(&self, entry: &str, inputs: usize) -> Result<ir::Kernel> {
        self.validate(inputs)?;
        let mut names: Vec<String> = (0..inputs).map(|i| format!("in{i}")).collect();
        names.push("out".to_string());
        names.push("n".to_string());
        let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        let mut k = ir::Kernel::new(entry, &refs, [256, 1, 1]);

        let idx = ir::Expr::block_x()
            .mul(ir::Expr::u32(256))
            .add(ir::Expr::thread_x());
        let n = ir::Expr::load(
            ir::Expr::param(inputs + 1),
            ir::Expr::u32(0),
            ir::DType::U32,
        );
        let value = lower_expr(self, &idx, inputs)?;
        k.body.push(ir::Stmt::if_(
            idx.clone().lt(n),
            vec![ir::Stmt::store(
                ir::Expr::param(inputs),
                idx,
                value,
                ir::DType::F32,
            )],
        ));
        Ok(k)
    }

    /// 和 `lower_ptx` 相同，但对输入和中间子表达式做 CSE。
    pub fn lower_ptx_cse(&self, entry: &str, inputs: usize) -> Result<String> {
        self.lower_with_output(entry, inputs, Output::F32, true)
    }

    /// lowering 成 q8 输出：`q = clamp(round(x / scale) + zero_point, -128, 127)`。
    ///
    /// 输出 buffer 的每个元素是 1 字节（i8），不是 f32；调用方必须按 n 字节分配。
    pub fn lower_ptx_q8(
        &self,
        entry: &str,
        inputs: usize,
        scale: f32,
        zero_point: i32,
    ) -> Result<String> {
        self.lower_q8(entry, inputs, scale, zero_point, false)
    }

    /// 和 `lower_ptx_q8` 相同，但对输入和中间子表达式做 CSE。
    pub fn lower_ptx_q8_cse(
        &self,
        entry: &str,
        inputs: usize,
        scale: f32,
        zero_point: i32,
    ) -> Result<String> {
        self.lower_q8(entry, inputs, scale, zero_point, true)
    }

    fn lower_q8(
        &self,
        entry: &str,
        inputs: usize,
        scale: f32,
        zero_point: i32,
        cse: bool,
    ) -> Result<String> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::Invalid(format!("q8 scale 必须为正有限数：{scale}")));
        }
        if !(-128..=127).contains(&zero_point) {
            return Err(Error::Invalid(format!(
                "q8 zero_point 超出 i8 范围：{zero_point}"
            )));
        }
        self.lower_with_output(entry, inputs, Output::Q8 { scale, zero_point }, cse)
    }

    fn lower_with_output(
        &self,
        entry: &str,
        inputs: usize,
        output: Output,
        cse: bool,
    ) -> Result<String> {
        if !valid_ident(entry) {
            return Err(Error::Invalid(format!(
                "PTX entry 名非法：{entry}（只允许字母/数字/下划线）"
            )));
        }
        self.validate(inputs)?;
        let mut gen = Codegen::new(entry, inputs, cse);
        let result = gen.emit(self)?;
        Ok(gen.finish(&result, output))
    }
}

#[derive(Clone, Copy, Debug)]
enum Output {
    F32,
    Q8 { scale: f32, zero_point: i32 },
}

fn valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn lower_expr(e: &ElementwiseExpr, idx: &ir::Expr, inputs: usize) -> Result<ir::Expr> {
    match e {
        ElementwiseExpr::Input(i) if *i < inputs => Ok(ir::Expr::load(
            ir::Expr::param(*i),
            idx.clone(),
            ir::DType::F32,
        )),
        ElementwiseExpr::Input(i) => Err(Error::Invalid(format!(
            "输入 index {i} 超出范围（inputs={inputs}）"
        ))),
        ElementwiseExpr::Const(v) => Ok(ir::Expr::f32(*v)),
        ElementwiseExpr::Add(a, b) => {
            Ok(lower_expr(a, idx, inputs)?.add(lower_expr(b, idx, inputs)?))
        }
        ElementwiseExpr::Sub(a, b) => {
            Ok(lower_expr(a, idx, inputs)?.sub(lower_expr(b, idx, inputs)?))
        }
        ElementwiseExpr::Mul(a, b) => {
            Ok(lower_expr(a, idx, inputs)?.mul(lower_expr(b, idx, inputs)?))
        }
        ElementwiseExpr::Relu(a) => Ok(lower_expr(a, idx, inputs)?.max(ir::Expr::f32(0.0))),
    }
}

/// 结构 key，用于 CSE；常量按 bit pattern 区分，避免 NaN/±0 的 Eq 问题。
fn expr_key(expr: &ElementwiseExpr) -> String {
    match expr {
        ElementwiseExpr::Input(i) => format!("i{i}"),
        ElementwiseExpr::Const(v) => format!("c{:08x}", v.to_bits()),
        ElementwiseExpr::Add(a, b) => format!("add({},{})", expr_key(a), expr_key(b)),
        ElementwiseExpr::Sub(a, b) => format!("sub({},{})", expr_key(a), expr_key(b)),
        ElementwiseExpr::Mul(a, b) => format!("mul({},{})", expr_key(a), expr_key(b)),
        ElementwiseExpr::Relu(a) => format!("relu({})", expr_key(a)),
    }
}

struct Codegen {
    entry: String,
    inputs: usize,
    body: String,
    next_f: usize,
    cse: bool,
    cache: HashMap<String, String>,
}

impl Codegen {
    fn new(entry: &str, inputs: usize, cse: bool) -> Self {
        Self {
            entry: entry.to_string(),
            inputs,
            body: String::new(),
            next_f: 1,
            cse,
            cache: HashMap::new(),
        }
    }

    fn new_f(&mut self) -> String {
        let name = format!("%f{}", self.next_f);
        self.next_f += 1;
        name
    }

    fn emit(&mut self, expr: &ElementwiseExpr) -> Result<String> {
        let key = if self.cse { Some(expr_key(expr)) } else { None };
        if let Some(k) = &key {
            if let Some(f) = self.cache.get(k) {
                return Ok(f.clone());
            }
        }

        let result = match expr {
            ElementwiseExpr::Input(i) => {
                let f = self.new_f();
                let rd = i + 1; // %rd1..%rdN 是输入指针
                writeln!(
                    self.body,
                    "    add.u64 %rdTmp, %rd{rd}, %rdOff;\n    ld.global.f32 {f}, [%rdTmp];"
                )
                .expect("写入 PTX body");
                Ok(f)
            }
            ElementwiseExpr::Const(v) => {
                let f = self.new_f();
                writeln!(self.body, "    mov.f32 {f}, 0f{:08X};", v.to_bits())
                    .expect("写入 PTX const");
                Ok(f)
            }
            ElementwiseExpr::Add(a, b) => {
                let fa = self.emit(a)?;
                let fb = self.emit(b)?;
                let out = self.new_f();
                writeln!(self.body, "    add.f32 {out}, {fa}, {fb};").expect("写入 add");
                Ok(out)
            }
            ElementwiseExpr::Sub(a, b) => {
                let fa = self.emit(a)?;
                let fb = self.emit(b)?;
                let out = self.new_f();
                writeln!(self.body, "    sub.f32 {out}, {fa}, {fb};").expect("写入 sub");
                Ok(out)
            }
            ElementwiseExpr::Mul(a, b) => {
                let fa = self.emit(a)?;
                let fb = self.emit(b)?;
                let out = self.new_f();
                writeln!(self.body, "    mul.f32 {out}, {fa}, {fb};").expect("写入 mul");
                Ok(out)
            }
            ElementwiseExpr::Relu(a) => {
                let fa = self.emit(a)?;
                let out = self.new_f();
                writeln!(self.body, "    max.f32 {out}, {fa}, 0f00000000;").expect("写入 relu");
                Ok(out)
            }
        }?;

        if let Some(k) = key {
            self.cache.insert(k, result.clone());
        }
        Ok(result)
    }

    fn finish(self, result: &str, output: Output) -> String {
        let mut params = String::new();
        for i in 0..self.inputs {
            writeln!(params, "    .param .u64 in{i},").expect("参数");
        }
        params.push_str("    .param .u64 out,\n    .param .u64 nptr");

        let input_rd: Vec<String> = (1..=self.inputs).map(|i| format!("%rd{i}")).collect();
        let rd_out = format!("%rd{}", self.inputs + 1);
        let rd_nptr = format!("%rd{}", self.inputs + 2);
        let rd_decl: Vec<String> = (1..=self.inputs + 2).map(|i| format!("%rd{i}")).collect();

        let mut prelude = String::new();
        for (i, rd) in input_rd.iter().enumerate() {
            writeln!(prelude, "    ld.param.u64 {rd}, [in{i}];").expect("载入输入");
        }
        writeln!(prelude, "    ld.param.u64 {rd_out}, [out];").expect("载入输出");
        writeln!(prelude, "    ld.param.u64 {rd_nptr}, [nptr];").expect("载入 n");
        writeln!(prelude, "    ld.global.u32 %r1, [{rd_nptr}];").expect("载入 n 值");

        let f_decl: Vec<String> = (1..self.next_f).map(|i| format!("%f{i}")).collect();

        let (out_offset, store, extra_reg, extra_code) = match output {
            Output::F32 => (
                "    mov.u64 %rdOutOff, %rdOff;\n",
                format!("    st.global.f32 [%rdTmp], {result};\n"),
                "",
                String::new(),
            ),
            Output::Q8 { scale, zero_point } => (
                "    cvt.u64.u32 %rdOutOff, %r5;\n",
                "    st.global.s8 [%rdTmp], %r6;\n".to_string(),
                "    .reg .s32 %r6, %r7, %r8;\n",
                format!(
                    "    div.rn.f32 %fQ, {result}, 0f{:08X};\n\
    cvt.rni.s32.f32 %r6, %fQ;\n\
    add.s32 %r6, %r6, {};\n\
    mov.s32 %r7, -128;\n\
    max.s32 %r6, %r6, %r7;\n\
    mov.s32 %r8, 127;\n\
    min.s32 %r6, %r6, %r8;\n",
                    scale.to_bits(),
                    zero_point
                ),
            ),
        };

        let mut f_decl_all = f_decl.join(", ");
        if matches!(output, Output::Q8 { .. }) {
            f_decl_all.push_str(", %fQ");
        }

        format!(
            ".version 8.0\n\
.target sm_80\n\
.address_size 64\n\n\
.visible .entry {entry}(\n{params}\n)\n\
{{\n\
    .reg .pred %p1;\n\
    .reg .u32 %r1, %r2, %r3, %r4, %r5;\n\
    .reg .u64 {rd_decl}, %rdOff, %rdOutOff, %rdTmp;\n\
    .reg .f32 {f_decl};\n\
{extra_reg}\n\
    {prelude}\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mad.lo.u32 %r5, %r2, %r3, %r4;\n\
    setp.ge.u32 %p1, %r5, %r1;\n\
    @%p1 bra DONE;\n\
    mul.wide.u32 %rdOff, %r5, 4;\n\
{out_offset}\n\
{body}\n\
{extra_code}\
    add.u64 %rdTmp, {rd_out}, %rdOutOff;\n\
{store}\n\
DONE:\n\
    ret;\n\
}}\n",
            entry = self.entry,
            params = params,
            rd_decl = rd_decl.join(", "),
            f_decl = f_decl_all,
            extra_reg = extra_reg,
            prelude = prelude,
            out_offset = out_offset,
            body = self.body,
            extra_code = extra_code,
            rd_out = rd_out,
            store = store,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_count_is_max_plus_one() {
        let e = ElementwiseExpr::add(ElementwiseExpr::Input(0), ElementwiseExpr::Input(2));
        assert_eq!(e.input_count(), 3);
    }

    #[test]
    fn out_of_range_input_is_rejected() {
        let e = ElementwiseExpr::Input(3);
        let err = e.lower_ptx("bad", 3).expect_err("越界 input 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn relu_lowers_to_max() {
        let e = ElementwiseExpr::relu(ElementwiseExpr::add(
            ElementwiseExpr::Input(0),
            ElementwiseExpr::Input(1),
        ));
        let ptx = e.lower_ptx("relu_add", 2).expect("lower relu");
        assert!(ptx.contains("add.f32"));
        assert!(ptx.contains("max.f32"));
        assert!(ptx.contains(".visible .entry relu_add"));
    }

    #[test]
    fn invalid_entry_is_rejected() {
        let e = ElementwiseExpr::Input(0);
        let err = e
            .lower_ptx("bad entry", 1)
            .expect_err("非法 entry 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }

    #[test]
    fn q8_lowering_has_quantize_epilogue() {
        let e = ElementwiseExpr::relu(ElementwiseExpr::add(
            ElementwiseExpr::Input(0),
            ElementwiseExpr::Input(1),
        ));
        let ptx = e.lower_ptx_q8("relu_add_q8", 2, 0.5, 3).expect("lower q8");
        assert!(ptx.contains("cvt.rni.s32.f32"));
        assert!(ptx.contains("st.global.s8"));
        assert!(ptx.contains("%fQ"));
    }

    #[test]
    fn q8_bad_scale_is_rejected() {
        let e = ElementwiseExpr::Input(0);
        let err = e
            .lower_ptx_q8("bad_q8", 1, 0.0, 0)
            .expect_err("scale=0 必须拒绝");
        assert!(matches!(err, Error::Invalid(_)));
    }
}
