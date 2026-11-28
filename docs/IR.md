# Trit 通用 IR：当前边界与下一步

这份文档只描述 `crates/trit` 的编译器路线，不重复手写 kernel 的性能数据。

## 为什么需要这一层

之前 `fusion` / `conv` / `gemv` / `gemm` 都是“一个 op 一个字符串模板”：
每次加 shape、加 epilogue、加边界判断，都要改 PTX 生成器。这样能快速验证，
但无法回答“Trit 是不是一个编译器”。

通用的最小条件是：

1. 前端能表达 **任意 pointwise / reduction**，而不是只有固定几种表达式；
2. 中端有类型检查和不依赖具体 op 的 lower；
3. 后端只认 IR，不认 `GemvSpec` / `GemmSpec`。

这一轮先落地第 1–3 条，选择 **SIMT IR**（显式 block/thread 映射）而不是
一上来做 tile IR。原因是现有 CUDA 后端已经吃 PTX，SIMT IR 可以直接复用
`gpulib-cuda`，不用先引入 MLIR/LLVM 依赖。

## 三层路线（对齐 Triton / TileLang 的抽象，但不依赖它们）

| 层 | 类比 | 内容 | 状态 |
|---|---|---|---|
| L1 元素级融合 | TTIR 的子集 | `Add/Sub/Mul/Relu` 表达式树、q8、CSE | 已落地 |
| L2 SIMT IR | 接近 LLVM/PTX 前端 | block/thread、循环、if、全局 load/store、U32/I32/F32、`and`/`popc`/`max`/比较 | **本文件新增** |
| L3 Tile IR | TritonGPU IR / TileLang | tile 值、blocked layout、shared tile、`barrier`、layout conversion | 未做 |
| L4 图执行 | 运行时 | 多 op DAG、buffer 规划、epilogue 融合、Graph capture | 未做 |

L2 不是“通用张量编译器”的终点，但它让后续的 L3 有地方落：shared tile
只是在 IR 里加 `shared` buffer 和 `barrier`，不需要再写一套字符串模板。

## L2 用法

```rust
use gpulib_trit::ir::{DType, Expr, Kernel, Stmt};

let mut k = Kernel::new("add", &["a", "b", "out", "n"], [256, 1, 1]);
let idx = Expr::block_x()
    .mul(Expr::u32(256))
    .add(Expr::thread_x());
let n = Expr::load(Expr::param(3), Expr::u32(0), DType::U32);
let a = Expr::load(Expr::param(0), idx.clone(), DType::F32);
let b = Expr::load(Expr::param(1), idx.clone(), DType::F32);
k.body.push(Stmt::if_(
    idx.clone().lt(n),
    vec![Stmt::store(Expr::param(2), idx, a.add(b), DType::F32)],
));
let ptx = k.to_ptx()?;
```

- 参数全是 `u64` buffer 指针；
- `Expr::Load` 的 index 是 **元素下标**，后端自动乘 4；
- `Kernel::workgroup` 是给 `gpulib-core::Kernel` 的元数据，IR 本身只生成 entry；
- `to_ptx()` 做类型检查、虚拟寄存器上限检查，超过 512 个直接报 `Invalid`。

## 已验证

- `tests/ir_add_cuda.rs`：IR 生成 vector_add，4096 个 f32 与 CPU 一致；
- `tests/ir_gemm_cuda.rs`：IR 生成 ternary GEMM，33×27×128（m/n 非 16 倍数）
  与 CPU 精确一致，覆盖 `for` reduction、`popc`、双重边界判断；
- 两条路径都由 `ir` 模块生成 PTX，不调用 `gemm.rs` / `fusion.rs` 的模板。

## 当前明确没做

- 没有 tile 值 / layout inference：`row = block_y*16+thread_y` 仍由调用方写；
- 没有 shared memory 分配：`Barrier` 语句已经留了，但 `alloc_shared` /
  `ld.shared` / `st.shared` 还没进 IR；
- 没有 vectorized load/store、swizzle、bank conflict 处理；
- 没有 tensor core / MMA / TMA；
- 没有自动 schedule / autotune；
- 没有和 MLIR 互操作；如果以后要接，建议把 L2/L3 导出成 MLIR，而不是
  自己实现 LLVM 后端。

## 下一步优先级

1. **L3 tile IR**：`TileValue` + `BlockedLayout` + `SharedTile`，先把现有
   shared GEMM 用 IR 重写，保证输出与 `gemm.rs` 一致；
2. **shared 内存 IR**：`alloc_shared` / `barrier` / `ld.shared` / `st.shared`，
   替换 `conv.rs` 的字符串模板；
3. **L4 图执行**：`TritGraph` 做 buffer 规划和 epilogue 融合；
4. **外部 baseline**：在这之前先加 cuBLAS 对照，否则只知道自己比自己快。
