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
| L1 元素级融合 | TTIR 的子集 | `Add/Sub/Mul/Relu` 表达式树、q8、CSE；可先 lower 到 L2 SIMT IR | 已落地 |
| L2 SIMT IR | 接近 LLVM/PTX 前端 | block/thread、循环（含步长）、if、全局/共享 load/store、静态 shared 数组、`barrier`、warp `shfl.down`、`bfe`、U32/I32/F32、`div`/`rem`/`and`/`shr`/`shl`/`popc`/`max`/比较 | 已落地（shared + warp + conv 最小版） |
| L3 Tile IR | TritonGPU IR / TileLang | tile 值、blocked layout、layout conversion、swizzle、自动搬运 | **部分**：shared tile 已能由 IR 表达，layout 仍由调用方写 |
| L4 图执行 | 运行时 | 多 op DAG、buffer 规划、epilogue 融合、Graph capture | 未做 |

L2 不是“通用张量编译器”的终点，但它让后续的 L3 有地方落：shared tile
已经可以只在 IR 里写 `Stmt::shared` / `SharedStore` / `Barrier` / `SharedLoad`，
`programs::ternary_gemm_shared` 就是这么生成 shared GEMM 的，没有新的字符串模板。
`programs::ternary_gemv` 则用 `ForStep`（步长 32）、`shfl_down` 和 `Eq` 生成
warp-per-row GEMV，同样没有手写 PTX。

L1 元素级融合也能接到 L2：`ElementwiseExpr::lower_ptx_via_ir()` 先递归生成
`ir::Expr` / `Stmt`，再由 `ir::Kernel::to_ptx()` 出 PTX。`tests/fusion_ir_cuda.rs`
用 `(a+b+c)*c` 验证 4096 个 f32 与 CPU 一致，说明两层 IR 不是各自孤立的模板。
q8 输出和 CSE 仍只在原有手写路径里，尚未迁到 SIMT IR。

conv 也接了最小版本：`programs::conv2x_naive()` 用 `For` 遍历 `cin/ky/kx`、
`div/rem` 从一维输出下标反解 `oc/oy/ox`、`bfe.s32` 解 packed i8 权重，
再做 `max((acc*scale+bias)*ga+gb,0)`。`tests/ir_conv_cuda.rs` 用
`4×4×8×8` 与 CPU 逐元素一致。`programs::conv2x_tiled()` 再把
`cin×10×10` 输入 tile 和单通道权重搬进 shared，`barrier` 后算
16×16 输出 tile；`tests/ir_conv_tiled_cuda.rs` 用 `4×4×16×16` 与 CPU 一致。
`programs::conv2x_tiled_vec4()` 再进一步：一个 block 4 个输出通道，64 个
像素线程各算 4 个连续输出；每个 `c/ky` 用两次 `ld.shared.v2.f32` 把
4 元素输入条带装进 `iv0..3`，`kx` 在 Rust 侧展开后复用条带，最后
`st.global.v4.f32` 写回。`tests/ir_conv_tiled_vec4_cuda.rs` 用
`8×4×16×16` 与 CPU 一致。`programs::conv2x_tiled_vec4_pair()` 再把
8 oc/block、256 线程、每线程 4 输出 × 2 oc 做出来，条带同时服务两个
输出通道，两条 `st.global.v4` 写回；`tests/ir_conv_tiled_vec4_pair_cuda.rs`
用 `16×4×16×16` 与 CPU 一致。它们仍没有 batch，也没有性能数字。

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

shared 的最小用法：

```rust
k.body.push(Stmt::shared("tile", 16 * 33 * 4));
k.body.push(Stmt::shared_store("tile", idx.clone(), v, DType::U32));
k.body.push(Stmt::Barrier);
let v = Expr::shared_load("tile", idx, DType::U32);
```

- shared 数组是静态字节数，必须是 4 的倍数；名字必须是合法标识符；
- `SharedLoad` / `SharedStore` 的 index 也是元素下标，字节偏移由后端生成；
- `Stmt::Barrier` 生成 `bar.sync 0`；
- 没有 swizzle、动态 shared 分配和自动 bank-conflict 处理。

显式 128-bit 向量访问：

```rust
k.body.push(Stmt::vec_load4("a", Expr::param(0), idx.clone(), DType::F32));
k.body.push(Stmt::vec_load4("b", Expr::param(1), idx.clone(), DType::F32));
let sum = std::array::from_fn(|i| {
    Expr::var(&format!("a{i}")).add(Expr::var(&format!("b{i}")))
});
k.body.push(Stmt::vec_store4(Expr::param(2), idx, sum, DType::F32));
```

- `vec_load4` / `vec_store4` 生成 `ld.global.v4.*` / `st.global.v4.*`，
  `shared_vec_load4` / `shared_vec_store4` 生成 shared 版本；
- `shared_vec_load2` 生成 64-bit `ld.shared.v2.*`，供 conv 的 4 元素输入条带
  用两次加载装进 `iv0..3`；
- `index` 仍是元素下标，v4 必须 4 对齐（16 B），v2 必须 2 对齐（8 B）；
- 支持 U32/I32/F32；没有 v2 全局 load/store，也没有自动把标量循环向量化。

warp 级：

```rust
k.body.push(Stmt::for_step(
    "i", lane, words, Expr::u32(32),
    vec![/* ... */],
));
let sh = Expr::var("acc").shfl_down(Expr::u32(16));
k.body.push(Stmt::assign("acc", Expr::var("acc").add(sh)));
k.body.push(Stmt::if_(lane.eq(Expr::u32(0)), vec![/* store */]));
```

- `for_step` 只有 U32 归纳变量和显式步长；
- `shfl_down` 只支持 I32/U32，生成 `shfl.sync.down.b32`；
- `eq` 生成 `setp.eq.u32`，返回 Bool，可直接给 `Stmt::if_`。

## 已验证

- `tests/ir_add_cuda.rs`：IR 生成 vector_add，4096 个 f32 与 CPU 一致；
- `tests/ir_gemm_cuda.rs`：IR 生成 ternary GEMM，33×27×128（m/n 非 16 倍数）
  与 CPU 精确一致，覆盖 `for` reduction、`popc`、双重边界判断；
- `tests/ir_shared_cuda.rs`：IR 声明 shared、256 线程写入、`barrier`、错位读回，
  256 个 u32 与 CPU 一致；
- `tests/ir_shared_gemm_cuda.rs`：`programs::ternary_gemm_shared` 生成
  16×16 输出块、K 按 32 word 分块的 shared GEMM，33×27×2048（两个 chunk）
  与 CPU 逐元素精确一致；
- `tests/ir_shared_gemm_epilogue_cuda.rs`：同一 tile 路径接
  `max(acc * scale[row] + bias[row], 0)` 的 f32 epilogue，33×27×2048 与 CPU
  在 1e-4 内一致；
- `tests/ir_gemv_cuda.rs`：`programs::ternary_gemv` / `_epilogue` 生成
  warp-per-row GEMV，67×4096 的 i32 与 f32 输出都与 CPU 一致（f32 容差 1e-3）；
- `tests/fusion_ir_cuda.rs`：`ElementwiseExpr::lower_ptx_via_ir()` 把
  `(a+b+c)*c` 先降成 SIMT IR 再出 PTX，4096 个 f32 与 CPU 一致；
- `tests/ir_conv_cuda.rs`：`programs::conv2x_naive()` 生成 packed i8 权重、
  `cin/ky/kx` 循环和 affine/ReLU 的 naive conv，`4×4×8×8` 与 CPU 一致；
- `tests/ir_conv_tiled_cuda.rs`：`programs::conv2x_tiled()` 用 shared 输入 tile
  + shared 权重 + `barrier` 生成 16×16 输出 tile，`4×4×16×16` 与 CPU 一致；
- `tests/ir_conv_tiled_vec4_cuda.rs`：`programs::conv2x_tiled_vec4()` 一个 block
  4 个输出通道、每线程 4 个连续输出，`st.global.v4.f32` 写回，`8×4×16×16`
  与 CPU 一致；
- `tests/ir_conv_tiled_vec4_pair_cuda.rs`：`programs::conv2x_tiled_vec4_pair()`
  8 oc/block、每线程 4 输出 × 2 oc，条带跨两个 oc 复用，两条 v4 store，
  `16×4×16×16` 与 CPU 一致；
- `tests/ir_vec_cuda.rs`：手写 IR 用 `vec_load4` / `vec_store4` 生成
  `ld.global.v4.f32` / `st.global.v4.f32` 的 vector_add，4096 个 f32 与 CPU 一致；
- 这几条路径都由 `ir` 模块生成 PTX，不调用 `gemm.rs` / `fusion.rs` 的模板。

## 当前明确没做

- 没有 tile 值 / layout inference：`row = block_y*16+thread_y` 仍由调用方写；
  shared tile 的搬运循环、33 word 跨步也由 `programs` 手写；
- shared 只有静态数组、`ld.shared` / `st.shared` / `bar.sync`；没有 swizzle、
  bank-conflict 消除、动态 shared 分配、异步 copy / cp.async；
- warp 只有 `shfl.down`；没有 `shfl.bfly`、`vote`、`ballot`、`match`；
- 有显式 `v4` 全局/shared load/store 和 shared `v2` load，conv 已用
  `v2` 条带 + `v4` 写回；GEMM 还没用，也没有自动向量化；
- 没有 tensor core / MMA / TMA；
- 没有自动 schedule / autotune；
- 没有和 MLIR 互操作；如果以后要接，建议把 L2/L3 导出成 MLIR，而不是
  自己实现 LLVM 后端。

## 下一步优先级

1. **L3 layout inference**：把 `programs::ternary_gemm_shared` 里手写的
   `row/col`、shared 偏移、搬运循环收进 `BlockedLayout` / `SharedTile` 推导；
2. **向量化 shared/global 访问**：conv 已用 `ld.shared.v2` 条带和
   `st.global.v4` 写回；下一步把 `v4` 用到 GEMM 搬运/写回，再谈自动向量化；
3. **conv batch**：pair 已经用 IR 复刻，下一步把 batch-major 的 z 维映射
   （`batch * cout/8 + oc_block`）加进 IR，验证跨 batch 的复用；
4. **GEMV 多行/block**：现在仍是 warp-per-row、launch-bound，IR 已能表达
   `shfl`，下一步把多行映射也收进 `programs` / layout；
5. **L4 图执行**：`TritGraph` 做 buffer 规划和 epilogue 融合；
6. **外部 baseline**：在这之前先加 cuBLAS 对照，否则只知道自己比自己快。
