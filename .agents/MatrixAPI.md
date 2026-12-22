# `matrix` API Reference (`matrix.h`)

This is a complete map of every public constructor, static factory, and method exposed by the `matrix` struct and the free functions/types declared alongside it in `matrix.h`. Use it to find what already exists before adding a new op — see [[AddingNewOps]] for the pipeline to follow when something here is missing. For how ownership of `buffer`/`refCount` actually works, see [[MemoryManagement]].

## Core Types

- **`dtype`** — `enum class` of supported element types, by code: `Float` 0, `Float16` 1, `UInt8` 2, `Int32` 3, `Int16` 4, `UInt32` 5, `UInt16` 6, `Bool` 7, `Int8` 8, `Complex64` 9, `BFloat16` 10, `Int64` 11, `UInt64` 12 (`kNumDtypes` = 13). The codes are part of the Metal kernel names and index the `GPUManager` pipeline tables (sized `kGPUDtypeSlots`, which `matrix.h` checks equals `kNumDtypes`): append new types, never renumber. `is_floating` / `is_integral` / `is_unsigned` / `is_complex` classify them.
- **`complex64`** (`matrix/complex.h`) — the `Complex64` element: a `simd_float2` (re, im), the same 8-byte layout as numpy `complex64` / `std::complex<float>` / Metal `float2`, with `+ - * /`, `conj`, `abs`, `mag_sq`. `bfloat16_t` (`<arm_bf16.h>`) is the `BFloat16` element.
- **`type_from_dtype<code>` / `dtype_from_type<T>()`** — compile-time mapping between a `dtype` enum value and its native C++ type.
- **`dtype_size(dtype)`** — byte size of one element of a given `dtype`.
- **`type_rules[kNumDtypes][kNumDtypes]` / `promote_types(a, b)`** — the type-promotion table used when combining two matrices of different dtypes (e.g. `Float + UInt8 -> Float`). `Bool` adopts the other type; `Complex64` wins over everything; `Float16`/`BFloat16` with any integer or with each other is `Float`; `Int64` with any narrower integer is `Int64`; `UInt64` with a signed integer is `Float`; an unsigned type with a signed one is the smallest signed type holding both, except that `UInt32` with a signed type stays `Int32` as before. `scalar_operand_type` picks the dtype a C++ scalar takes next to a matrix (it adopts the matrix's dtype when it fits, else the narrowest of `Int32` / `UInt32` / `Int64` / `UInt64`).
- **`array_descriptor`** — small-buffer-optimized union storing shape+strides inline (`inline_buffer`, for `dims <= SBO_MAX_DIMS == 3`) or a pointer to a heap-allocated `SharedArrayDescriptor` (for `dims > 3`). Access via `matrix::shape()` / `matrix::strides()`, never directly.
- **`SharedArrayDescriptor`** — refcounted heap block holding shape+strides for high-rank matrices. `create(dims)`, `retain()`, `release()`.
- **`BroadcastDescriptor`** — heap block used internally by `broadcast_shapes`/`broadcast_shapes_matmul` to describe a broadcasted view's shape+strides without mutating the source matrix.
- **`data` struct** — a small RAII helper wrapping a raw buffer + Metal buffer + refcount, used by GPU allocation paths (`data::allocate`, `data::just_allocate`).
- **`dispatch_type(dtype, buffer, lambda)`** — the standard way to get a correctly-typed pointer out of a `void* buffer`; switches on `dtype` and calls `lambda(typed_ptr)`. Used everywhere instead of hand-written switch statements. Every lambda is compiled for each case, so `Complex64` is deliberately not a case: it throws `"Complex64 is not supported by this op"`; ops that also work on complex use `dispatch_any_type` (`dispatch_type` plus `Complex64`). Inside a lambda, use `dtype_cast<Dst>(v)` instead of `static_cast` (clang won't cast `__fp16` ↔ `__bf16` directly). Ops that only ever see `Float`/`Float16` (they promote with `promote_types(type, Float16)`: sin, cos, tan, tanh, exp, log, sqrt) use `dispatch_float_type`, which compiles the lambda for those two types only; it matters for build size, since a lambda passed to `dispatch_type` is compiled once per dtype.
- **GPU coverage per dtype** — `GPUManager::requireFunction(name)` loads every kernel and throws `"Metal kernel '<name>' not found: this op has no GPU kernel for that dtype"` instead of crashing on a missing one. It first finishes the work already encoded, so nothing is left to run later into freed memory. The new dtypes have kernels for copy/astype, `+ - * /`, elementwise `max`/`min`, `equal`, `pad`, `take` (and 8/64-bit index dtypes), `resample`, `ones`, `abs` (`Int8`, `BFloat16`, `Int64`), `clamp` (all but `Bool`), `scatter` (not 64-bit values: no 64-bit compare-and-swap), `randint` (`Int8`, `Int64`, `UInt64`), `rand`/`randn`/`gaussian` (`BFloat16`). The `sum`/`max`/`min` reductions use `simd_sum`/`simd_max`/`simd_min`, which have no `Bool`, `BFloat16` or 64-bit versions: on the GPU those throw (the CPU handles them); of the new types only `Int8` reduces on the GPU. `Complex64` has GPU kernels for `+ - * /`, `log`, `sqrt` and copy/astype (dtype slot 9, using `matrix/complex.h` through `ComputeShaders/Utils.h`); its CPU paths go through `dispatch_any_type` (`log`/`sqrt` call their lambda with `complex64*` directly). Casts follow numpy / MLX `astype`: real → complex is `(v, 0)`, complex → real keeps the real part, complex → `Bool` tests both parts (`dtype_cast`, `copy_cast` in `Copy.metal`).

## Constructing Matrices

| Signature | Purpose |
|---|---|
| `matrix()` | Default: rank-1, size-0, `Float`. |
| `matrix(uint32_t rank, dtype type)` | Allocates shape/strides storage for `rank` dims; no data buffer yet. |
| `matrix(uint32_t rank, size_t total_size, dtype type)` | Same, and records `total_size` up front. |
| `matrix({1,2,3})` (initializer_list ctor, 1–4 levels of nesting) | Builds a matrix directly from nested `{}` literals, inferring shape/dtype from the literal (up to 4D via the 4 explicit templated constructors + `setup_from_list`). |
| `matrix(const matrix&)` / `matrix(matrix&&)` | Copy/move constructors. Copy **shares** (a view: buffer/`refCount` +1, tape +1) when the source is refcounted, non-owning or has a tape; otherwise it **deep-copies** into fresh contiguous memory (and builds a Metal wrapper). Move takes over the source's holds without incrementing. See [[MemoryManagement]] §3.7. |
| `~matrix()` | Destructor: releases the descriptor, drops its buffer hold, then `releaseTape()`. It does **not** call `destroyInstance()`. |

### Static Factories

| Function | Purpose |
|---|---|
| `matrix::of<Type>({...})` (explicit template arg, 1D and 2D overloads) | Literal-based construction where you pin the element type explicitly instead of letting the compiler deduce it. Needed because a literal like `{255, 0, 0}` is ambiguous — it could be meant as `UInt8`, `Int16`, `Int32`, etc — and the bare `matrix{...}` constructor would deduce `int` (`Int32`) by default. Use `matrix::of<uint8_t>({255, 0, 0})` to force the intended dtype. |
| `matrix::scalar(T val, dtype type = ...)` | Rank-0 matrix holding a single value. |
| `matrix::withShape({shape...}, dtype)` | Allocates a matrix of the given shape with **uninitialized** data. |
| `matrix::zeros({shape...}, dtype)` (both `initializer_list` and `std::vector` overloads) | Zero-filled matrix. |
| `matrix::ones({shape...}, dtype)` | One-filled matrix. |
| `matrix::full(shape, value, dtype=Float)` | Lazy fill, with a scalar or broadcastable matrix value and a `std::vector<size_m>`/braced shape. Copies values directly, preserving infinity and exact integer sentinels. All real dtypes (including Bool); Complex64 rejected. Matrix values are differentiable. |
| `matrix::arange(start, stop, step=1, dtype=Float)` / `matrix::arange(stop, dtype=Float)` | Lazy half-open range with positive or negative step; empty ranges supported. Length is `max(0, ceil((stop-start)/step))`, then start/step are cast to the output dtype (like MLX). Finite bounds/nonzero finite step required. Real dtypes except Bool; maximum length UINT32_MAX. Defaults to Float; use Int32 for point IDs. |
| `matrix::gaussian({shape...}, std_dev=1.0, normalize=true)` | 1D/2D/3D Gaussian kernel (`Float` only). See [[Generators]] for the generator pattern this follows. |
| `matrix::randint(low, high, {shape...}, dtype=Int32)` | Uniform random integers; runs on GPU compute shader when `total_size > 10`, else CPU loop. |
| `matrix::rand({shape...}, dtype=Float)` | Uniform random floats in `[0, 1)`; GPU/CPU split same as `randint`. |
| `matrix::randn({shape...}, dtype=Float)` | Standard-normal random floats (Box–Muller); GPU/CPU split same as `randint`. |
| `matrix::perlin({shape...}, scale=5, octaves=1, persistence=0.5, lacunarity=2)` | Perlin/fBm noise (`Float`). An overload takes `ScalarArg`s, so any parameter can be a tracked 1-element matrix (a slider's `leaf_scalar`) instead of a constant: `perlin(shape, scale_leaf, 4, 0.5f, 2.0f)`. Tracked float params must be `Float`, `octaves` `Int32`. See [[Generators]] §6. |
| `matrix::eye(m, n, k, dtype=Float)` / `matrix::eye(m, dtype=Float)` | Identity / diagonal-offset identity matrix. |
| `matrix::leaf({shape...}, dtype=Float)` (both `initializer_list` and `std::vector` overloads) | Creates an unevaluated "leaf" graph node (no data yet, but a valid tape placeholder) — see `make_leaf()`. |
| `matrix::linespace(a, b, n)` (matrix endpoints) / `matrix::linespace<T>(start, end, n, dtype=...)` (scalar endpoints) | Evenly spaced values between two endpoints. |
| `matrix::repeating({shape...}, pattern)` | Tiles `pattern` to fill a larger shape (CPU `PatternFill`). |
| `matrix::repeatingGPU({shape...}, pattern)` | Same but builds a zero-stride broadcast view of `pattern` and materializes it via `copyGPUinplace` on the GPU. |
| `matrix::fromImage(path, meta_out=nullptr)` | Loads an image (HEIC/PNG/etc, or `UIImage` on iOS) into a `[H, W, 4]` matrix (`Float` if the source is float-component, else `UInt8`). |
| `matrix::stack(mats, axis)` | Static overload returning a new matrix; the `void` overload writes into a caller-provided `output` matrix instead. |
| `matrix::complex(re, im)` | A `Complex64` matrix from real and imaginary parts of the same shape, like `jax.lax.complex` (`ComplexPrimitive`). Any real dtype is cast to float. `complex_backend()` copies them, stack-style, into the interleaved float halves of the output. |
| `matrix::real(z)` / `matrix::imag(z)` | `Float` views of a `Complex64` matrix (`ComplexPartPrimitive`, a slice-style view: z's shape, strides doubled, float offset 0 / 1). No copy. VJPs follow JAX (no conjugate, like Multiplication): real: g → complex(g, 0), imag: g → complex(0, −g), complex: g → [real(g), −imag(g)]. |
| `matrix::concat(mats, axis=0)` | Static overload returning a new matrix; the `void` overload writes into a caller-provided `output`. |
| `matrix::meshgrid(x, y, sparse=false)` / `meshgrid(x, y, z, sparse=false)` | Coordinate grids from 1D axis matrices (2D and 3D overloads). |
| `matrix::cross(a, b, axis=-1)` | Cross product (static free-function style entry point; see also instance `cross_impl`). |
| `matrix::sin/cos/tan/tanh/sqrt/exp/abs/log(input)` | Static elementwise math ops, each also has an instance overload writing into an explicit `output` (see Elementwise Math below). |
| `matrix::max(a, b)` / `matrix::min(a, b)` | Static elementwise max/min between two matrices (broadcastable). |
| `matrix::conv / conv1d / conv2d / conv3d(...)` | Static convolution entry points (see Convolution below). |

## Shape / Layout Introspection & Mutation

| Method | Purpose |
|---|---|
| `shape()` / `strides()` (const and non-const) | Pointer to the shape/stride array (inline SBO buffer or heap `SharedArrayDescriptor`, transparently). |
| `calcStrides()` | Recomputes `strides()` from the current `shape()` (row-major contiguous). |
| `accumul(start, end) const` | Product of `shape()[start..end)` — used to compute `total_size` or sub-block sizes. |
| `effectiveBufferSize() const` | Actual number of elements backing the buffer (accounts for broadcasted/non-contiguous views). |
| `detach_shape()` | Copy-on-write for the shared shape descriptor: clones it if another matrix still shares it (`dims > SBO_MAX_DIMS` only). |
| `set_array_desc(...)` (2 overloads) | Replaces `array_desc` (and optionally `dims`) wholesale. |
| `printShape(verbose=true) const` / `printStrides(verbose=true) const` | Debug printing to stdout. |
| `print() const` | Full debug dump of the matrix contents. |

## Reshaping, Views & Indexing

| Method | Purpose |
|---|---|
| `reshape(Args... newShape)` (variadic) / `reshape(array_descriptor, dims)` / `reshape(std::vector<size_m>) const` | Returns a new matrix with a different shape over the same logical data. The vector overload takes a shape built at runtime, of any rank (`x.reshape(shape)`, `x.reshape({2, 3, 4})`). |
| `reshape_eval(output, reshape_desc, dims, execDev=AUTO)` | Backend that materializes a reshape into an explicit `output`. |
| `unsqueeze(axis)` / `unsqueeze(axes[], num_axes)` / `unsqueeze(insertion_axis, num)` | Inserts one or more size-1 axes. |
| `squeeze(axis)` / `squeeze()` | Removes a specific size-1 axis, or all of them. |
| `flatten(start_dim=0, end_dim=-1) const` | Collapses a contiguous range of axes into one. |
| `transpose({new_axis_order...})` / `transpose(vector<size_m>)` / `transpose(array_descriptor)` | Permutes axes. |
| `T() const` | Shorthand full transpose (reverses all axes). |
| `swapaxes(axis1, axis2) const` / `matrix::swapaxes(a, axis1, axis2)` | Like `mx.swapaxes`: exchanges two axes. A `transpose` view, so no copy. Negative axes count from the end; still out of range throws `std::invalid_argument`. |
| `moveaxis(source, destination) const` / `matrix::moveaxis(a, source, destination)` | Like `mx.moveaxis`: moves one axis to `destination` and shifts the others along (`moveaxis(-1, 0)` turns `[B, H, W, C]` into `[C, B, H, W]`). A `transpose` view; same axis rules as `swapaxes`. |
| `broadcast_to(target_shape, target_dims) const` / `broadcast_toV2(...)` (2 overloads) / `broadcast_to_impl(...)` | Produces a zero-stride broadcasted view to a larger shape. |
| `broadcast_shapes(...)` / `broadcast_shapes_matmul(...)` (free functions) | Computes the common broadcast shape + `BroadcastDescriptor`s for two operands, with a matmul-specific variant that leaves the last two axes alone. |
| `unbroadcast_shape(target_shape, target_dims) const` / `unbrodcast(output, target)` | Reduces a broadcasted matrix back down to a smaller target shape (used in the backward pass for gradients). |
| `slice(...)` (4 overloads: optional-pair list, `AxisRange` list, single `AxisRange` + axis, low-level descriptor form) | Extracts a sub-view; `R`/`AxisRange` supports NumPy-style `a[3, R(), R(2,4)]` slicing (aliased as `R`/`r` at the top of the file). |
| `slice_assign(...)` (matching 4 overloads) | In-place assignment into a sliced region. |
| `operator[](AxisRange)` / `operator[](AxisRange, AxisRange)` / `operator[](AxisRange, AxisRange, AxisRange)` | Sugar over `slice()` for 1–3 axis indexing. |
| `take(index, axis) const` / `take_backend_cpu(index, output, axis)` / `take_backend_gpu(index, output, axis)` | Gather elements along an axis by an index matrix. Negative indices wrap once, as in MLX and `scatter`; there is no bounds check. The backends are per device; `TakePrimitive::eval_cpu` / `eval_metal` call them directly. |
| `matrix::scatter(dst, indices, updates, axis, mode=SET)` / `scatter_backend_gpu(output)`, `copyCPUinplace(output, dst, 0)` + `scatter_{set,add,prod,max,min}_cpu(output)` | Inverse of `take`: a copy of `dst` where each update is combined into the slot along `axis` that its index names. `updates` broadcasts to `take(dst, indices, axis)`'s shape and is cast to `dst`'s dtype. `ScatterMode` (`Mods/Utils.h`) matches MLX: `SET`, `ADD`, `PROD`, `MAX`, `MIN` (for subtract/divide, pass `-updates` / `1/updates`). Negative (signed) indices wrap once; as in MLX, indices must then be in range: there's no bounds check, so one that isn't writes out of bounds. With `SET`, duplicate indices leave an undefined winner. GPU reductions use atomics (native for float add and int32/uint32 add/max/min, otherwise a compare-and-swap loop, on the containing 32-bit word for 8/16-bit types). VJP/JVP for `SET` and `ADD` only; `PROD`/`MAX`/`MIN` throw. |
| `pad(...)` (3 overloads: initializer_list of pairs + value, single-axis left/right + value, per-axis (before, after) vector + value) / `pad_range_normalised(ranges, target_shape, value)` / `pad_backend(padding_range, output, value, exec_device)` | Pads a matrix with a constant value along one or more axes. `pad_range_normalised` takes, per axis, the `[start, end)` where the input lands inside an output of `target_shape` (the format `slice` uses; slice's VJP pads with it). `pad_backend` is the backend: it encodes the padding into an already allocated output whose tape is its `PaddingPrimitive` (CPU: fills it); only the primitive calls it. |
| `at<T>(Args... indices)` | Typed, bounds-checked scalar element access (forces evaluation first via `ensure_evaluated()`). |
| `SIMD_MAT(int i)` | Reinterprets row `i` of the buffer as a `simd_float4x4` (forces `eval()` first). |

## Reductions

| Method | Purpose |
|---|---|
| `sum(axis, keepdims=false) const` / `sum(output, axis, keepdims, exec_device=AUTO)` / `sum(start, end, keepdims=false) const` / `sum() const` | Sum along one axis, into an explicit output, over an axis range, or globally. |
| `sum_legacy(axis, keepdims=false)` / `sum_legacy(output, axis, keepdims, eval_type=AUTO)` / `SumNoRed(output, axis, eval_type=AUTO)` | Older/alternate sum backends kept alongside the current implementation. |
| `mean(axis, keepdims=false) const` / `mean(start, end=-1, keepdims=false) const` / `mean() const` | Mean along an axis, over a range, or globally. |
| `rms(axis, keepdims=false) const` / `rms(start, end=-1, keepdims=false) const` / `rms() const` | Root-mean-square, same shape of overloads as `mean`. |
| `norm(axis, keepdims=false) const` / `norm(start, end, keepdims=false) const` / `norm() const` | L2 norm (sqrt of the sum of squares), same overloads as `sum` (`end` has no default, so `norm(1)` isn't ambiguous the way `mean(1)` / `rms(1)` are); like `np.linalg.norm(x, axis=...)`. Static forms `matrix::norm(x)` / `matrix::norm(x, axis, keepdims=false)` / `matrix::norm(x, start, end, keepdims=false)` call the members. |
| `max(axis, keepdims=false) const` / `max(output, axis, keepdims, exec_device=AUTO)` / `max(start, end, keepdims=false) const` / `max() const` | Max along an axis, into an output, over a range, or globally. |
| `min(...)` | Same overload set as `max`, for minimum. |

Note: `matrix::max(a, b)` / `matrix::min(a, b)` (static, two-matrix elementwise) are a *different* overload set from the axis-reduction `max`/`min` above — see the Core factories table.

## Arithmetic & Elementwise Math

| Method | Purpose |
|---|---|
| `operator+`, `operator-`, `operator*`, `operator/` (free functions, `matrix ⊗ matrix`) | Standard elementwise arithmetic, broadcasting-aware. |
| `operator+/-/* //` (templated, `matrix ⊗ scalar` and `scalar ⊗ matrix`) | Convenience overloads that wrap the scalar in `matrix::scalar(...)` and reuse the matrix⊗matrix operators. |
| `add/multiply/subtract/divide(other, result, evalType=AUTO)` | Instance-level entry points backing the operators above; dispatch to the `_cpu`/`_gpu` (and `_brodcasted` variants) below based on shape/device. |
| `add_cpu / multiply_cpu / subtract_cpu / divide_cpu(other, result, evalType=AUTO)` | Non-broadcasting CPU backends. |
| `add_gpu / multiply_gpu / subtract_gpu / divide_gpu(other, result, evalType=AUTO)` | Non-broadcasting GPU backends. |
| `add_cpu_brodcasted / multiply_cpu_brodcasted / subtract_cpu_brodcasted / divide_cpu_brodcasted(other, result, evalType=AUTO)` | Broadcasting CPU backends. |
| `add_gpu_brodcasted / multiply_gpu_brodcasted / subtract_gpu_brodcasted / divide_gpu_brodcasted(other, result, evalType=AUTO)` | Broadcasting GPU backends. |
| `matrix::sin/cos/tan/tanh/sqrt/exp/abs/log(input)` (static) + instance `sin/cos/tan/tanh/sqrt/exp/abs/log(output, exec_device)` | Elementwise transcendental/algebraic functions. `abs`/`log` currently only expose the static-return form plus the instance-with-output form (no separate static-declared `abs`/`log`-into-output split beyond what's listed). |
| `matrix::arctan2(a, b)` / `matrix::arcsin(x)` | Broadcasted atan2(y, x) and inverse sine, always Float output. Real inputs; CPU and precise Metal kernels preserve signed zero/NaN/Inf. VJP/JVP supported (atan2 gradients reduce broadcast axes). |
| `matrix::floor(x)` | Elementwise floor, preserving every real dtype; integer and Bool inputs pass through exactly. Zero VJP/JVP. |
| `matrix::greater(a, b)` / `matrix::less(a, b)` / `matrix::logical_and(a, b)` | Broadcasted Bool masks. Comparisons use existing dtype promotion; logical_and converts each operand to Bool independently. Scalar RHS overloads for greater/less. Zero VJP/JVP. |
| `a > b` / `a < b` | Elementwise comparisons, equivalent to `matrix::greater` / `matrix::less`: broadcasted Bool results for matrix–matrix, matrix–scalar and scalar–matrix operands. Scalars use the same promotion rules as arithmetic operators. |
| `matrix::where(cond, a, b)` | Ternary broadcasting, Bool-converted condition, promoted branch dtype. Selects directly (never `cond*a + (1-cond)*b`, which contaminates results with NaN/Inf); either value branch may be a C++ scalar. VJP/JVP route gradients through the selected branches and reduce broadcast axes. |
| `matrix::equal(a, b)` / `matrix::equal_backend(output, exec_device)` | Broadcasted elementwise `a == b`, as `1`/`0` in the promoted dtype (a mask that multiplies straight into other tensors). No gradient (zero VJP/JVP). Used by the `max`/`min` axis-reduction gradients to route the gradient to the extremum, split evenly between ties as in MLX. |
| `matrix::C(n, r)` (+ `C(n, scalar)` / `C(scalar, r)`) / `matrix::C_backend(output, exec_device)` | Broadcasted elementwise binomial coefficient nCr in the promoted dtype (`CombinationPrimitive`, `ComputeShaders/Combination.metal`). Inputs truncated to integers; `r < 0`, `n < 0` or `r > n` give 0. Integer dtypes are exact and saturate at the dtype max; Float/Float16 use the multiplicative formula with each step rounded to an integer (exact below 2^24; above it the Metal result can differ from the CPU by an ulp). No gradient (zero VJP/JVP). |
| `clamp(min_val, max_val) const` / `clamp(output, min_val, max_val, exec_device) const` | Elementwise clamp to `[min_val, max_val]`. Gradient as in MLX's `clip`: 1 strictly inside the bounds, 0 at and beyond them. |
| `matrix::max(a, b)` / `max(other, output, exec_device) const` / `matrix::min(a, b)` / `min(other, output, exec_device) const` | Elementwise (broadcastable) max/min between two matrices — distinct from the axis-reduction overloads above. |
| `matrix::cross(a, b, axis=-1)` / `cross_impl(other, result)` / `cross_cpu_brodcasted(...)` / `cross_gpu_brodcasted(...)` | Vector cross product, with broadcasting CPU/GPU backends. |

## Linear Algebra

| Method | Purpose |
|---|---|
| `dot(b, transposeB=false, use_gemm=true)` | Matrix multiply / batched matmul entry point. Two 2D float / half / bfloat matrices of one dtype go through `GemmPrimitive` → `gemm`; batched, other dtypes, or `use_gemm=false` take `DotPrimitive`. |
| `gemm(b, result, device)` | C = A · B for 2D operands with any strides. Metal: GEMV / split-K / 32x32 tile routing over `ComputeShaders/GEMM.metal`; CPU: a strided row loop with float sums. |
| `gemm_prev(b, result)` | Metal only: the previous GEMM version (`ComputeShaders/GEMM_prev.metal`), kept for comparison. |
| `dot_cpu(b_transposed, result)` / `batched_dot_cpu(b_transposed, result)` | CPU backends (single and batched). |
| `dot_gpu(b_transposed, result)` / `batched_dot_gpu(b_transposed, result)` | GPU backends (single and batched). |

## Convolution

| Method | Purpose |
|---|---|
| `matrix::conv(input, kernel, stride={}, padding={}, kernel_dilation={}, input_dilation={}, groups=1, flip=false)` | Generic N-D convolution, argument order as MLX's `conv_general`. `std::vector<int>` params, one entry per spatial axis; empty means the default (stride/dilations 1, padding 0). `input_dilation` puts `l-1` zeros between input samples (transposed conv / conv VJP); `flip` reads the kernel back to front (true convolution). Padding may be negative (crops the dilated input). Throws `std::invalid_argument` on bad ranks, vector lengths, groups (`C_in`/`C_out` divisible, kernel last axis = `C_in/groups`), values < 1, or a dilated kernel larger than the padded, dilated input. |
| `matrix::conv(input, kernel, stride, matrix::ConvPadding{lows, highs}, kernel_dilation={}, input_dilation={}, groups=1, flip=false)` | Asymmetric padding, as MLX's `padding=(lows, highs)`: `conv(x, w, {1, 1}, {{0, 0}, {1, 1}})`. A struct rather than `std::pair` so a symmetric `{1, 1}` can't also convert to it. In 1D write `ConvPadding{{0}, {1}}` explicitly (`{{0}, {1}}` is also a valid `std::vector<int>`). Only the low side reaches the kernels; the high side only grows the output, so it's what the conv VJP's output-padding fix-up uses. |
| `matrix::conv1d(input, kernel, stride=1, padding=0, dilation=1, groups=1, input_dilation=1, flip=false)` | 1D wrapper over `conv`. First four params in MLX's `conv1d` order; `input_dilation`/`flip` (only on MLX's `conv_general`) come after `groups`. |
| `matrix::conv2d(input, kernel, stride_h=1, stride_w=1, pad_h=0, pad_w=0, dilation_h=1, dilation_w=1, groups=1, input_dilation_h=1, input_dilation_w=1, flip=false)` | 2D wrapper, same order as `conv1d`, one scalar per axis. |
| `matrix::conv3d(input, kernel, stride_d/h/w=1, pad_d/h/w=0, dilation_d/h/w=1, groups=1, input_dilation_d/h/w=1, flip=false)` | 3D wrapper, same order. |
| `conv1d_gpu / conv2d_gpu / conv3d_gpu(kernel, output)` / `conv_gpu(kernel, output)` | GPU backends invoked by the static wrappers. |

## Type Conversion

| Method | Purpose |
|---|---|
| `astype(dtype, make_contig=false) const` | Returns a new matrix cast to `dtype` (optionally forcing contiguity). |
| `matrix::copy(x)` | A new graph node on `x`'s own memory (MLX's `copy`): no data is copied, gradients pass straight through. |
| `matrix::contiguous(x, always_deep_copy=false)` | `x` with packed row-major strides: `x` itself when it already has them, else a packed copy. `always_deep_copy` copies either way. Use this, not `astype(x.type, true)`, to pack a matrix. |
| `astype(output, dtype, eval_type=AUTO, exec_device=AUTO) const` | Writes the cast result into an explicit `output`. |

## Graph Evaluation / Autodiff / JIT

Matrices carry an optional `Primitive* tape` describing how they were computed (lazy compute graph). See [[MemoryManagement]] for how `tape`/`refCount` interact.

| Method | Purpose |
|---|---|
| `eval()` / `eval_cpu()` / `eval_metal()` | Forces the compute graph to materialize into `buffer` (device-general, CPU-only, or Metal-only). |
| `ensure_evaluated() const` | Evaluates only if not already evaluated (used by `at<T>()`). |
| `update_from_trace()` | Pulls the cached buffer/refcount from `tape` if this instance hasn't grabbed it yet. |
| `compile_cpu()` / `compile_metal()` | Builds a reusable compiled execution plan for the graph (CPU/Metal) without running it. |
| `execute_cpu()` / `execute_metal()` | Runs a previously compiled plan. |
| `clear_trace_checks()` | Resets internal flags used to detect stale/re-traced graphs (used by the JIT functions after each call). |
| `make_leaf()` | Marks a matrix as a graph leaf (input placeholder) — pairs with `matrix::leaf(...)`. |
| `matrix::leaf_scalar(value, dtype=Float)` | A 1-element leaf holding `value`, meant to be written in place (UI sliders, tweakable constants). Pair with `mark_changed()`. |
| `mark_changed()` | After writing a node's buffer in place: bumps its `version` to `++global_epoch` and clears `evaluated`, so the next `invalidate_pass` re-runs everything downstream (and a generator re-runs its fill). Call it on the thread that owns the graph. Throws if the matrix has no tape. |
| `matrix::host_op(shape, dtype, fn, inputs)` | A lazy node computed by host code (algorithms that aren't graph ops, e.g. RANSAC). `fn(out, ins)` fills the pre-allocated `out` from the evaluated `inputs` and re-runs when an input's version changes; on Metal the inputs' queued GPU work is finished first so `fn` can read them on the host. Pass slider parameters with `HostArg::track(ScalarArg, inputs)` and read them in `fn` with `.value(ins)`. No gradient. Example: `fovea::segment_planar_surfaces_labels`. |
| `matrix::host_op(shape, dtype, gpu_func(name, {x, y, z}), inputs)` | A custom Metal kernel as a graph node, encoded in the pass (no flush). Each tensor binds as buffer/shape/strides/dims at `4b..4b+3` (output block 0, input `i` block `i + 1`, at most 6 inputs; declare with `TENSOR_ARG`), dispatched over the given grid. `gpu_func` registers the kernel via `GPUManager::create_custom(name)` and throws on an unknown name. GPU only: the CPU path throws. See [[Generators]] §7. |
| `insert_break(lambda, exec_device=METAL) const` | Inserts a debug/inspection breakpoint node into the graph, invoking `lambda` when that point evaluates. |
| `matrix::jit_gpu(func, sample)` | **Legacy, broken, don't use** (defined in `legacy.mm`, see [MemoryManagement.md §8.4](MemoryManagement.md)). Use `jit_graph_gpu`. |
| `matrix::grad_gpu(func, sample)` | **Legacy, broken, don't use** (defined in `legacy.mm`). Use `jit_graph_gpu(grad(f))`. |
| `matrix::build_grad_graph(output_node, sample_input_node)` | Builds the backward graph for a single output/input pair. |
| `matrix::jit_graph_gpu(func, sample)` | Graph-based (vs. flat) JIT for a single input; for a compiled gradient pass `matrix::grad(f)` as `func`. |
| `matrix::value_and_grad(fn)` | Like `mx.value_and_grad`: `fn(std::vector<matrix>) -> matrix` becomes a function returning `{value, grads}` (one gradient per parameter); the `fn(matrix) -> matrix` overload returns `{value, grad}`. Throws `std::invalid_argument`, like MLX, if `fn` returns more than one element (`build_grad_graph` itself still seeds with `ones()`, which differentiates the sum). The returned function takes its parameters by const reference and refcounts the caller's own matrices that have no tape (so the caller can also pass them to `build_grad_graph`; a braced list `{x, y}` holds copies, so there it's the copies), so copies inside `fn` (by-value arguments, braced lists) share their buffer and a plain `matrix::of` parameter gets its gradient (`build_grad_graph` finds tapeless leaves by buffer; called directly, it needs refcounted leaves). Rebuilds the graph with `build_grad_graph` on each call; nothing is compiled. `auto [loss, grads] = matrix::value_and_grad(loss_fn)(params);` |
| `matrix::grad(fn)` | Like `mx.grad`: `value_and_grad` without the value, same two overloads. `std::vector<matrix> grads = matrix::grad(loss_fn)(params);` |
| `matrix::laplacian(fn, argnums = {})` | Returns `params -> Σ ∂²fn/∂pᵢ²` over the parameters in `argnums` (all when empty; negative indexes count from the end, out of range throws `std::out_of_range`): one reverse pass for every first derivative, then `build_grad_graph(dᵢ, pᵢ)` per parameter, so no mixed terms. `fn(std::vector<matrix>) -> matrix` returns one element; for a batch of independent points return their sum and the result is per point. Each variable must be its own parameter (x, y, z packed in one `[3]` parameter would give Hessian row sums). `matrix::laplacian(f, {0, 1, 2})({x, y, z, t})` |
| `matrix::eval(a, b, ...)` / `matrix::detach(a, b, ...)` | Static, variadic; each argument is a matrix or a `std::vector<matrix>`. `eval` encodes them all on Metal and commits once (one command buffer, not one per matrix), like `mx.eval(params, optimizer.state)`, and leaves the graphs attached. `detach` does that one `eval`, then each drops its graph and keeps its data (`releaseTape()`), so a training loop doesn't hold on to the previous step's graph and the renderer gets plain data. Built on `encode_metal(m)` (`eval_metal` without the commit) and `commit_metal()`. Distinct from the instance `eval()` (one matrix, device picked by size). |
| `optim::Adam(learning_rate, beta1=0.9, beta2=0.999, eps=1e-8, bias_correction=false)` (`AI/Optimizers.h`) | Like `mlx.optimizers.Adam` (same defaults): `optimizer.update(params, grads)` replaces `params` with new, lazy matrices and keeps its moments in `optimizer.state` (first moments, then second moments), then `matrix::eval(params, optimizer.state)`. Example: the `sine_fit` applet. |
| `matrix::multi_jit_graph_gpu(func, sample_inputs)` / `matrix::build_grad_graph(output_nodes, sample_input_nodes)` (vector overload) | Multi-input/multi-output variants of the above. |

## Buffer & Reference-Count Management

See [[MemoryManagement]] for the full ownership model this section implements.

| Method | Purpose |
|---|---|
| `begin_refcount()` | Refcounts a tapeless matrix; syncs a matrix with a tape to its tape's cache; throws on an unevaluated one. A tape matrix's counter is created only by its primitive, through `Primitive::begin_output_refcount(out)` (`protected`, primitives only). See MemoryManagement.md §3.8. |
| `shareBuffer(matrix&) const` | `a.shareBuffer(b)` puts **a's** `buffer`/`metalBuffer`/`refCount` into **b** (+1), and updates `b.tape`'s cache via `update_cache`. Direction matters. |
| `buildMetalBuffer()` | Wraps the current CPU `buffer` in an `MTLBuffer` (`newBufferWithBytesNoCopy`). |
| `releaseBuffer()` | Drops this handle's **buffer** hold (`fetch_sub`, frees on the last one) and clears `buffer`/`refCount`/`metalBuffer`. Never touches `tape`: it's used to rebind a matrix while it stays the same graph node. |
| `releaseTape()` | Drops this handle's **instance** hold on its `Primitive` (deletes it on the last one). Never touches the buffer. Internal and unchecked (the destructor calls it); user code uses `detach()`. |
| `detach()` | Keeps the data and drops the graph: evaluates first (a no-op when already evaluated), then `releaseTape()`. Works on any view, offset slices included (the buffer count keeps the allocation's start). |
| `destroyInstance()` | Releases both holds (buffer, then tape). Only caller: move assignment, before it takes over the source. |
| `matrix::copyGPUinplace(outMat, inMat, offset, exec=EncodeAndExecute)` | Copies `inMat` into `outMat` on the GPU (blit fast path when both are contiguous, else a compute-shader gather/scatter); dispatches to the type-casted variant when dtypes differ. |
| `matrix::copyGPUinplaceTypeCasted(outMat, inMat, offset, exec=EncodeAndExecute)` | GPU copy with an on-the-fly dtype cast. |
| `matrix::copyCPUinplace(outMat, inMat, offset)` | CPU equivalent of `copyGPUinplace`, with small-size fast paths (1/4/8-byte direct stores) and a `memcpy`-per-row path for the contiguous case. |
| `matrix::copyCPUinplaceTypeCasted(outMat, inMat, offset)` | CPU copy with an on-the-fly dtype cast. |

## Assignment & Misc Operators

| Method | Purpose |
|---|---|
| `operator=(matrix&&)` / `operator=(const matrix&)` | Move/copy assignment. |
| `operator=(Type value)` (templated, arithmetic types only) | Assigns a scalar value into (presumably a rank-0/element) matrix. |
| `compare_shapes(a, b)` (free function) | Returns whether two matrices have identical shapes. |

## Rendering / Media Interop

| Method | Purpose |
|---|---|
| `CopyToTexture(texture, exec=EncodeAndExecute)` | Blits the matrix's buffer into an existing `MTLTexture`. `eval()`s first, and builds a Metal wrapper if the matrix has none (e.g. it was evaluated on the CPU). |
| `ToMTLTexture(exec=EncodeAndExecute)` | Creates and returns a new `MTLTexture` from the matrix. |
| `save_as_image(path, img_type)` | Writes the matrix out as an image file. |
| `matrix::save_as_npz(std::vector<matrix> input, std::string file_path)` | Writes the matrices to one uncompressed NumPy `.npz` (`arr_0.npy`, `arr_1.npy`, ... like `np.savez`), loadable with `np.load`. Evaluates lazy inputs and packs non-contiguous ones first. Supports all dtypes (Float `<f4`, Float16 `<f2`, Int32 `<i4`, UInt32 `<u4`, Int16 `<i2`, UInt16 `<u2`, UInt8 `\|u1`). No ZIP64: throws `std::runtime_error`, before writing anything, if there are more than 65535 arrays, any array is ≥ 4 GiB, or the file would be ≥ 4 GiB. Static; it's an I/O sink, not a graph op. |
| `matrix::fromImage(path, meta_out=nullptr)` | See Core factories above — the inverse operation. |

## Friend / Free Helper Functions Declared Here

- `setBufferOrBytes(commandEncoder, tensor, index)` — binds a matrix's buffer (or inlines small scalars via `setBytes`) to a Metal compute encoder argument slot.
- `broadcast_shapes(...)` / `broadcast_shapes_matmul(...)` — see Reshaping section above.
- `dispatch_type(...)` — see Core Types above.

## Pointwise operation regression suite

`tools/matrix_ops/pointwise_tests.h`, called at the bottom of `computational_graphV2`, covers the operations above on CPU/Metal: scalar, offset/transposed, 1D/2D/3D/4D/6D/8D collapsed CPU specializations and broadcasts, empty shapes, NaN/Inf/signed zero, all 12 real dtypes, gradients, compile/execute, shared dependencies and version-driven leaf updates. The standalone run was compared to exact `mlx.core` equivalents in a temporary `test_mlx_pointwise.py` (removed after verification). Each operation has its own class derived directly from `Primitive`, with its own input members, explicit `eval_cpu` / `eval_metal` lifecycle, and separate `*_backend_cpu` / `*_backend_gpu` functions. There is no shared pointwise primitive, operation enum, runtime op switch, or `std::function` dispatch. `ElementwiseDims` is only a shape/stride descriptor stored by each independent primitive. The frontend jointly collapses all operand strides once and caches the common map for both CPU and Metal. Every CPU backend has direct 1D, 2D, 3D and 4+ loops; every GPU backend dispatches its own per-dtype 1D, 2D, 3D or 4+ Metal kernel (arange is inherently 1D). `arctan2` and `arcsin` use stride-based kernels in `ComputeShaders/Trig.metal`; the other operations have dedicated `ComputeShaders/{Floor,Greater,Less,LogicalAnd,Where,Full,Arange}.metal` files. Each operation has its own pipeline cache in `GPUManager`: atomic fast-path lookup and a per-op mutex only for first initialization. `tools/matrix_ops/gpu_pipeline_init_tests.mm` checks concurrent initialization with independent graphs. Empty outputs skip Metal allocation and dispatch.
