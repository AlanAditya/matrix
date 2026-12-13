# matrix

A lazy-evaluated, GPU-accelerated C++ matrix/tensor library for Apple platforms, inspired by MLX and JAX and built around a persistent compiled computational graph.

This is a standalone mirror of the `matrix` subsystem extracted from a larger project ([WorldOf3D](https://github.com/AlanAditya/WorldOf3D)), tracking just the files this library needs to build and run on their own.

It rests on three pillars:

1. **[Autodiff](#lazy-evaluation-and-autodiff)**: gradients are graphs too, built from each op's `vjp`/`jvp`.
2. **[Compiled ops (JIT)](#compiled-ops-jit)**: compile a function once, then use it as a single op anywhere, as often as you like.
3. **[Op fusion](#op-fusion)** (in progress): several ops of a graph run as one kernel.

## Lazy Evaluation and Autodiff

```cpp
auto f = [](matrix x) {
    return matrix::sin(x * x) * matrix::exp(x);
};
auto df = matrix::grad(f);
matrix g = df(x);
```

The function is converted into an abstract computation graph.

![Function graph](docs/images/function-graph.png)

The machinery builds the derivative graph.

![Gradient graph](docs/images/gradient-graph.png)

## Compiled ops (JIT)

```cpp
auto f = [](matrix x) {
    return matrix::sin(x * x) * matrix::exp(x);
};
auto op = matrix::jit_graph_gpu(f, matrix::zeros({1024}));   // traced and compiled once

matrix y = op(a);                // one node in y's graph
matrix z = op(op(b)) + y;        // the same compiled graph, used three times
```

![Compiled op graph](docs/images/jit-graph.png)

`f` is traced and compiled once, from a sample input that fixes the shape, dtype and strides. Calling the result doesn't trace anything: it adds a single node that runs the compiled graph, with the call's input plugged into its head and its output written straight into the call's own buffer, without copies. A large graph that uses the op in ten places holds one compiled graph and ten small nodes, not ten copies of the subgraph, so it costs less to build and less memory to keep.

- `multi_jit_graph_gpu` does the same for several inputs and outputs: one run fills every output.
- It composes with autodiff: `matrix::jit_graph_gpu(matrix::grad(f), sample)` compiles the backward graph once and reuses it every step.
- Inputs must match the sample. With `stage_io = true`, an input with other strides, or an output that can't own a node of its own, is copied instead of throwing.

## Op fusion

In progress: fusing several ops of a graph into one kernel, so a pass makes fewer GPU dispatches and keeps fewer intermediate buffers.

## Layout

| File | Role |
|---|---|
| `matrix.h` | Core `matrix` class — a node-handle in the computational graph, refcounted buffer, CPU + Metal storage, dtype/shape/broadcast metadata |
| `Matrix.mm` | `matrix` class implementation |
| `primitives.cpp` | Graph node ops (`Primitive` subclasses): CPU/Metal eval, trace building/execution, forward/reverse-mode autodiff (`jvp`/`vjp`) |
| `Mods/GPUManager.h` | Metal device/command-queue/pipeline-state management — compiles and dispatches the compute kernels |
| `Mods/Utils.h` / `Mods/Utils.mm` | Shared utility types + the `collapse_dims`/`collapse_dims_matmul`/`collapse_dims_reduce` helpers `matrix`'s broadcasting, matmul and reduction ops are built on |
| `module.modulemap` | Clang module map wiring up `@import GPUManager;` / `@import Utils;` |
| `ComputeShaders/` | Metal compute kernels (elementwise ops, broadcasting, reductions, matmul, convolution, RNG, etc.) — loaded into the app bundle at runtime by `GPUManager` |

## Building

A `CMakeLists.txt` is included, producing a static `matrix` target (Objective-C++, requires C++23 and Apple Clang's `-fmodules` for the `@import` module syntax `matrix.h`/`GPUManager.h` use). It links `Metal`, `Foundation`, `CoreGraphics`, `ImageIO`. macOS only (Apple Silicon; uses ARM NEON intrinsics).

```bash
cmake -S . -B build
cmake --build build
```

To consume from another CMake project (e.g. in CLion), `add_subdirectory(path/to/matrix)` and `target_link_libraries(your_target PRIVATE matrix)`.

The Metal kernels (`ComputeShaders/*.metal`) aren't in the static library: the build compiles them into `default.metallib` in its build folder, and `GPUManager` finds that file by itself. In an app, Xcode puts them in the bundle's `default.metallib` instead. To use another metallib, for example one that also holds your own `gpu_func` kernels, put it next to your executable as `default.metallib` or point `$MATRIX_METALLIB` at it.

## Design

- A `matrix` is an edge in the graph: it owns or shares a data buffer (CPU + optional Metal buffer) via an atomic refcount, and holds a pointer to the `Primitive` that produced it (`nullptr` for leaf/input nodes).
- A `Primitive` is a node: it stores its input matrices (sharing their underlying buffers), and implements both a CPU and a Metal (GPU) evaluation path, plus trace build/execute for the compiled-graph model and `vjp`/`jvp` for autodiff.
- The graph is built once, compiled once, and can be executed many times with minimal per-run overhead.

## Syncing

This repo is kept in sync with the source project via a one-way mirror script (`git filter-repo` + force-push), re-derived fresh from `WorldOf3D` each time — so history here reflects only commits that touched these specific files. It is not meant to be edited directly; changes should be made in the source project and re-synced.
