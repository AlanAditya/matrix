//
// Created by Aditya Dudeja on 06/06/26.
//

#include <vector>
#include <iostream>
#include <atomic>
#include "matrix.h"




static matrix ensure_graph_ready(const matrix& m) {
    if (!m.tape) {
        if (!m.buffer) {
            throw std::runtime_error("Cannot add an empty, tapeless matrix to the compute graph!");
        }
        if (!m.refCount) {
            const_cast<matrix&>(m).begin_refcount();
        }
        if (!m.metalBuffer) {
            const_cast<matrix&>(m).buildMetalBuffer();
        }
    }
    return m;
}

static const std::vector<matrix>& ensure_graph_ready(const std::vector<matrix>& v) {
    for (const auto& m : v) ensure_graph_ready(m);
    return v;
}

// A matrix can arrive at an eval_metal() with real data (buffer set) but no metalBuffer -
// e.g. a leaf someone materialized via eval_cpu() directly, whose tape->evaluated is now
// true so the recursive eval_metal() call above never runs for it. eval_cpu() deliberately
// never builds a metalBuffer (it doesn't need one), so this is the one place that has to
// notice and fix that before a kernel binds it. Called from the section of eval_metal that
// runs during compile_metal()'s COMPILE_TRACE pass (before the early-return), so the build
// happens once, not on every dispatch. Tensors small enough for setBytes (<=4096 bytes, the
// Metal cap) are left buffer-less on purpose - setBufferOrBytes() will inline them instead.
static void ensure_metal_buffer(matrix& m) {
    if (m.buffer && !m.metalBuffer) {
        size_t bytes = m.effectiveBufferSize() * dtype_size(m.type);
        if (bytes > 4096) {
            m.buildMetalBuffer();
        }
    }
}


#include <functional>
#include <typeinfo>
// int main() {}
#pragma once


class Primitive {
public:
    std::atomic<uint32_t> primitive_refCount{1};
    bool evaluated = false;
    bool traced = false;
    uint64_t version = 1;
    int64_t last_visited_pass_id = 0;
    uint8_t* out_buffer = nullptr;
    BufferCount* out_refcount = nullptr;
    id<MTLBuffer> out_metal_buffer = nil;

    
    virtual matrix* get_borrowed_input() { return nullptr; }

protected:
    // Creating a tape matrix's refCount is its primitive's job, and no one else's: only a
    // primitive's first allocation calls this, right after `out.buffer = new uint8_t[...]`.
    // matrix::begin_refcount() refuses to do it for a matrix with a tape. Protected, so only
    // primitives can call it. See .agents/MemoryManagement.md §3.8.
    static void begin_output_refcount(matrix& out) {
        out.refCount = new BufferCount(1, out.buffer);
    }
public:

    virtual ~Primitive() {
        if (out_refcount) release_hold(out_refcount);
    }

    void update_cache(uint8_t* new_buf, id<MTLBuffer> new_metal, BufferCount* new_refcount) {
        if (out_refcount == new_refcount) return;
        if (out_refcount) release_hold(out_refcount);
        out_buffer = new_buf;
        out_metal_buffer = new_metal;
        out_refcount = new_refcount;
        out_refcount->fetch_add(1, std::memory_order_relaxed);
        
    }
    
    virtual void eval_cpu(matrix& out, EvalType eval_type) = 0;
    virtual void eval_metal(matrix& out, EvalType eval_type) =0;

    virtual void clear_trace_checks() = 0;
    virtual std::vector<matrix> vjp(matrix& grad_out) = 0;
    virtual matrix jvp(std::vector<matrix>& tangents) = 0;
    virtual matrix vmap(std::function<matrix(const matrix&)> func, std::vector<int> in_axis) = 0;
    virtual std::vector<matrix> get_inputs() = 0;
    // Non-allocating input access: a reference to the primitive's own member - no vector,
    // no handle copies, no refcount traffic. Same order as get_inputs().
    virtual uint32_t num_inputs() const = 0;
    virtual matrix& input_at(uint32_t i) = 0;
    virtual bool invalidate_pass(uint64_t current_pass_id) = 0;
};

// The input gate in every eval: evaluate through `in` unless its node is already evaluated or,
// in a compile, this compile already visited it (a diamond's second parent). Compile never sets
// `evaluated`, so without the mark every parent re-walked the shared subgraph: 2^depth visits.
// The skipped parent's handle still gets the buffer: it synced with update_from_trace() first.
static bool recurse(matrix& in, EvalType t) {
    if (!in.tape || in.tape->evaluated) return false;
    if (t != EvalType::COMPILE_TRACE) return true;
    if (in.tape->last_visited_pass_id == (int64_t)compile_pass) return false;
    in.tape->last_visited_pass_id = (int64_t)compile_pass;
    return true;
}

// Unmarks every node under `m`, for a compiled graph whose run threw. clear_trace_checks() stops at a
// node that isn't evaluated, such as the one that threw, and would leave the nodes below it marked.
static void clear_after_throw(matrix& m, int64_t pass) {
    if (!m.tape || m.tape->last_visited_pass_id == pass) return;
    m.tape->last_visited_pass_id = pass;
    m.tape->evaluated = false;
    for (uint32_t i = 0; i < m.tape->num_inputs(); i++) clear_after_throw(m.tape->input_at(i), pass);
}

class SwapLeafPrimitive : public Primitive {
    
public:
    
    SwapLeafPrimitive(matrix& output) {
        out_buffer = (uint8_t*)output.buffer;
        out_metal_buffer = output.metalBuffer;
        out_refcount = output.refCount;
        if (out_refcount) out_refcount->fetch_add(1, std::memory_order_relaxed);
    }

    void eval_cpu(matrix &out, EvalType eval_type) override { evaluated = true; }
    void eval_metal(matrix &out, EvalType eval_type) override { evaluated = true; }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return { grad_out };
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return matrix::scalar(1.0f);

    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {};
    }
    uint32_t num_inputs() const override { return 0; }
    matrix& input_at(uint32_t i) override { throw std::out_of_range("primitive has no inputs"); }
    
};

class ConvolvePrimitive : public Primitive {
public:
    matrix input;
    matrix kernel;
    std::vector<int> padding;        // low side; the kernels only ever need this one
    std::vector<int> padding_hi;     // high side; only sets the output shape, kept to rebuild the conv (jvp)
    std::vector<int> stride;
    std::vector<int> dilation_lhs;   // input dilation: (l - 1) zeros between input samples
    std::vector<int> dilation_rhs;   // kernel dilation: (d - 1) gaps between kernel taps
    int groups;
    int flip;                        // 1 = true convolution (kernel read back to front); int so it goes straight to Metal

    ConvolvePrimitive(const matrix& input, const matrix& kernel, const std::vector<int>& padding, const std::vector<int>& padding_hi, const std::vector<int>& stride, const std::vector<int>& dilation_lhs, const std::vector<int>& dilation_rhs, int groups, bool flip)
        : input(ensure_graph_ready(input)), kernel(ensure_graph_ready(kernel)), padding(padding), padding_hi(padding_hi), stride(stride), dilation_lhs(dilation_lhs), dilation_rhs(dilation_rhs), groups(groups), flip(flip ? 1 : 0) {
    }

    void eval_cpu(matrix& out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); }
        kernel.update_from_trace();
        if (recurse(kernel, eval_type)) { kernel.tape->eval_cpu(kernel, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}

        if (input.dims == 3) {
            input.conv1d_cpu(kernel, out);
        } else if (input.dims == 4) {
            input.conv2d_cpu(kernel, out);
        } else if (input.dims == 5) {
            input.conv3d_cpu(kernel, out);
        } else {
            input.conv_cpu(kernel, out);
        }
    }

    void eval_metal(matrix& out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        kernel.update_from_trace();
        if (recurse(kernel, eval_type)) { kernel.tape->eval_metal(kernel, eval_type); } else {
            ensure_metal_buffer(kernel);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) return;
        
        if (input.dims == 3) {
            input.conv1d_gpu(kernel, out);
        } else if (input.dims == 4) {
            input.conv2d_gpu(kernel, out);
        } else if (input.dims == 5) {
            input.conv3d_gpu(kernel, out);
        } else {
            input.conv_gpu(kernel, out);
        }
        evaluated = true;   // last: the backend can throw
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        // conv is bilinear, so d(conv(x, w)) = conv(dx, w) + conv(x, dw).
        // matrix::conv builds the same ConvolvePrimitive as conv1d/2d/3d; eval picks the kernel by dims.
        matrix::ConvPadding pad{padding, padding_hi};
        return matrix::conv(tangents[0], kernel, stride, pad, dilation_rhs, dilation_lhs, groups, flip) + matrix::conv(input, tangents[1], stride, pad, dilation_rhs, dilation_lhs, groups, flip);
    }

    // MLX's group_transpose. A plain transpose can't give the gradient conv a full-size channel axis
    // when groups > 1, so split axis `group_dim` into [groups, n / groups], swap ax_a and ax_b, then
    // merge the groups axis into the one after it. The kernel [O, K..., I/G] becomes [I, K..., O/G].
    matrix group_transpose(const matrix& x, int group_dim, int ax_a, int ax_b) const {
        if (groups == 1) return x.swapaxes(0, -1);
        if (group_dim < 0) group_dim += x.dims;
        std::vector<size_m> split(x.shape(), x.shape() + x.dims);
        split.insert(split.begin() + group_dim, (size_m)groups);
        split[group_dim + 1] /= groups;
        return x.reshape(split).swapaxes(ax_a, ax_b).flatten(group_dim, group_dim + 1);
    }

    // As MLX's Convolution::vjp: each gradient is itself a conv, with stride and dilation roles swapped.
    std::vector<matrix> vjp(matrix& grad_out) override {
        int N = (int)input.dims - 2;
        auto dilate = [](int n, int d) { return (n - 1) * d + 1; };
        std::vector<int> in_lo(N), in_hi(N), wt_hi(N);
        for (int i = 0; i < N; i++) {
            int in_size = dilate((int)input.shape()[i + 1], dilation_lhs[i]);
            int out_size = dilate((int)grad_out.shape()[i + 1], stride[i]);
            int wt_size = dilate((int)kernel.shape()[i + 1], dilation_rhs[i]);
            in_lo[i] = wt_size - padding[i] - 1;
            in_hi[i] = in_size - out_size + padding[i];
            wt_hi[i] = out_size - in_size + wt_size - padding[i] - 1;
        }

        // Negative padding needs no clamp-and-slice as in MLX: conv crops the dilated input itself.
        matrix grad_input = matrix::conv(grad_out, group_transpose(kernel, 0, 1, -1), dilation_lhs, matrix::ConvPadding{in_lo, in_hi}, dilation_rhs, stride, groups, !flip);

        matrix grad_kernel = matrix::conv(group_transpose(input, -1, 0, -1), grad_out.swapaxes(0, -1), dilation_rhs, matrix::ConvPadding{padding, wt_hi}, stride, dilation_lhs, groups, false);
        if (flip) {
            for (int i = 1; i <= N; i++) {
                int n = (int)grad_kernel.shape()[i];
                grad_kernel = grad_kernel.take(matrix::linespace(n - 1, 0, (size_t)n, dtype::Int32), i);
            }
        }
        return {grad_input, grad_kernel.swapaxes(0, -1)};
    }

    matrix* get_borrowed_input() override {
        return nullptr;
    }

    // Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }
        if (kernel.tape) {
            if (kernel.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (kernel.tape->version > this->version) inv = true;
            new_version = std::max(kernel.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) input.tape->clear_trace_checks();
        if (kernel.tape && kernel.tape->evaluated) kernel.tape->clear_trace_checks();
    }
    
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }

    std::vector<matrix> get_inputs() override {
        return {input, kernel};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? input : kernel; }
};

class AdditionPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~AdditionPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;
    bool dims_collapsed = false;

    AdditionPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    AdditionPrimitive(const matrix& a, const matrix& b, CollapsedDims_3 collapsed_dims_3) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) , collapsed_dims_3(collapsed_dims_3) {
        dims_collapsed = true;
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}

        a.add_cpu_brodcasted(b, out, eval_type);

    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {
            evaluated = true;
        }
        a.add_gpu_brodcasted(b, out, eval_type);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, b, c are vectors (a+b)=>c soo J = (dc/da, dc/db) and for addition its 1 so J = (1, 1)
        return {grad_out.unbroadcast_shape(a.shape(), a.dims), grad_out.unbroadcast_shape(b.shape(), b.dims)};
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a+b)=>c soo J = (dc/da, dc/db) and for addition its 1 so J = (1, 1)
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so da/.. + db/...
        matrix total_derivative = tangents[0] + tangents[1];
        return total_derivative;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {a, b};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

class SubtractionPrimitive : public Primitive {
    public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~SubtractionPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;
    bool dims_collapsed = false;

    SubtractionPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        a.subtract_cpu_brodcasted(b, out, eval_type);
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        a.subtract_gpu_brodcasted(b, out, eval_type);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, b, c are vectors (a-b)=>c soo J = (dc/da, dc/db) and for subtraction its 1, -1 so J = (1, -1)
        return {grad_out.unbroadcast_shape(a.shape(), a.dims), grad_out.unbroadcast_shape(b.shape(), b.dims) * -1.0f};
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a+b)=>c soo J = (dc/da, dc/db) and for subtraction its 1 so J = (1, 1)
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so da/.. - db/...
        matrix total_derivative = tangents[0] - tangents[1];
        return total_derivative;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {a, b};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

class MultiplicationPrimitive : public Primitive {
    public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~MultiplicationPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;
    bool dims_collapsed = false;
    MultiplicationPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        a.multiply_cpu_brodcasted(b, out, eval_type);
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }

        if (evaluated) {return;} else {
            evaluated = true;
        }

        a.multiply_gpu_brodcasted(b, out, eval_type);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, b, c are vectors (a*b)=>c soo J = (b * dc/da, a * dc/db)
        matrix grad_a_full = grad_out * b;
        matrix grad_b_full = grad_out * a;

        return {grad_a_full.unbroadcast_shape(a.shape(), a.dims), grad_b_full.unbroadcast_shape(b.shape(), b.dims)};
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a*b)=>c soo J = (b * dc/da, a * dc/db)
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so b*  da/.. + a * db/...
        matrix total_derivative = b * tangents[0] + a * tangents[1];
        return total_derivative;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {a, b};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

class DivisionPrimitive : public Primitive {
    public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~DivisionPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;
    bool dims_collapsed = false;

    DivisionPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        a.divide_cpu_brodcasted(b, out, eval_type);
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        a.divide_gpu_brodcasted(b, out, eval_type);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, b, c are vectors (a/b)=>c soo J = (dc/da * 1/b, dc/db * a * 1/b^2)
        matrix grad_a_full = grad_out / b;
        matrix grad_b_full = grad_out * matrix::scalar(-1, a.type) * a / (b * b);

        return {grad_a_full.unbroadcast_shape(a.shape(), a.dims), grad_b_full.unbroadcast_shape(b.shape(), b.dims)};
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a/b)=>c soo J = (b * dc/da - a * dc/db)/b^2
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so (b * dc/da - a * dc/db)/b^2
        matrix total_derivative = (b * tangents[0] - a * tangents[1]) / (b * b);
        return total_derivative;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {a, b};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

//using size_m = uint32;
//constexpr int SBO_MAX_DIMS = 3;
//union array_descriptor {
//    size_m inline_buffer[SBO_MAX_DIMS * 2]; // For dims <= 3
//    SharedArrayDescriptor* shared_arr_desc;  // For dims > 3
//};

class StackPrimitive : public Primitive {
public:
    std::vector<matrix> inputs;
    int axis;
    StackPrimitive(const std::vector<matrix>& stack, const int axis) : inputs(ensure_graph_ready(stack)), axis(axis) {
        for (matrix& a : inputs) {
        }
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        for (size_t i = 0; i < inputs.size(); i++) {
            inputs[i].update_from_trace();
            if (recurse(inputs[i], eval_type)) { inputs[i].tape->eval_cpu(inputs[i], eval_type); }
        }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        matrix::stack(inputs, out, axis, ExecutionDevice::CPU);
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        for (size_t i = 0; i < inputs.size(); i++) {
            inputs[i].update_from_trace();
            if (recurse(inputs[i], eval_type)) { inputs[i].tape->eval_metal(inputs[i], eval_type); } else {
                ensure_metal_buffer(inputs[i]);
            }
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        matrix::stack(inputs, out, axis, ExecutionDevice::METAL);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da, dc/db) and for addition its 1 so J = (1, 1)
        std::vector<matrix> grad_vec;
        grad_vec.reserve(inputs.size());
        for (int i = 0; i < inputs.size(); i++) {
            grad_vec.push_back(grad_out.slice(i, axis));
        }
        return grad_vec;
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da, dc/db) and for stack we just need to stack the derivative
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so (da/.. , db/...)
        matrix total_derivative(tangents[0].dims + 1, tangents[0].type);
        matrix::stack(tangents,total_derivative, axis);
        return total_derivative;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        for (size_t i = 0; i < inputs.size(); i++) {
            if (inputs[i].tape) {
                if (inputs[i].tape->invalidate_pass(current_pass_id)) { inv = true; }
                if (inputs[i].tape->version > this->version) inv = true;
                new_version = std::max(inputs[i].tape->version, new_version);
            }
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        for (size_t i = 0; i < inputs.size(); i++) {
            if (inputs[i].tape && inputs[i].tape->evaluated) {inputs[i].tape->clear_trace_checks(); }
        }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return inputs;
    }
    uint32_t num_inputs() const override { return (uint32_t)inputs.size(); }
    matrix& input_at(uint32_t i) override { return inputs[i]; }
};

class ComplexPrimitive : public Primitive {
public:
    matrix re;
    matrix im;

    ComplexPrimitive(const matrix& re, const matrix& im) : re(ensure_graph_ready(re)), im(ensure_graph_ready(im)) {
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        re.update_from_trace();
        if (recurse(re, eval_type)) { re.tape->eval_cpu(re, eval_type); }
        im.update_from_trace();
        if (recurse(im, eval_type)) { im.tape->eval_cpu(im, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}

        matrix::complex_backend(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        re.update_from_trace();
        if (recurse(re, eval_type)) { re.tape->eval_metal(re, eval_type); } else {
            ensure_metal_buffer(re);
        }
        im.update_from_trace();
        if (recurse(im, eval_type)) { im.tape->eval_metal(im, eval_type); } else {
            ensure_metal_buffer(im);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else { evaluated = true; }
        matrix::complex_backend(out, ExecutionDevice::METAL);
    }

    // JAX's rule (no conjugate, like Multiplication's grad_out * b): re gets real(g), im gets -imag(g).
    std::vector<matrix> vjp(matrix& grad_out) override {
        return {matrix::real(grad_out), -1.0f * matrix::imag(grad_out)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        return matrix::complex(tangents[0], tangents[1]);
    }
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (re.tape) {
            if (re.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (re.tape->version > this->version) inv = true;
            new_version = std::max(re.tape->version, new_version);
        }
        if (im.tape) {
            if (im.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (im.tape->version > this->version) inv = true;
            new_version = std::max(im.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (re.tape && re.tape->evaluated) { re.tape->clear_trace_checks(); }
        if (im.tape && im.tape->evaluated) { im.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {re, im}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? re : im; }
};

// real(z) / imag(z): a view, written like SlicePrimitive. The Float output has z's shape with every
// stride doubled and starts `offset` floats into z (0 = real, 1 = imaginary).
class ComplexPartPrimitive : public Primitive {
public:
    matrix* get_borrowed_input() override { return &input; }
    matrix input;
    size_t offset;
    ComplexPartPrimitive(const matrix& input_mat, size_t part) : input(ensure_graph_ready(input_mat)), offset(part) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else if (input.buffer) {
                out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Compare against where the view starts (input + offset), not the parent's base.
        if (out.buffer != (uint8_t*)input.buffer + offset * dtype_size(out.type)) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            out.refCount->fetch_add(1);
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else if (input.buffer) {
                out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // A view never builds a wrapper: it inherits the parent's (see .agents/MemoryManagement.md,
        // "Transient (view) primitives"). real() has offset 0, so the rebind below never fires for it.
        if (out.metalBuffer != input.metalBuffer) {
            out.metalBuffer = input.metalBuffer;
            out.tape->out_metal_buffer = out.metalBuffer;
        }
        if (out.buffer != (uint8_t*)input.buffer + offset * dtype_size(out.type)) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            out.refCount->fetch_add(1);
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    }

    // JAX's rules: real takes g to complex(g, 0), imag takes g to complex(0, -g).
    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix zero = matrix::zeros(std::vector<size_m>(grad_out.shape(), grad_out.shape() + grad_out.dims), dtype::Float);
        if (offset == 0) return {matrix::complex(grad_out, zero)};
        return {matrix::complex(zero, -1.0f * grad_out)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        return offset == 0 ? matrix::real(tangents[0]) : matrix::imag(tangents[0]);
    }
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {input}; }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class ConcatPrimitive : public Primitive {
public:
    std::vector<matrix> inputs;
    int axis;
    ConcatPrimitive(const std::vector<matrix>& stack, const int axis) : inputs(ensure_graph_ready(stack)), axis(axis) {
        for (matrix& a : inputs) {
        }
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        for (size_t i = 0; i < inputs.size(); i++) {
            inputs[i].update_from_trace();
            if (recurse(inputs[i], eval_type)) { inputs[i].tape->eval_cpu(inputs[i], eval_type); }
        }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        matrix::concat(inputs, out, axis, ExecutionDevice::CPU);
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        for (size_t i = 0; i < inputs.size(); i++) {
            inputs[i].update_from_trace();
            if (recurse(inputs[i], eval_type)) { inputs[i].tape->eval_metal(inputs[i], eval_type); } else {
                ensure_metal_buffer(inputs[i]);
            }
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        matrix::concat(inputs, out, axis, ExecutionDevice::METAL);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da, dc/db) and for addition its 1 so J = (1, 1)
        std::vector<matrix> grad_vec;
        grad_vec.reserve(inputs.size());
        size_m index = 0;
        for (int i = 0; i < inputs.size(); i++) {
            grad_vec.push_back(grad_out.slice(R(index, index + inputs[i].shape()[axis]), axis));
            index += inputs[i].shape()[axis];
        }
        return grad_vec;
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da, dc/db) and for stack we just need to stack the derivative
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so (da/.. , db/...)
        return matrix::concat(tangents, axis);;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        for (size_t i = 0; i < inputs.size(); i++) {
            if (inputs[i].tape) {
                if (inputs[i].tape->invalidate_pass(current_pass_id)) { inv = true; }
                if (inputs[i].tape->version > this->version) inv = true;
                new_version = std::max(inputs[i].tape->version, new_version);
            }
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        for (size_t i = 0; i < inputs.size(); i++) {
            if (inputs[i].tape && inputs[i].tape->evaluated) {inputs[i].tape->clear_trace_checks(); }
        }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return inputs;
    }
    uint32_t num_inputs() const override { return (uint32_t)inputs.size(); }
    matrix& input_at(uint32_t i) override { return inputs[i]; }
};


class SlicePrimitive : public Primitive {
public:
    matrix* get_borrowed_input() override { return &input; }
    matrix input;
    array_descriptor slice_desc;
    std::vector<size_m> slice_indices;
    std::vector<size_m> unsqeeze_mask;
    size_t slice_size;
    size_t offset;
    SlicePrimitive(const matrix& input_mat, array_descriptor& input_slice_desc, const std::vector<size_m>& input_slice_indices, const std::vector<size_m>& input_unsqueeze_mask, size_t input_slice_size, size_t input_offset ):
    input(ensure_graph_ready(input_mat)),
    slice_desc(input_slice_desc),
    slice_indices(input_slice_indices),
    unsqeeze_mask(input_unsqueeze_mask),
    slice_size(input_slice_size),
    offset(input_offset) {}
    
    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else if (input.buffer) {
                out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
                // out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Compare against where the slice actually starts: comparing with the parent's base made
        // this fire on every pass for any non-zero offset.
        if (out.buffer != (uint8_t*)input.buffer + offset * dtype_size(out.type)) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            out.refCount->fetch_add(1);

            // update_cache() releases the reference the cache already held before taking the
            // new one; assigning the cache fields directly leaked one reference per rebind.
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else if (input.buffer) {
                out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Slice is a view: it never builds a wrapper of its own, it inherits the parent's. When the
        // graph was last run on the CPU, `out` already has memory (so the branch above is skipped)
        // but no wrapper, while the parent has only just built one earlier in this DFS - pass it
        // down. A zero-offset slice depends on this: the rebind block below never fires for it.
        // COMPILE does the handoff; on EXECUTE the pointers already match, so this is a no-op.
        // See .agents/MemoryManagement.md, "Transient (view) primitives".
        if (out.metalBuffer != input.metalBuffer) {
            out.metalBuffer = input.metalBuffer;
            out.tape->out_metal_buffer = out.metalBuffer;
        }
        // Compare against where the slice actually starts: comparing with the parent's base made
        // this fire on every pass for any non-zero offset.
        if (out.buffer != (uint8_t*)input.buffer + offset * dtype_size(out.type)) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer + offset * dtype_size(out.type);
            // Deliberately the parent's wrapper, which starts at the parent's base - not at the
            // slice. Only `buffer` carries the offset; setBufferOrBytes() recovers the offset at
            // bind time as (buffer - [metalBuffer contents]), so a view never needs its own wrapper.
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            out.refCount->fetch_add(1);

            // update_cache() releases the reference the cache already held before taking the
            // new one; assigning the cache fields directly leaked one reference per rebind.
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a is vectors a[.., .., ...]=>c soo J = (dc/da, dc/db) = Identity padded with zeros for the orignal matrix values that were'nt in the slice
        // offset = ind[0] * strides[0] + ind[1] * strides[1] ... + ind[n-1] * strides[n-1];
        // A graph node: grad_out (with any indexed axes put back) placed at slice_indices inside
        // zeros shaped like the input. (This used to call pad's backend instead of a frontend, so
        // no node was made and the kernel was encoded against grad_out's unallocated buffer.)
        matrix placed = grad_out.unsqueeze(unsqeeze_mask.data(), unsqeeze_mask.size());
        return {placed.pad_range_normalised(slice_indices, input.shape(), matrix::scalar(0, grad_out.type))};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a are vectors a[.., .., ...]=>c soo J = (dc/da, dc/db)=>J=(1, 1) and only return the slice of the incoming derivative
        return tangents[0].slice(slice_desc, slice_indices, unsqeeze_mask, offset);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }
        
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class SliceAssignPrimitive : public Primitive {
public:
    matrix input;
    matrix rhs;
    array_descriptor slice_desc;
    std::vector<size_m> slice_indices;
    size_t slice_size;
    size_t offset;

    SliceAssignPrimitive(matrix& input_mat, const matrix& rhs_mat, array_descriptor& input_slice_desc, std::vector<size_m>& input_slice_indices, size_t input_slice_size, size_t input_offset )
        : input(ensure_graph_ready(input_mat)), rhs(ensure_graph_ready(rhs_mat)), slice_desc(input_slice_desc), slice_indices(input_slice_indices), slice_size(input_slice_size), offset(input_offset) {
        if (input.buffer) input.begin_refcount();
        if (rhs.buffer) rhs.begin_refcount();
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); }
        rhs.update_from_trace();
        if (recurse(rhs, eval_type)) { rhs.tape->eval_cpu(rhs, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        matrix::copyCPUinplace(out, input, 0);
        
        matrix out_sliced = matrix(out.dims, out.type);
        out_sliced.set_array_desc(slice_desc);
        out_sliced.total_size = out_sliced.accumul(0, out_sliced.dims);
        out_sliced.flags |= NON_OWNERSHIP_FLAG | NON_CONTIGUOUS_FLAG;
        out_sliced.buffer = out.buffer;
        
        matrix::copyCPUinplace(out_sliced, rhs, offset);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        rhs.update_from_trace();
        if (recurse(rhs, eval_type)) { rhs.tape->eval_metal(rhs, eval_type); } else {
            ensure_metal_buffer(rhs);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        matrix::copyGPUinplace(out, input, 0, Execution::Encode);
        
        matrix out_sliced = matrix(out.dims, out.type);
        out_sliced.set_array_desc(slice_desc);
        out_sliced.total_size = out_sliced.accumul(0, out_sliced.dims);
        out_sliced.flags |= NON_OWNERSHIP_FLAG | NON_CONTIGUOUS_FLAG;
        out_sliced.buffer = out.buffer;
        out_sliced.metalBuffer = out.metalBuffer;
        
        matrix::copyGPUinplace(out_sliced, rhs, offset, Execution::Encode);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix dc_dlhs = grad_out.slice_assign(slice_desc, slice_indices, offset, matrix::scalar(0.0f, input.type));
        matrix dc_drhs = grad_out.slice(slice_desc, slice_indices, {}, offset);
        return {dc_dlhs, dc_drhs};
    }
    
    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0].slice_assign(slice_desc, slice_indices, offset, tangents[1]);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }
        if (rhs.tape) {
            if (rhs.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (rhs.tape->version > this->version) inv = true;
            new_version = std::max(rhs.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }

    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) input.tape->clear_trace_checks();
        if (rhs.tape && rhs.tape->evaluated) rhs.tape->clear_trace_checks();
    }

    matrix* get_borrowed_input() override { return nullptr; }
    
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {input, rhs}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? input : rhs; }
};

// Where an axis max/min came from: 1/k at each of the k elements equal to the extremum
// (extremum has keepdims shape, so it broadcasts back along axis), 0 elsewhere.
static matrix extremum_weights(const matrix& input, const matrix& extremum, int axis) {
    matrix mask = matrix::equal(input, extremum);
    return mask / mask.sum(axis, true);
}

class MaxReductionPrimitive : public Primitive {
public:
    matrix input;
    int axis;
    bool keepdims;
    
    CollapsedDims_2 collapsed_dims;
    bool has_collapsed_dims = false;

    MaxReductionPrimitive(matrix& input_mat, int input_axis, bool input_keepdims) 
        : input(input_mat), axis(input_axis), keepdims(input_keepdims) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.max(out, axis, keepdims, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) return;
        input.max(out, axis, keepdims, ExecutionDevice::METAL);
        evaluated = true;   // last: the backend can throw
    }
    // The gradient flows only to the element(s) that were the max, split evenly between
    // ties (as in MLX). The max is recomputed with keepdims so it broadcasts back along axis.
    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix g = keepdims ? grad_out : grad_out.unsqueeze(axis);
        return { extremum_weights(input, input.max(axis, true), axis) * g };
    }

    // The tangent at the max's position (averaged over ties).
    matrix jvp(std::vector<matrix>& tangents) override {
        return (extremum_weights(input, input.max(axis, true), axis) * tangents[0]).sum(axis, keepdims);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return { input };
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class MinReductionPrimitive : public Primitive {
public:
    matrix input;
    int axis;
    bool keepdims;
    
    CollapsedDims_2 collapsed_dims;
    bool has_collapsed_dims = false;

    MinReductionPrimitive(matrix& input_mat, int input_axis, bool input_keepdims) 
        : input(input_mat), axis(input_axis), keepdims(input_keepdims) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.min(out, axis, keepdims, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) return;
        input.min(out, axis, keepdims, ExecutionDevice::METAL);
        evaluated = true;   // last: the backend can throw
    }
    // The gradient flows only to the element(s) that were the min, split evenly between
    // ties (as in MLX). The min is recomputed with keepdims so it broadcasts back along axis.
    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix g = keepdims ? grad_out : grad_out.unsqueeze(axis);
        return { extremum_weights(input, input.min(axis, true), axis) * g };
    }

    // The tangent at the min's position (averaged over ties).
    matrix jvp(std::vector<matrix>& tangents) override {
        return (extremum_weights(input, input.min(axis, true), axis) * tangents[0]).sum(axis, keepdims);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return { input };
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }

};

// Broadcasted elementwise a == b -> 1/0 in the promoted dtype. Owning node. The inputs are
// already cast to the output dtype by matrix::equal (Phase 1); the backend is
// matrix::equal_backend (Phase 3). A comparison has no gradient.
class EqualPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    CollapsedDims_3 collapsed_dims_3;       // stridesA = a, stridesB = b, stridesC = result
    std::vector<size_m> out_shape;          // for the (zero) tangent in jvp

    EqualPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {}
    ~EqualPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}

        matrix::equal_backend(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else { evaluated = true; }

        matrix::equal_backend(out, ExecutionDevice::METAL);
    }

    // Piecewise constant: zero gradient to both inputs.
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<size_m> a_shape(a.shape(), a.shape() + a.dims);
        std::vector<size_m> b_shape(b.shape(), b.shape() + b.dims);
        return {matrix::zeros(a_shape, a.type), matrix::zeros(b_shape, b.type)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        return matrix::zeros(out_shape, a.type);
    }

    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

// matrix::C(n, r): broadcasted elementwise binomial coefficient nCr. See matrix::C_backend.
class CombinationPrimitive : public Primitive {
public:
    matrix n;
    matrix r;
    BroadcastDescriptor* desc_n = nullptr;
    BroadcastDescriptor* desc_r = nullptr;
    CollapsedDims_3 collapsed_dims_3;       // stridesA = n, stridesB = r, stridesC = result
    std::vector<size_m> out_shape;          // for the (zero) tangent in jvp

    CombinationPrimitive(const matrix& n, const matrix& r) : n(ensure_graph_ready(n)), r(ensure_graph_ready(r)) {}
    ~CombinationPrimitive() {
        if (desc_n) BroadcastDescriptor::destroy(desc_n);
        if (desc_r) BroadcastDescriptor::destroy(desc_r);
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        n.update_from_trace();
        if (recurse(n, eval_type)) { n.tape->eval_cpu(n, eval_type); }
        r.update_from_trace();
        if (recurse(r, eval_type)) { r.tape->eval_cpu(r, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}

        matrix::C_backend(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        n.update_from_trace();
        if (recurse(n, eval_type)) { n.tape->eval_metal(n, eval_type); } else {
            ensure_metal_buffer(n);
        }
        r.update_from_trace();
        if (recurse(r, eval_type)) { r.tape->eval_metal(r, eval_type); } else {
            ensure_metal_buffer(r);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is n no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) return;

        matrix::C_backend(out, ExecutionDevice::METAL);
        evaluated = true;   // last: the backend can throw
    }

    // nCr is only defined on integers (inputs are truncated), so it is piecewise constant:
    // zero gradient to both inputs, like equal.
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<size_m> n_shape(n.shape(), n.shape() + n.dims);
        std::vector<size_m> r_shape(r.shape(), r.shape() + r.dims);
        return {matrix::zeros(n_shape, n.type), matrix::zeros(r_shape, r.type)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        return matrix::zeros(out_shape, n.type);
    }

    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (n.tape) {
            if (n.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (n.tape->version > this->version) inv = true;
            new_version = std::max(n.tape->version, new_version);
        }
        if (r.tape) {
            if (r.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (r.tape->version > this->version) inv = true;
            new_version = std::max(r.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (n.tape && n.tape->evaluated) { n.tape->clear_trace_checks(); }
        if (r.tape && r.tape->evaluated) { r.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {n, r}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? n : r; }
};

class MaxPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~MaxPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;
    bool dims_collapsed = false;

    MaxPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    MaxPrimitive(const matrix& a, const matrix& b, CollapsedDims_3 collapsed_dims_3) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)), collapsed_dims_3(collapsed_dims_3) {
        dims_collapsed = true;
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}

        a.max(b, out, ExecutionDevice::CPU);
    }
    
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else { evaluated = true; }
        a.max(b, out, ExecutionDevice::METAL);
    }

    // Each element's gradient goes to whichever input was the max. On ties it goes to b, as in
    // MLX (a's mask is a > b). b's mask is b == max(a, b), a's is the complement.
    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix mask_b = matrix::equal(b, matrix::max(a, b));
        matrix mask_a = 1.0f - mask_b;
        return {(grad_out * mask_a).unbroadcast_shape(a.shape(), a.dims),
                (grad_out * mask_b).unbroadcast_shape(b.shape(), b.dims)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        matrix mask_b = matrix::equal(b, matrix::max(a, b));
        return tangents[0] * (1.0f - mask_b) + tangents[1] * mask_b;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

class MinPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~MinPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;
    bool dims_collapsed = false;

    MinPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    MinPrimitive(const matrix& a, const matrix& b, CollapsedDims_3 collapsed_dims_3) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)), collapsed_dims_3(collapsed_dims_3) {
        dims_collapsed = true;
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}

        a.min(b, out, ExecutionDevice::CPU);
    }
    
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else { evaluated = true; }
        a.min(b, out, ExecutionDevice::METAL);
    }

    // Each element's gradient goes to whichever input was the min. On ties it goes to b, as in
    // MLX (a's mask is a < b). b's mask is b == min(a, b), a's is the complement.
    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix mask_b = matrix::equal(b, matrix::min(a, b));
        matrix mask_a = 1.0f - mask_b;
        return {(grad_out * mask_a).unbroadcast_shape(a.shape(), a.dims),
                (grad_out * mask_b).unbroadcast_shape(b.shape(), b.dims)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        matrix mask_b = matrix::equal(b, matrix::min(a, b));
        return tangents[0] * (1.0f - mask_b) + tangents[1] * mask_b;
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

class SumPrimitive : public Primitive {
public:
    matrix input;
    int axis;
    bool NoRed;
    
    CollapsedDims_2 collapsed_dims;
    bool has_collapsed_dims = false;

    SumPrimitive(matrix& input_mat, int input_axis, bool input_NoRed): input(input_mat), axis(input_axis), NoRed (input_NoRed) {
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}

        input.sum(out, axis, NoRed, ExecutionDevice::CPU);
        
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) return;

        input.sum(out, axis, NoRed, ExecutionDevice::METAL);
        evaluated = true;   // last: the backend can throw
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, are vectors (a)=>c soo J = (dc/da) and for sum its 1 so J = (1, 1)
        // we need to unsqueeze the back prop of gradients if we squeezed the forward flow of data;
        matrix g = NoRed ? grad_out : grad_out.unsqueeze(axis);
        g = g.broadcast_toV2(input.shape(), input.dims);
        return {g};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da, dc/db) and for stack we just need to stack the derivative
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so (da/.. , db/...)

        return tangents[0].sum(axis, NoRed);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return { input };
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class PaddingPrimitive : public Primitive {
public:
    matrix input;
    matrix value;
    size_t offset;
    std::vector<size_m> padding_range;
    std::vector<size_m> out_shape;
    PaddingPrimitive(const matrix& input_mat, const matrix& input_value, size_t input_offset, const std::vector<size_m>& input_padding_range, const const std::vector<size_m>& output_shape): input(input_mat),
        // The fill takes the padded matrix's dtype here, so pad_backend only ever copies elements.
        value(input_value.type == input_mat.type ? input_value : input_value.astype(input_mat.type)),
        offset(input_offset), padding_range(input_padding_range), out_shape(output_shape) {
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        value.update_from_trace();
        if (recurse(value, eval_type)) { value.tape->eval_cpu(value, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}

        input.pad_backend(padding_range, out, value, ExecutionDevice::CPU);

    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        value.update_from_trace();
        if (recurse(value, eval_type)) { value.tape->eval_metal(value, eval_type); } else {
            ensure_metal_buffer(value);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}

        input.pad_backend(padding_range, out, value, ExecutionDevice::METAL);

    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, c are vectors (padding ... a .. padding)=>c soo J = (dc/da, dc/db) and for addition its 1 so J = (1, 1)
        matrix grad_sliced = grad_out.slice(input.array_desc, padding_range, {}, offset);
        // One gradient per get_inputs() entry: value fills every cell outside the slice, so its
        // gradient is grad_out summed over those cells. (Returning only input's made
        // build_grad_graph read past the end of this vector, a garbage matrix it then copied.)
        matrix grad_value = grad_out.sum() - grad_sliced.sum();
        return { grad_sliced, grad_value };
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da, dc/db) and for stack we just need to stack the derivative
        // tangents are coming from the inputs so tangents are {da/.., db/...}
        // we need to find the total derivative of c so (da/.. , db/...)

        return tangents[0].pad(padding_range, value);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }
        if (value.tape) {
            if (value.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (value.tape->version > this->version) inv = true;
            new_version = std::max(value.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }
        if (value.tape && value.tape->evaluated) {value.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input, value};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? input : value; }
};

class BrodcastPrimitive : public Primitive {
public:
    matrix* get_borrowed_input() override { return &input; }
    matrix input;
    array_descriptor brodcast_desc;
    size_t broadcasted_dims;
    BrodcastPrimitive(matrix& input_mat, array_descriptor input_brodcast_desc, size_t input_broadcasted_dims): input(ensure_graph_ready(input_mat)), brodcast_desc(input_brodcast_desc), broadcasted_dims(input_broadcasted_dims) {
        brodcast_desc.retain(broadcasted_dims);
    }
    // Balances the retain() in the constructor. array_descriptor is a union with no
    // destructor, so nothing else gives back this primitive's hold on the heap
    // SharedArrayDescriptor (dims > SBO_MAX_DIMS); without this it leaked one per node.
    ~BrodcastPrimitive() {
        brodcast_desc.release(broadcasted_dims);
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (out.buffer != (uint8_t*)input.buffer) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
            // out.tape->out_buffer = (uint8_t*)out.buffer;
            // out.tape->out_metal_buffer = out.metalBuffer;
            // out.tape->out_refcount = out.refCount;
            // out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // View: never builds a wrapper of its own, inherits the parent's. On a graph last run on the
        // CPU, `out` already has memory (allocation branch skipped) but no wrapper, while the parent
        // has only just built one earlier in this DFS - pass it down (see SlicePrimitive). COMPILE
        // does the handoff; on EXECUTE the pointers already match, so this is a no-op.
        // See .agents/MemoryManagement.md, "Transient (view) primitives".
        if (out.metalBuffer != input.metalBuffer) {
            out.metalBuffer = input.metalBuffer;
            out.tape->out_metal_buffer = out.metalBuffer;
        }
        if (out.buffer != (uint8_t*)input.buffer) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);
            
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
            // out.tape->out_buffer = (uint8_t*)out.buffer;
            // out.tape->out_metal_buffer = out.metalBuffer;
            // out.tape->out_refcount = out.refCount;
            // out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a, c are vectors a=>c,  soo J = (dc/da) and as we didnt modify the data we just duplicated it so we need to sum the derivative of the duplications
        return {grad_out.unbroadcast_shape(input.shape(), input.dims)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a, b, c are vectors (a,b)=>c soo J = (dc/da) and for broadcast we didnt modify the data we just duplicated it so we need to duplicate the derivative so it can flow down / forward;
        // tangents are coming from the inputs so tangents are {da/..,} so we need to broadcast them.
        return tangents[0].broadcast_toV2((broadcasted_dims < SBO_MAX_DIMS ? brodcast_desc.inline_buffer : brodcast_desc.shared_arr_desc->shape()), input.dims);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class ReshapePrimitive : public Primitive {
public:
    matrix* get_borrowed_input() override { return REQUIRES_NEW_BUFFER ? nullptr : &input; }
    matrix input;
    array_descriptor reshape_desc;
    size_t reshape_dim;
    bool REQUIRES_NEW_BUFFER;
    ReshapePrimitive(matrix& input_mat, array_descriptor input_reshape_desc, size_t input_reshape_dims, bool REQUIRES_NEW_BUFFER = true): input(ensure_graph_ready(input_mat)), reshape_desc(input_reshape_desc) , reshape_dim(input_reshape_dims), REQUIRES_NEW_BUFFER(REQUIRES_NEW_BUFFER) {
        reshape_desc.retain(reshape_dim);
    }
    // Balances the retain() in the constructor. array_descriptor is a union with no
    // destructor, so nothing else gives back this primitive's hold on the heap
    // SharedArrayDescriptor (dims > SBO_MAX_DIMS); without this it leaked one per node.
    ~ReshapePrimitive() override {
        reshape_desc.release(reshape_dim);
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else if (REQUIRES_NEW_BUFFER) {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (out.buffer != (uint8_t*)input.buffer && !REQUIRES_NEW_BUFFER) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);
            
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
//            out.tape->out_buffer = (uint8_t*)out.buffer;
//            out.tape->out_metal_buffer = out.metalBuffer;
//            out.tape->out_refcount = out.refCount;
//            out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        
        
        if (REQUIRES_NEW_BUFFER) {
            input.reshape_eval(out, reshape_desc, reshape_dim, ExecutionDevice::CPU);
        }
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else if (REQUIRES_NEW_BUFFER) {
                // If input buffer is non contigious we create a new buffer and first make it contiguous and change the shape and strides
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (REQUIRES_NEW_BUFFER) {
            // Non-contiguous input: this node owns a fresh buffer, so it builds its own wrapper,
            // for the same reason as every owning node: a graph last run on the CPU has memory
            // but no wrapper. See .agents/MemoryManagement.md, "CPU -> Metal rerun".
            if (!out_metal_buffer) {
                out.buildMetalBuffer();
                out_metal_buffer = out.metalBuffer;
            }
        } else if (out.metalBuffer != input.metalBuffer) {
            // View: never builds a wrapper of its own, inherits the parent's. On a graph last run on
            // the CPU, `out` already has memory (allocation branch skipped) but no wrapper, while the
            // parent has only just built one earlier in this DFS - pass it down (see SlicePrimitive).
            // COMPILE does the handoff; on EXECUTE the pointers already match, so this is a no-op.
            // See .agents/MemoryManagement.md, "Transient (view) primitives".
            out.metalBuffer = input.metalBuffer;
            out.tape->out_metal_buffer = out.metalBuffer;
        }
        if (out.buffer != (uint8_t*)input.buffer && !REQUIRES_NEW_BUFFER) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);
            
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
//            out.tape->out_buffer = (uint8_t*)out.buffer;
//            out.tape->out_metal_buffer = out.metalBuffer;
//            out.tape->out_refcount = out.refCount;
//            out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
        }

        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        
        if (REQUIRES_NEW_BUFFER) {
            input.reshape_eval(out, reshape_desc, reshape_dim, ExecutionDevice::METAL);
        }
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return { grad_out.reshape(input.array_desc, input.dims) };
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return tangents[0].reshape(reshape_desc, reshape_dim);

    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return { input };
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class AsTypePrimitive : public Primitive {
public:
    matrix input;
    dtype new_type;
    explicit AsTypePrimitive(const matrix& input, dtype new_type) : input(ensure_graph_ready(input)), new_type(new_type) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        input.astype(out, new_type, eval_type, ExecutionDevice::CPU);
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);

            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
        input.astype(out, new_type, eval_type, ExecutionDevice::METAL);
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return { grad_out.astype(input.type) };
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return tangents[0].astype(new_type);

    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return { input };
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// matrix::copy, MLX's Copy: a new node on the input's own memory. A view like TransposePrimitive, with
// the layout unchanged.
class CopyPrimitive : public Primitive {
public:
    matrix* get_borrowed_input() override { return &input; }
    matrix input;
    explicit CopyPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (out.buffer != (uint8_t*)input.buffer) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}
    }
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // View: takes the parent's wrapper, never builds its own. See .agents/MemoryManagement.md,
        // "Transient (view) primitives".
        if (out.metalBuffer != input.metalBuffer) {
            out.metalBuffer = input.metalBuffer;
            out.tape->out_metal_buffer = out.metalBuffer;
        }
        if (out.buffer != (uint8_t*)input.buffer) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}
    }

    std::vector<matrix> vjp(matrix& grad_out) override { return { grad_out }; }
    matrix jvp(std::vector<matrix>& tangents) override { return tangents[0]; }
    // Same version walk as every primitive; the invariant is spelled out in SwapLeafPrimitive.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return { input }; }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// matrix::contiguous when it has to copy: the input's elements, packed, in a buffer of its own.
class ContiguousPrimitive : public Primitive {
public:
    matrix input;
    explicit ContiguousPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}
        matrix::copyCPUinplace(out, input, 0);
    }
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();   // Metal has no empty buffers

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: a graph last run on the CPU has memory but no wrapper, so build it here, during
        // COMPILE. See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) {return;} else {evaluated = true;}
        if (out.total_size) matrix::copyGPUinplaceTypeCasted(out, input, 0, Execution::Encode);
    }

    std::vector<matrix> vjp(matrix& grad_out) override { return { grad_out }; }
    matrix jvp(std::vector<matrix>& tangents) override { return tangents[0]; }
    // Same version walk as every primitive; the invariant is spelled out in SwapLeafPrimitive.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return { input }; }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class TransposePrimitive : public Primitive {
public:
    matrix* get_borrowed_input() override { return &input; }
    matrix input;
    array_descriptor transpose_desc;
    // perm[i] = the input axis that output axis i comes from. Set by the axis-order
    // creators (transpose({...}), transpose(vector), T()); transpose(array_descriptor)
    // leaves it unset and axis_perm() recovers it from the shapes and strides.
    size_m perm[MAX_TENSOR_DIMS];
    bool has_perm = false;
    TransposePrimitive(matrix& input_mat, array_descriptor input_transpose_desc): input(ensure_graph_ready(input_mat)), transpose_desc(input_transpose_desc) {
        transpose_desc.retain(input.dims);
    }
    void set_perm(const size_m* p) {
        memcpy(perm, p, input.dims * sizeof(size_m));
        has_perm = true;
    }
    std::vector<size_m> axis_perm() {
        uint32_t n = input.dims;
        if (has_perm) return std::vector<size_m>(perm, perm + n);
        const size_m* out_shape = n <= SBO_MAX_DIMS ? transpose_desc.inline_buffer : transpose_desc.shared_arr_desc->shape();
        const size_m* out_strides = n <= SBO_MAX_DIMS ? transpose_desc.inline_buffer + SBO_MAX_DIMS : transpose_desc.shared_arr_desc->strides(n);
        std::vector<size_m> p(n);
        std::vector<bool> used(n, false);
        for (uint32_t i = 0; i < n; i++) {
            int match = -1;
            for (uint32_t j = 0; j < n && match < 0; j++)
                if (!used[j] && input.shape()[j] == out_shape[i] && input.strides()[j] == out_strides[i]) match = j;
            for (uint32_t j = 0; j < n && match < 0; j++)      // size-1 axes: any stride
                if (!used[j] && input.shape()[j] == out_shape[i]) match = j;
            if (match < 0) throw std::runtime_error("TransposePrimitive: output layout is not a permutation of the input's");
            used[match] = true;
            p[i] = match;
        }
        return p;
    }
    // Balances the retain() in the constructor. array_descriptor is a union with no
    // destructor, so nothing else gives back this primitive's hold on the heap
    // SharedArrayDescriptor (dims > SBO_MAX_DIMS); without this it leaked one per node.
    ~TransposePrimitive() override {
        transpose_desc.release(input.dims);
    }
    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
                if (eval_type == EvalType::COMPILE_TRACE) {return;}
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (out.buffer != (uint8_t*)input.buffer) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);

            // update_cache() releases the reference the cache already held before taking the
            // new one; assigning the cache fields directly leaked one reference per rebind.
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    };
    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = (uint8_t*)input.buffer;
                out.metalBuffer = input.metalBuffer;
                out.refCount = input.refCount;
                out.refCount->fetch_add(1);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // View: never builds a wrapper of its own, inherits the parent's. On a graph last run on the
        // CPU, `out` already has memory (allocation branch skipped) but no wrapper, while the parent
        // has only just built one earlier in this DFS - pass it down (see SlicePrimitive). COMPILE
        // does the handoff; on EXECUTE the pointers already match, so this is a no-op.
        // See .agents/MemoryManagement.md, "Transient (view) primitives".
        if (out.metalBuffer != input.metalBuffer) {
            out.metalBuffer = input.metalBuffer;
            out.tape->out_metal_buffer = out.metalBuffer;
        }
        if (out.buffer != (uint8_t*)input.buffer) {
            out.releaseBuffer();
            out.buffer = (uint8_t*)input.buffer;
            out.metalBuffer = input.metalBuffer;
            out.refCount = input.refCount;
            if (out.refCount) out.refCount->fetch_add(1);

            // update_cache() releases the reference the cache already held before taking the
            // new one; assigning the cache fields directly leaked one reference per rebind.
            out.tape->update_cache((uint8_t*)out.buffer, out.metalBuffer, out.refCount);
        }
        if (eval_type == EvalType::COMPILE_TRACE) {
            return;
        }
        if (evaluated) {return;} else {evaluated = true;}
    }


    std::vector<matrix> vjp(matrix& grad_out) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        // Undo the permutation: output axis i came from input axis perm[i].
        std::vector<size_m> p = axis_perm(), inv(p.size());
        for (size_t i = 0; i < p.size(); i++) inv[p[i]] = i;
        return { grad_out.transpose(inv) };
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return tangents[0].transpose(axis_perm());

    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;

        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }

    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};



class CompiledNodePrimitive : public Primitive {
public:
    matrix outer_input;
    matrix sample_parameter;
    matrix output_graph;
    std::shared_ptr<std::function<matrix(matrix)>> func;   // what output_graph was traced from, for vjp

    CompiledNodePrimitive(matrix& outer_input, matrix& sample_parameter, matrix& output_graph, std::shared_ptr<std::function<matrix(matrix)>> func) : outer_input(ensure_graph_ready(outer_input)), sample_parameter(sample_parameter), output_graph(output_graph), func(std::move(func)) {
    }
    
    

    void eval_cpu(matrix &out, EvalType eval_type) override {
        outer_input.update_from_trace();
        if (recurse(outer_input, eval_type)) { outer_input.tape->eval_cpu(outer_input, eval_type); }
        
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        // outer input gives its buffer to leading node
        outer_input.shareBuffer(sample_parameter);
        // out gives its buffer to the last node of comiled graph
        
        matrix* owning_node = &output_graph;
        while (owning_node->tape) {
            matrix* borrowed = owning_node->tape->get_borrowed_input();
            if (borrowed) {
                owning_node = borrowed;
            } else {
                break;
            }
        }
        
        if (owning_node->tape && typeid(*owning_node->tape) != typeid(SwapLeafPrimitive) && owning_node->buffer != sample_parameter.buffer) {
            out.shareBuffer(*owning_node);
        } else {
            throw std::runtime_error("CompiledNodePrimitive: Head Tail Collision - cannot chop");
        }

        output_graph.execute_cpu();
        output_graph.clear_trace_checks();

        
    }
    void eval_metal(matrix &out, EvalType eval_type) override {
        outer_input.update_from_trace();
        if (recurse(outer_input, eval_type)) { outer_input.tape->eval_metal(outer_input, eval_type); } else {
            ensure_metal_buffer(outer_input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) return;

        // outer input gives its buffer to leading node
        outer_input.shareBuffer(sample_parameter);
        // out gives its buffer to the last node of comiled graph

        matrix* owning_node = &output_graph;
        while (owning_node->tape) {
            matrix* borrowed = owning_node->tape->get_borrowed_input();
            if (borrowed) {
                owning_node = borrowed;
            } else {
                break;
            }
        }

        if (owning_node->tape && typeid(*owning_node->tape) != typeid(SwapLeafPrimitive) && owning_node->buffer != sample_parameter.buffer) {
            out.shareBuffer(*owning_node);
        } else {
            throw std::runtime_error("CompiledNodePrimitive: Head Tail Collision - cannot chop");
        }

        // Nodes left marked by a throw would keep this call's values in the next one.
        try { output_graph.execute_metal(); } catch (...) { clear_after_throw(output_graph, ++global_epoch); throw; }
        output_graph.clear_trace_checks();
        evaluated = true;
    }


    // Traces func again on the real input and differentiates that plain graph. output_graph can't be
    // differentiated in place: its nodes write into the last call's buffers.
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<matrix> args = {matrix::copy(outer_input)};
        std::vector<matrix> outputs = {(*func)(args[0])};
        return matrix::build_grad_graph(outputs, args, {grad_out});
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // a is vector a.reshape=>c soo J = (dc/da) and for reshape we didnt change anything so its 1 so J = 1 reshaped
        return matrix::scalar(1.0f);

    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (outer_input.tape) {
            if (outer_input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (outer_input.tape->version > this->version) inv = true;
            new_version = std::max(outer_input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (outer_input.tape && outer_input.tape->evaluated) {outer_input.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {outer_input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return outer_input; }
};




class MultiInputCompilePrimitive : public Primitive {
public:
    std::vector<matrix> outer_inputs;
    std::vector<matrix> sample_inputs;
    std::vector<matrix> inner_outputs;
    std::vector<matrix> outer_outputs;
    int output_index;
    std::vector<MultiInputCompilePrimitive*> siblings;
    std::shared_ptr<std::function<std::vector<matrix>(std::vector<matrix>)>> func;   // as in CompiledNodePrimitive

    MultiInputCompilePrimitive(std::vector<matrix>& outer_inputs, std::vector<matrix>& sample_inputs, std::vector<matrix>& inner_outputs, std::vector<matrix>& outer_outputs, int output_index, std::shared_ptr<std::function<std::vector<matrix>(std::vector<matrix>)>> func)
        : outer_inputs(ensure_graph_ready(outer_inputs)), sample_inputs(sample_inputs), inner_outputs(inner_outputs), outer_outputs(outer_outputs), output_index(output_index), func(std::move(func)) {
    }

    ~MultiInputCompilePrimitive() {
        for (auto sib : siblings) {
            if (sib && sib != this) {
                // Clear the tape pointer in the sibling's outer_outputs so it doesn't dereference this deleted instance
                if (output_index < sib->outer_outputs.size()) {
                    sib->outer_outputs[output_index].tape = nullptr;
                }
                
                // Clear this from sibling's vector
                auto it = std::find(sib->siblings.begin(), sib->siblings.end(), this);
                if (it != sib->siblings.end()) {
                    *it = nullptr;
                }
            }
        }
        
        // Clear all tape pointers in our own outer_outputs so their destructors don't attempt to releaseTape() on our siblings
        for (auto& out_i : outer_outputs) {
            out_i.tape = nullptr;
        }
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        for (auto& o_in : outer_inputs) {
            o_in.update_from_trace();
            if (recurse(o_in, eval_type)) { o_in.tape->eval_cpu(o_in, eval_type); }
        }
        
        for (auto& out_i : outer_outputs) {
            if (!out_i.buffer) {
                if (out_i.tape && out_i.tape->out_buffer) {
                    out_i.buffer = out_i.tape->out_buffer;
                    out_i.metalBuffer = out_i.tape->out_metal_buffer;
                    out_i.refCount = out_i.tape->out_refcount;
                    out_i.refCount->fetch_add(1);
                } else {
                    // A dropped sibling's output (its tape cleared by ~MultiInputCompilePrimitive) still
                    // needs memory: the inner graph writes every output.
                    out_i.buffer = new uint8_t[out_i.effectiveBufferSize() * dtype_size(out_i.type)];
                    begin_output_refcount(out_i);
                    if (out_i.tape) {
                        out_i.tape->out_buffer = (uint8_t*)out_i.buffer;
                        out_i.tape->out_metal_buffer = out_i.metalBuffer;
                        out_i.tape->out_refcount = out_i.refCount;
                        out_i.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {
            for (auto sib : siblings) {
                if (sib) sib->evaluated = true;
            }
        }

        for (size_t i = 0; i < outer_inputs.size(); i++) {
            outer_inputs[i].shareBuffer(sample_inputs[i]);
        }

        for (size_t i = 0; i < outer_outputs.size(); i++) {
            matrix& inner_out = inner_outputs[i];
            matrix* owning = &inner_out;
            while (owning->tape) {
                matrix* borrowed = owning->tape->get_borrowed_input();
                if (borrowed) owning = borrowed;
                else break;
            }

            // Through shareBuffer, so the owning node's tape cache moves too: a view on it takes
            // the cache on update_from_trace, and a stale cache sent it back to the previous buffer.
            // check_and_stage_output (Matrix.mm) made sure each output owns a node of its own.
            outer_outputs[i].shareBuffer(*owning);
        }

        // Run every output before clearing any: clearing in between re-ran the nodes the outputs share,
        // computing them twice per call.
        for (auto& inner_out : inner_outputs) inner_out.execute_cpu();
        for (auto& inner_out : inner_outputs) inner_out.clear_trace_checks();

    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        for (auto& o_in : outer_inputs) {
            o_in.update_from_trace();
            if (recurse(o_in, eval_type)) { o_in.tape->eval_metal(o_in, eval_type); } else {
                ensure_metal_buffer(o_in);
            }
        }

        for (auto& out_i : outer_outputs) {
            if (!out_i.buffer) {
                if (out_i.tape && out_i.tape->out_buffer) {
                    out_i.buffer = out_i.tape->out_buffer;
                    out_i.metalBuffer = out_i.tape->out_metal_buffer;
                    out_i.refCount = out_i.tape->out_refcount;
                    out_i.refCount->fetch_add(1);
                } else {
                    // A dropped sibling's output still needs memory, as in eval_cpu. 
                    out_i.buffer = new uint8_t[out_i.effectiveBufferSize() * dtype_size(out_i.type)];
                    begin_output_refcount(out_i);
                    out_i.buildMetalBuffer();
                    if (out_i.tape) {
                        out_i.tape->out_buffer = (uint8_t*)out_i.buffer;
                        out_i.tape->out_metal_buffer = out_i.metalBuffer;
                        out_i.tape->out_refcount = out_i.refCount;
                        out_i.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            // Owning node, per output: same reason as every owning node - a graph last run on the
            // CPU has memory but no wrapper, so build it here during COMPILE.
            // Each outer_output's tape may be a different sibling MultiInputCompilePrimitive,
            // so the cache to fix up is that output's own tape->out_metal_buffer, not this
            // primitive's single out_metal_buffer member.
            // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
            if (out_i.tape && !out_i.tape->out_metal_buffer) {
                out_i.buildMetalBuffer();
                out_i.tape->out_metal_buffer = out_i.metalBuffer;
            }
        }
        
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        
        if (evaluated) return;
        for (size_t i = 0; i < outer_inputs.size(); i++) {
            outer_inputs[i].shareBuffer(sample_inputs[i]);
        }

        for (size_t i = 0; i < outer_outputs.size(); i++) {
            matrix& inner_out = inner_outputs[i];
            matrix* owning = &inner_out;
            while (owning->tape) {
                matrix* borrowed = owning->tape->get_borrowed_input();
                if (borrowed) owning = borrowed;
                else break;
            }

            // Through shareBuffer, so the owning node's tape cache moves too: a view on it takes
            // the cache on update_from_trace, and a stale cache sent it back to the previous buffer.
            // check_and_stage_output (Matrix.mm) made sure each output owns a node of its own.
            outer_outputs[i].shareBuffer(*owning);
        }

        // Run every output before clearing any: clearing in between re-ran the nodes the outputs share,
        // computing them twice per call.
        // Nodes left marked by a throw would keep this call's values in the next one.
        try {
            for (auto& inner_out : inner_outputs) inner_out.execute_metal();
        } catch (...) {
            const int64_t pass = ++global_epoch;
            for (auto& inner_out : inner_outputs) clear_after_throw(inner_out, pass);
            throw;
        }
        for (auto& inner_out : inner_outputs) inner_out.clear_trace_checks();
        for (auto sib : siblings) if (sib) sib->evaluated = true;

    }

    // This output's share only: build_grad_graph adds up the siblings'.
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<matrix> args;   // a node each, as in value_and_grad
        args.reserve(outer_inputs.size());
        for (auto& in : outer_inputs) args.push_back(matrix::copy(in));
        std::vector<matrix> outputs = {(*func)(args)[output_index]};
        return matrix::build_grad_graph(outputs, args, {grad_out});
    }
    matrix jvp(std::vector<matrix>& tangents) override { return matrix(0, dtype::UInt8); }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        for (size_t i = 0; i < outer_inputs.size(); i++) {
            if (outer_inputs[i].tape) {
                if (outer_inputs[i].tape->invalidate_pass(current_pass_id)) { inv = true; }
                if (outer_inputs[i].tape->version > this->version) inv = true;
                new_version = std::max(outer_inputs[i].tape->version, new_version);
            }
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        for (auto& o_in : outer_inputs) {
            if (o_in.tape && o_in.tape->evaluated) { o_in.tape->clear_trace_checks(); }
        }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return outer_inputs; }
    uint32_t num_inputs() const override { return (uint32_t)outer_inputs.size(); }
    matrix& input_at(uint32_t i) override { return outer_inputs[i]; }
};



// ==================== CLAMP PRIMITIVE ====================
class ClampPrimitive : public Primitive {
public:
    matrix input;
    double min_val;
    double max_val;
    CollapsedDims_2 collapsed_dims;
    
    explicit ClampPrimitive(const matrix& input, double min_val, double max_val) : input(ensure_graph_ready(input)), min_val(min_val), max_val(max_val) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        
        input.clamp(out, min_val, max_val, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) return;
        input.clamp(out, min_val, max_val, ExecutionDevice::METAL);
        evaluated = true;   // last: the backend can throw
    }

    // Like MLX's clip (maximum with min_val, then minimum with max_val): the gradient passes
    // where min_val < x < max_val and is 0 at and beyond the bounds.
    matrix inside_mask() {
        return matrix::equal(input.clamp(min_val, max_val), input)
             * (1.0f - matrix::equal(input, matrix::scalar(min_val, input.type)))
             * (1.0f - matrix::equal(input, matrix::scalar(max_val, input.type)));
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out * inside_mask() };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] * inside_mask();
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        if (!evaluated) return;
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// ==================== ABS PRIMITIVE ====================
class AbsPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    
    explicit AbsPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        
        input.abs(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.abs(out, ExecutionDevice::METAL);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out * (input / matrix::abs(input)) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] * (input / matrix::abs(input));
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        if (!evaluated) return;
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// ==================== LOG PRIMITIVE ====================
class LogPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    
    explicit LogPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        input.log(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();
                
                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        input.log(out, ExecutionDevice::METAL);
    }
    
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
    
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        if (!evaluated) return;
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out / input };
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] / input;
    }
};

// ==================== SIN PRIMITIVE ====================
class SinPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    explicit SinPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.sin(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.sin(out, ExecutionDevice::METAL);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out * matrix::cos(input) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] * matrix::cos(input);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        if (!evaluated) return;
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// ==================== COS PRIMITIVE ====================
class CosPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    explicit CosPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.cos(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.cos(out, ExecutionDevice::METAL);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out * (matrix::sin(input) * -1.0f) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] * (matrix::sin(input) * -1.0f);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        if (!evaluated) return;
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// ==================== TAN PRIMITIVE ====================
class TanPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    explicit TanPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.tan(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.tan(out, ExecutionDevice::METAL);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix cos_val = matrix::cos(input);
        return { grad_out / (cos_val * cos_val) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        matrix cos_val = matrix::cos(input);
        return tangents[0] / (cos_val * cos_val);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

// ==================== TANH PRIMITIVE ====================
class TanhPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    explicit TanhPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.tanh(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.tanh(out, ExecutionDevice::METAL);
    }

    // d tanh(x) / dx = 1 - tanh(x)^2
    std::vector<matrix> vjp(matrix& grad_out) override {
        matrix t = matrix::tanh(input);
        return { grad_out * (1.0f - t * t) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        matrix t = matrix::tanh(input);
        return tangents[0] * (1.0f - t * t);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class SqrtPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    explicit SqrtPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.sqrt(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.sqrt(out, ExecutionDevice::METAL);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out * 0.5f / matrix::sqrt(input) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] * 0.5f / matrix::sqrt(input);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class ExpPrimitive : public Primitive {
public:
    matrix input;
    CollapsedDims_2 collapsed_dims;
    explicit ExpPrimitive(const matrix& input) : input(ensure_graph_ready(input)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.exp(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        // ONLY Allocate, don't execute or mark as evaluated!
        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        input.exp(out, ExecutionDevice::METAL);
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out * matrix::exp(input) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0] * matrix::exp(input);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class DotPrimitive : public Primitive {
public:
    matrix a;
    matrix b_transposed;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    ~DotPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    CollapsedDims_3 collapsed_dims_3;

    DotPrimitive(const matrix& a, const matrix& b_transposed)
        : a(ensure_graph_ready(a)), b_transposed(ensure_graph_ready(b_transposed)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b_transposed.update_from_trace();
        if (recurse(b_transposed, eval_type)) { b_transposed.tape->eval_cpu(b_transposed, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        a.dot_cpu(b_transposed, out);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b_transposed.update_from_trace();
        if (recurse(b_transposed, eval_type)) { b_transposed.tape->eval_metal(b_transposed, eval_type); } else {
            ensure_metal_buffer(b_transposed);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;

        a.dot_gpu(b_transposed, out);
        evaluated = true;   // last: the backend can throw
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        // Y = A @ B_transposed^T
        // grad_A = grad_out @ B_transposed   (this directly fits our dot signature!)
        matrix grad_a = grad_out.dot(b_transposed, false);

        // grad_B_transposed = grad_out^T @ A
        std::vector<size_m> axes(grad_out.dims);
        int stop_idx = grad_out.dims >= 2 ? grad_out.dims - 2 : grad_out.dims;
        for (int i = 0; i < stop_idx; ++i) axes[i] = i;
        if (grad_out.dims >= 2) {
            axes[grad_out.dims - 2] = grad_out.dims - 1;
            axes[grad_out.dims - 1] = grad_out.dims - 2;
        }
        matrix grad_b = grad_out.transpose(axes).dot(a, false);
        return {grad_a.unbroadcast_shape(a.shape(), a.dims), grad_b.unbroadcast_shape(b_transposed.shape(), b_transposed.dims)};
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0].dot(b_transposed, true) + a.dot(tangents[1], true);
    }

// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b_transposed.tape) {
            if (b_transposed.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b_transposed.tape->version > this->version) inv = true;
            new_version = std::max(b_transposed.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b_transposed.tape && b_transposed.tape->evaluated) { b_transposed.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b_transposed}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b_transposed; }
};

class GemmPrimitive : public Primitive {
public:
    matrix a;
    matrix b;   // [K, N], any strides
    GemmPrimitive(const matrix& a, const matrix& b)
        : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        a.gemm(b, out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;

        a.gemm(b, out, ExecutionDevice::METAL);
        evaluated = true;   // last: the backend can throw
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        // Y = A @ B  =>  dA = dY @ B^T,  dB = A^T @ dY  (transposes are free views)
        return { grad_out.dot(b.T()), a.T().dot(grad_out) };
    }

    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0].dot(b) + a.dot(tangents[1]);
    }

    // Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};


class ExecutionBoundaryPrimitive : public Primitive {
public:
    matrix input;
    std::function<void(matrix&)> lambda;
    ExecutionDevice boundary_exec_device;

    ExecutionBoundaryPrimitive(matrix& input, std::function<void(matrix&)> lambda, ExecutionDevice exec_device)
        : input(input), lambda(lambda), boundary_exec_device(exec_device) {}

    void eval_cpu(matrix& out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { 
            if (boundary_exec_device == ExecutionDevice::METAL) {
                input.tape->eval_metal(input, eval_type);
            } else {
                input.tape->eval_cpu(input, eval_type);
            }
        };

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }

        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}
        
        matrix::copyCPUinplace(out, input, 0);

        // out.eval_cpu(); copyInplace cpu always evaluates instantly
        if (lambda) lambda(out);
    }

    void eval_metal(matrix& out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) {
            if (boundary_exec_device == ExecutionDevice::METAL) {
                input.tape->eval_metal(input, eval_type);
            } else {
                input.tape->eval_cpu(input, eval_type);
            }
        };
        ensure_metal_buffer(input);

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }

        if (eval_type == EvalType::COMPILE_TRACE) {return;}

        if (evaluated) {return;} else {evaluated = true;}

        if (lambda) {
            matrix::copyGPUinplace(out, input, 0, Execution::EncodeAndExecute);
            lambda(out);
        } else {
            matrix::copyGPUinplace(out, input, 0);
        }
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        return {grad_out};
    }
    
    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0];
    }
    
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
    
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) input.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
};

class TakePrimitive : public Primitive {
public:
    matrix source;
    matrix indices;
    int axis;
    matrix* scatter_handle = nullptr;

    TakePrimitive(const matrix& source_in, const matrix& indices_in, int axis_in)
        : source(source_in), indices(indices_in), axis(axis_in) {}

    matrix* get_borrowed_input() override { return nullptr; } // Allocates new memory
    
    void eval_cpu(matrix &out, EvalType eval_type) override {
        source.update_from_trace();
        if (recurse(source, eval_type)) { source.tape->eval_cpu(source, eval_type); }
        indices.update_from_trace();
        if (recurse(indices, eval_type)) { indices.tape->eval_cpu(indices, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        source.take_backend_cpu(indices, out, axis);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        source.update_from_trace();
        if (recurse(source, eval_type)) { source.tape->eval_metal(source, eval_type); } else {
            ensure_metal_buffer(source);
        }
        indices.update_from_trace();
        if (recurse(indices, eval_type)) { indices.tape->eval_metal(indices, eval_type); } else {
            ensure_metal_buffer(indices);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;

        source.take_backend_gpu(indices, out, axis);
        evaluated = true;   // last: the backend can throw
    }

    // Take is a gather, so its gradient is a scatter-add of grad_out back into source's
    // shape (a source element picked k times gets k contributions). Indices get zeros.
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<size_m> src_shape(source.shape(), source.shape() + source.dims);
        std::vector<size_m> idx_shape(indices.shape(), indices.shape() + indices.dims);
        matrix d_source = matrix::scatter(matrix::zeros(src_shape, grad_out.type), indices, grad_out, axis, ScatterMode::ADD);
        return {d_source, matrix::zeros(idx_shape, indices.type)};
    }

    // Linear in source: gather the tangent with the same indices. tangents follow get_inputs(): {source, indices}.
    matrix jvp(std::vector<matrix>& tangents) override {
        return tangents[0].take(indices, axis);
    }
    
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (source.tape) {
            if (source.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (source.tape->version > this->version) inv = true;
            new_version = std::max(source.tape->version, new_version);
        }
        if (indices.tape) {
            if (indices.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (indices.tape->version > this->version) inv = true;
            new_version = std::max(indices.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    
    void clear_trace_checks() override {
        evaluated = false;
        if (source.tape && source.tape->evaluated) source.tape->clear_trace_checks();
        if (indices.tape && indices.tape->evaluated) indices.tape->clear_trace_checks();
    }
    
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override {
        return matrix(0, dtype::UInt8);
    }
    
    std::vector<matrix> get_inputs() override {
        return {source, indices};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? source : indices; }
};

// Scatter: out = copy of dst, then every update is combined (mode) into the slot along
// `axis` that its index names. The inverse of TakePrimitive: updates lives in
// take(dst, indices, axis)'s shape. Owning node: out is a fresh buffer, dst is never
// written. See matrix::scatter (Phase 1) and the scatter_*_cpu / scatter_backend_gpu backends (Phase 3).
class ScatterPrimitive : public Primitive {
public:
    matrix dst;
    matrix indices;
    matrix updates; // already cast to dst's dtype; broadcast only through upd strides below
    int axis;
    ScatterMode mode;
    // Update space (take's output shape) collapsed once at graph-build time:
    // shape = update space, stridesA = out (0 on index dims), stridesB = updates
    // (0 on broadcast dims), stridesC = indices (0 on non-index dims).
    CollapsedDims_3 collapsed_dims;
    size_m out_axis_stride = 0;
    size_m axis_size = 0;
    size_m update_count = 0;

    ScatterPrimitive(const matrix& dst_in, const matrix& indices_in, const matrix& updates_in, int axis_in, ScatterMode mode_in)
        : dst(ensure_graph_ready(dst_in)), indices(ensure_graph_ready(indices_in)),
          updates(ensure_graph_ready(updates_in)), axis(axis_in), mode(mode_in) {}

    matrix* get_borrowed_input() override { return nullptr; } // Allocates new memory

    // Rounded up to a whole 32-bit word: the Metal kernel does 8/16-bit atomics as a
    // compare-and-swap on the containing word, so the last word must be ours.
    static size_t alloc_bytes(const matrix& out) {
        return (out.effectiveBufferSize() * dtype_size(out.type) + 3) & ~size_t(3);
    }

    void eval_cpu(matrix &out, EvalType eval_type) override {
        dst.update_from_trace();
        if (recurse(dst, eval_type)) { dst.tape->eval_cpu(dst, eval_type); }
        indices.update_from_trace();
        if (recurse(indices, eval_type)) { indices.tape->eval_cpu(indices, eval_type); }
        updates.update_from_trace();
        if (recurse(updates, eval_type)) { updates.tape->eval_cpu(updates, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[alloc_bytes(out)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        matrix::copyCPUinplace(out, dst, 0);   // out = dst; the mode's backend then writes the updates into it
        if (mode == ScatterMode::SET) matrix::scatter_set_cpu(out);
        else if (mode == ScatterMode::ADD) matrix::scatter_add_cpu(out);
        else if (mode == ScatterMode::PROD) matrix::scatter_prod_cpu(out);
        else if (mode == ScatterMode::MAX) matrix::scatter_max_cpu(out);
        else if (mode == ScatterMode::MIN) matrix::scatter_min_cpu(out);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        dst.update_from_trace();
        if (recurse(dst, eval_type)) { dst.tape->eval_metal(dst, eval_type); } else {
            ensure_metal_buffer(dst);
        }
        indices.update_from_trace();
        if (recurse(indices, eval_type)) { indices.tape->eval_metal(indices, eval_type); } else {
            ensure_metal_buffer(indices);
        }
        updates.update_from_trace();
        if (recurse(updates, eval_type)) { updates.tape->eval_metal(updates, eval_type); } else {
            ensure_metal_buffer(updates);
        }
        // dst is copied into out with copyGPUinplace, whose blit fast path has no setBytes
        // fallback and would build a missing wrapper during EXECUTE. Build it here, during
        // COMPILE, on this primitive's own handle (it never touches dst's tape cache).
        if (dst.buffer && !dst.metalBuffer) dst.buildMetalBuffer();

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[alloc_bytes(out)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;

        matrix::scatter_backend_gpu(out);   // throws for 64-bit values: out isn't evaluated then
        evaluated = true;
    }

    // SET: overwritten slots get no gradient from dst; ADD: dst passes straight through.
    // Either way each update receives the gradient of the slot it landed in (with duplicate
    // indices, every duplicate gets it, as in MLX). PROD/MAX/MIN need the forward values to
    // route gradients and aren't implemented yet.
    std::vector<matrix> vjp(matrix& grad_out) override {
        if (mode != ScatterMode::SET && mode != ScatterMode::ADD) {
            throw std::runtime_error("VJP not implemented for ScatterPrimitive PROD/MAX/MIN");
        }
        matrix d_dst = mode == ScatterMode::SET
            ? matrix::scatter(grad_out, indices, matrix::scalar(0, grad_out.type), axis, ScatterMode::SET)
            : grad_out;
        matrix d_upd = grad_out.take(indices, axis).unbroadcast_shape(updates.shape(), updates.dims);
        std::vector<size_m> idx_shape(indices.shape(), indices.shape() + indices.dims);
        return {d_dst, matrix::zeros(idx_shape, indices.type), d_upd};
    }

    // Linear in (dst, updates) for SET and ADD. tangents follow get_inputs(): {dst, indices, updates}.
    matrix jvp(std::vector<matrix>& tangents) override {
        if (mode != ScatterMode::SET && mode != ScatterMode::ADD) {
            throw std::runtime_error("JVP not implemented for ScatterPrimitive PROD/MAX/MIN");
        }
        return matrix::scatter(tangents[0], indices, tangents[2], axis, mode);
    }

    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        for (matrix* in : {&dst, &indices, &updates}) {
            if (in->tape) {
                if (in->tape->invalidate_pass(current_pass_id)) { inv = true; }
                if (in->tape->version > this->version) inv = true;
                new_version = std::max(in->tape->version, new_version);
            }
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }

    void clear_trace_checks() override {
        evaluated = false;
        if (dst.tape && dst.tape->evaluated) dst.tape->clear_trace_checks();
        if (indices.tape && indices.tape->evaluated) indices.tape->clear_trace_checks();
        if (updates.tape && updates.tape->evaluated) updates.tape->clear_trace_checks();
    }

    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override {
        return matrix(0, dtype::UInt8);
    }

    std::vector<matrix> get_inputs() override {
        return {dst, indices, updates};
    }
    uint32_t num_inputs() const override { return 3; }
    matrix& input_at(uint32_t i) override { return i == 0 ? dst : (i == 1 ? indices : updates); }
};

class ResamplePrimitive : public Primitive {
public:
    matrix input;
    ResampleMode mode;
    // Opt-in: lets the CPU tail backend try Accelerate/vImage when the tail shape
    // qualifies (see resample_try_vimage_tail() in Matrix.mm). Off by default because
    // vImage's resampling convention doesn't match this file's align-corners math, so
    // it's a real numeric behavior change, not just a speed one -- the caller has to
    // ask for it explicitly via matrix::resample()'s useAccelerateCPU parameter.
    bool useAccelerateCPU;
    // Per-axis mapping from an output coordinate to a continuous input coordinate:
    // in_coord = out_idx * scale[axis]. Computed once at graph-build time (Phase 1)
    // from linspace(0, in_shape[axis]-1, out_shape[axis]) semantics.
    float scale[MAX_TENSOR_DIMS];

    ResamplePrimitive(const matrix& input_in, ResampleMode mode_in, bool useAccelerateCPU_in)
        : input(ensure_graph_ready(input_in)), mode(mode_in), useAccelerateCPU(useAccelerateCPU_in) {}

    matrix* get_borrowed_input() override { return nullptr; } // Allocates new memory

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); }

        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        input.resample(out, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;

        input.resample(out, ExecutionDevice::METAL);
    }

    // Resample is a pure gather (nearest: one source cell per output cell; linear: a
    // fixed weighted blend of 2^ndims source cells). Its gradient is a scatter-add back
    // into the input's shape. matrix::scatter(..., ScatterMode::ADD) now exists to build
    // it on (TakePrimitive::vjp above uses it), but this one isn't wired up yet, so it
    // throws rather than faking a gradient.
    matrix jvp(std::vector<matrix>& tangents) override {
        throw std::runtime_error("JVP not implemented for ResamplePrimitive");
    }

    std::vector<matrix> vjp(matrix& grad_out) override {
        throw std::runtime_error("VJP not implemented for ResamplePrimitive");
    }

    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }

    void clear_trace_checks() override {
        if (!evaluated) return;
        evaluated = false;
        if (input.tape && input.tape->evaluated) { input.tape->clear_trace_checks(); }
    }

    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }

    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class CrossPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    BroadcastDescriptor* desc_a = nullptr;
    BroadcastDescriptor* desc_b = nullptr;
    CollapsedDims_3 collapsed_dims_3;
    int axis = 0;         // the vector axis, in the output's dims
    int cross_case = 3;   // which sides are 3-vectors (the others are 2): bit 0 for a, bit 1 for b
    size_m vstride[3] = {1, 1, 1};   // a's, b's and the output's vector-axis strides

    ~CrossPrimitive() {
        if (desc_a) BroadcastDescriptor::destroy(desc_a);
        if (desc_b) BroadcastDescriptor::destroy(desc_b);
    }
    
    CrossPrimitive(const matrix& a, const matrix& b) : a(ensure_graph_ready(a)), b(ensure_graph_ready(b)) {
    }
    
    void eval_cpu(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_cpu(a, eval_type); }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_cpu(b, eval_type); }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;
        a.cross_cpu_brodcasted(b, out);
    }
    void eval_metal(matrix &out, EvalType eval_type) override {
        a.update_from_trace();
        if (recurse(a, eval_type)) { a.tape->eval_metal(a, eval_type); } else {
            ensure_metal_buffer(a);
        }
        b.update_from_trace();
        if (recurse(b, eval_type)) { b.tape->eval_metal(b, eval_type); } else {
            ensure_metal_buffer(b);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();
                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) return;
        if (evaluated) return; else evaluated = true;
        a.cross_gpu_brodcasted(b, out);
    }
    std::vector<matrix> vjp(matrix& grad_out) override {
        // grad_a = b x grad_out
        // grad_b = grad_out x a
        // cross always gives 3 components: a size-2 side takes the first two; then sum over the dims x was broadcast along
        auto fit = [&](const matrix& g, const matrix& x, bool is3) {
            return (is3 ? g : g.slice(R(0, 2), axis)).unbroadcast_shape(x.shape(), x.dims);
        };
        return {fit(matrix::cross(b, grad_out, axis), a, cross_case & 1), fit(matrix::cross(grad_out, a, axis), b, cross_case & 2)};
    }
    matrix jvp(std::vector<matrix>& tangents) override {
        // d(a x b) = da x b + a x db
        return matrix::cross(tangents[0], b, axis) + matrix::cross(a, tangents[1], axis);
    }
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (a.tape) {
            if (a.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (a.tape->version > this->version) inv = true;
            new_version = std::max(a.tape->version, new_version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (b.tape->version > this->version) inv = true;
            new_version = std::max(b.tape->version, new_version);
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) { a.tape->clear_trace_checks(); }
        if (b.tape && b.tape->evaluated) { b.tape->clear_trace_checks(); }
    }
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    
    std::vector<matrix> get_inputs() override {
        return {a, b};
    }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override { return i == 0 ? a : b; }
};

class LeafPrimitive : public Primitive {
public:
    LeafPrimitive(matrix& output) {
        out_buffer = (uint8_t*)output.buffer;
        out_metal_buffer = output.metalBuffer;
        out_refcount = output.refCount;
        if (out_refcount) out_refcount->fetch_add(1, std::memory_order_relaxed);
    }
    void eval_cpu(matrix &out, EvalType eval_type) override { evaluated = true; }
    void eval_metal(matrix &out, EvalType eval_type) override { evaluated = true; }
    std::vector<matrix> vjp(matrix& grad_out) override {
        return { grad_out };
    }
    
    matrix jvp(std::vector<matrix>& tangents) override {
        return matrix::scalar(1.0f);
    }
    
// Converts dirty=true into evaluated=false along every path leading to a dirty node,
    // then resets dirty. This is needed because nodes only know their parents, not their
    // children, so the only way to propagate "this subtree needs re-eval" is to walk down
    // from parents and pull the signal up via return value.
    //
    // Memoization (last_visited_pass_id): a shared node (diamond dependency) gets visited
    // once per pass by its first parent, which does the real work and returns the result.
    // Every subsequent parent visiting it in the *same* pass hits the early-return and reads
    // !evaluated instead of recomputing. This is safe specifically because this function
    // never sets evaluated = true — it only ever leaves it untouched or forces it to false.
    // So by the time a second parent visits, whatever the first parent already wrote to
    // `evaluated` is final for this pass, and !evaluated is guaranteed to match what a
    // recompute would have returned.
    //
    // The base-case `return false` (when !dirty && !inv) looks inconsistent with the memo
    // branch's `return !evaluated`, but it can't actually diverge in practice: if evaluated
    // were already false here, invariant (parent can't be evaluated=true if child is
    // evaluated=false) guarantees every ancestor above this node already has evaluated=false
    // too, so this function was never going to flip anything back to true regardless of what
    // it returns. A stale re-invalidation with no exec in between is therefore a true no-op,
    // not a correctness gap.
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    
    void clear_trace_checks() override {
        evaluated = false;
    }
    
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }

    std::vector<matrix> get_inputs() override {
        return {};
    }
    uint32_t num_inputs() const override { return 0; }
    matrix& input_at(uint32_t i) override { throw std::out_of_range("primitive has no inputs"); }
};

// Backs every data-free factory (zeros, ones, gaussian, rand, randn, randint, ...).
// One shared Primitive parameterised by a CPU closure and a GPU closure, rather than a
// subclass per generator, since the shape of the work (allocate output, fill it, done) never
// changes across generators.
//
// Most generators are leaves (no inputs). A generator can optionally take scalar `inputs`
// (e.g. perlin()'s scale fed by a UI slider leaf): they are ordinary graph edges, evaluated
// first in the DFS and version-checked in invalidate_pass, so bumping an input's version
// re-runs the generator into its same cached buffer. The closures receive the evaluated
// inputs; the GPU closure should bind them with setBufferOrBytes (not read them on the host),
// so an input computed earlier in the same command buffer is read after its kernel ran.
class GeneratorPrimitive : public Primitive {
public:
    using GenFn = std::function<void(matrix&, std::vector<matrix>&)>;
    GenFn cpu_gen;
    GenFn gpu_gen;
    std::vector<matrix> inputs;

    GeneratorPrimitive(std::function<void(matrix&)> cpu_gen, std::function<void(matrix&)> gpu_gen)
        : cpu_gen([f = std::move(cpu_gen)](matrix& out, std::vector<matrix>&) { f(out); }),
          gpu_gen([f = std::move(gpu_gen)](matrix& out, std::vector<matrix>&) { f(out); }) {}

    GeneratorPrimitive(GenFn cpu_gen, GenFn gpu_gen, const std::vector<matrix>& gen_inputs)
        : cpu_gen(std::move(cpu_gen)), gpu_gen(std::move(gpu_gen)), inputs(ensure_graph_ready(gen_inputs)) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        for (auto& in : inputs) {
            in.update_from_trace();
            if (recurse(in, eval_type)) { in.tape->eval_cpu(in, eval_type); }
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                
                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) { return; } else { evaluated = true; }
        cpu_gen(out, inputs);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        for (auto& in : inputs) {
            in.update_from_trace();
            if (recurse(in, eval_type)) { in.tape->eval_metal(in, eval_type); } else {
                ensure_metal_buffer(in);
            }
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) { return; }
        if (evaluated) { return; } else { evaluated = true; }
        gpu_gen(out, inputs);
    }

    // Generator inputs are parameters (a noise scale, a seed), not values the output is a
    // differentiable function of here, so no gradient flows into them: one zero per input,
    // since build_grad_graph pairs vjp()[i] with get_inputs()[i].
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<matrix> grads;
        for (auto& in : inputs) grads.push_back(matrix::scalar(0.0f, in.type));
        return grads;
    }
    // Constant w.r.t. every variable: contributes zero to any total derivative it's summed into.
    matrix jvp(std::vector<matrix>& tangents) override { return matrix::scalar(0.0f); }

    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        // No inputs: a leaf, nothing upstream can mark it dirty (mark_changed() on the
        // generator itself resets `evaluated` directly).
        bool inv = false;
        uint64_t new_version = this->version;
        for (auto& in : inputs) {
            if (in.tape) {
                if (in.tape->invalidate_pass(current_pass_id)) { inv = true; }
                if (in.tape->version > this->version) inv = true;
                new_version = std::max(in.tape->version, new_version);
            }
        }

        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }

    void clear_trace_checks() override {
        evaluated = false;
        for (auto& in : inputs) {
            if (in.tape && in.tape->evaluated) { in.tape->clear_trace_checks(); }
        }
    }

    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }

    std::vector<matrix> get_inputs() override {
        return inputs;
    }
    uint32_t num_inputs() const override { return (uint32_t)inputs.size(); }
    matrix& input_at(uint32_t i) override { return inputs[i]; }
};

// A collapsed iteration descriptor cached directly on each operation's primitive.
struct ElementwiseDims {
    size_m shape[MAX_TENSOR_DIMS]{};
    size_m strides[3][MAX_TENSOR_DIMS]{};
    uint32_t dims = 0;
};

// arctan2: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class Arctan2Primitive : public Primitive {
public:
    matrix a;
    matrix b;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    Arctan2Primitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : a(ensure_graph_ready(ins[0])), b(ensure_graph_ready(ins[1])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        a.update_from_trace();
        if (recurse(a, t)) { a.tape->eval_cpu(a, t); }
        b.update_from_trace();
        if (recurse(b, t)) { b.tape->eval_cpu(b, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::arctan2_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            a.update_from_trace();
            if (recurse(a, t)) {
                a.tape->eval_metal(a, t);
            } else { ensure_metal_buffer(a); }
            b.update_from_trace();
            if (recurse(b, t)) {
                b.tape->eval_metal(b, t);
            } else { ensure_metal_buffer(b); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::arctan2_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix& g) override {
        matrix den = a * a + b * b;
        return {(g * b / den).unbroadcast_shape(a.shape(), a.dims),
                (g * (a * -1.0f) / den).unbroadcast_shape(b.shape(), b.dims)};
    }
    matrix jvp(std::vector<matrix>& t) override { return (b * t[0] - a * t[1]) / (a * a + b * b); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (a.tape) {
            if (a.tape->invalidate_pass(id)) inv = true;
            if (a.tape->version > version) inv = true;
            new_version = std::max(new_version, a.tape->version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(id)) inv = true;
            if (b.tape->version > version) inv = true;
            new_version = std::max(new_version, b.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) a.tape->clear_trace_checks();
        if (b.tape && b.tape->evaluated) b.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override {
        if (i == 0) return a;
        if (i == 1) return b;
        throw std::out_of_range("Arctan2Primitive input index");
    }
};

// arcsin: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class ArcsinPrimitive : public Primitive {
public:
    matrix input;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    ArcsinPrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : input(ensure_graph_ready(ins[0])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        input.update_from_trace();
        if (recurse(input, t)) { input.tape->eval_cpu(input, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::arcsin_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            input.update_from_trace();
            if (recurse(input, t)) {
                input.tape->eval_metal(input, t);
            } else { ensure_metal_buffer(input); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::arcsin_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix& g) override { return {g / matrix::sqrt(1.0f - input * input)}; }
    matrix jvp(std::vector<matrix>& t) override { return t[0] / matrix::sqrt(1.0f - input * input); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (input.tape) {
            if (input.tape->invalidate_pass(id)) inv = true;
            if (input.tape->version > version) inv = true;
            new_version = std::max(new_version, input.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) input.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {input}; }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t) override { return input; }
};

// floor: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class FloorPrimitive : public Primitive {
public:
    matrix input;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    FloorPrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : input(ensure_graph_ready(ins[0])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        input.update_from_trace();
        if (recurse(input, t)) { input.tape->eval_cpu(input, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::floor_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            input.update_from_trace();
            if (recurse(input, t)) {
                input.tape->eval_metal(input, t);
            } else { ensure_metal_buffer(input); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::floor_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix&) override { return {matrix::zeros(std::vector<size_m>(input.shape(), input.shape() + input.dims), dtype::Float)}; }
    matrix jvp(std::vector<matrix>&) override { return matrix::zeros(output_shape, dtype::Float); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (input.tape) {
            if (input.tape->invalidate_pass(id)) inv = true;
            if (input.tape->version > version) inv = true;
            new_version = std::max(new_version, input.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) input.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {input}; }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t) override { return input; }
};

// greater: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class GreaterPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    GreaterPrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : a(ensure_graph_ready(ins[0])), b(ensure_graph_ready(ins[1])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        a.update_from_trace();
        if (recurse(a, t)) { a.tape->eval_cpu(a, t); }
        b.update_from_trace();
        if (recurse(b, t)) { b.tape->eval_cpu(b, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::greater_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            a.update_from_trace();
            if (recurse(a, t)) {
                a.tape->eval_metal(a, t);
            } else { ensure_metal_buffer(a); }
            b.update_from_trace();
            if (recurse(b, t)) {
                b.tape->eval_metal(b, t);
            } else { ensure_metal_buffer(b); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::greater_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix&) override { return {matrix::zeros(std::vector<size_m>(a.shape(), a.shape() + a.dims), dtype::Float), matrix::zeros(std::vector<size_m>(b.shape(), b.shape() + b.dims), dtype::Float)}; }
    matrix jvp(std::vector<matrix>&) override { return matrix::zeros(output_shape, dtype::Float); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (a.tape) {
            if (a.tape->invalidate_pass(id)) inv = true;
            if (a.tape->version > version) inv = true;
            new_version = std::max(new_version, a.tape->version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(id)) inv = true;
            if (b.tape->version > version) inv = true;
            new_version = std::max(new_version, b.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) a.tape->clear_trace_checks();
        if (b.tape && b.tape->evaluated) b.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override {
        if (i == 0) return a;
        if (i == 1) return b;
        throw std::out_of_range("GreaterPrimitive input index");
    }
};

// less: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class LessPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    LessPrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : a(ensure_graph_ready(ins[0])), b(ensure_graph_ready(ins[1])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        a.update_from_trace();
        if (recurse(a, t)) { a.tape->eval_cpu(a, t); }
        b.update_from_trace();
        if (recurse(b, t)) { b.tape->eval_cpu(b, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::less_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            a.update_from_trace();
            if (recurse(a, t)) {
                a.tape->eval_metal(a, t);
            } else { ensure_metal_buffer(a); }
            b.update_from_trace();
            if (recurse(b, t)) {
                b.tape->eval_metal(b, t);
            } else { ensure_metal_buffer(b); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::less_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix&) override { return {matrix::zeros(std::vector<size_m>(a.shape(), a.shape() + a.dims), dtype::Float), matrix::zeros(std::vector<size_m>(b.shape(), b.shape() + b.dims), dtype::Float)}; }
    matrix jvp(std::vector<matrix>&) override { return matrix::zeros(output_shape, dtype::Float); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (a.tape) {
            if (a.tape->invalidate_pass(id)) inv = true;
            if (a.tape->version > version) inv = true;
            new_version = std::max(new_version, a.tape->version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(id)) inv = true;
            if (b.tape->version > version) inv = true;
            new_version = std::max(new_version, b.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) a.tape->clear_trace_checks();
        if (b.tape && b.tape->evaluated) b.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override {
        if (i == 0) return a;
        if (i == 1) return b;
        throw std::out_of_range("LessPrimitive input index");
    }
};

// logical_and: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class LogicalAndPrimitive : public Primitive {
public:
    matrix a;
    matrix b;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    LogicalAndPrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : a(ensure_graph_ready(ins[0])), b(ensure_graph_ready(ins[1])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        a.update_from_trace();
        if (recurse(a, t)) { a.tape->eval_cpu(a, t); }
        b.update_from_trace();
        if (recurse(b, t)) { b.tape->eval_cpu(b, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::logical_and_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            a.update_from_trace();
            if (recurse(a, t)) {
                a.tape->eval_metal(a, t);
            } else { ensure_metal_buffer(a); }
            b.update_from_trace();
            if (recurse(b, t)) {
                b.tape->eval_metal(b, t);
            } else { ensure_metal_buffer(b); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::logical_and_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix&) override { return {matrix::zeros(std::vector<size_m>(a.shape(), a.shape() + a.dims), dtype::Float), matrix::zeros(std::vector<size_m>(b.shape(), b.shape() + b.dims), dtype::Float)}; }
    matrix jvp(std::vector<matrix>&) override { return matrix::zeros(output_shape, dtype::Float); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (a.tape) {
            if (a.tape->invalidate_pass(id)) inv = true;
            if (a.tape->version > version) inv = true;
            new_version = std::max(new_version, a.tape->version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(id)) inv = true;
            if (b.tape->version > version) inv = true;
            new_version = std::max(new_version, b.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (a.tape && a.tape->evaluated) a.tape->clear_trace_checks();
        if (b.tape && b.tape->evaluated) b.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {a, b}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override {
        if (i == 0) return a;
        if (i == 1) return b;
        throw std::out_of_range("LogicalAndPrimitive input index");
    }
};

// where: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class WherePrimitive : public Primitive {
public:
    matrix cond;
    matrix a;
    matrix b;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    WherePrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : cond(ensure_graph_ready(ins[0])), a(ensure_graph_ready(ins[1])), b(ensure_graph_ready(ins[2])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        cond.update_from_trace();
        if (recurse(cond, t)) { cond.tape->eval_cpu(cond, t); }
        a.update_from_trace();
        if (recurse(a, t)) { a.tape->eval_cpu(a, t); }
        b.update_from_trace();
        if (recurse(b, t)) { b.tape->eval_cpu(b, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::where_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            cond.update_from_trace();
            if (recurse(cond, t)) {
                cond.tape->eval_metal(cond, t);
            } else { ensure_metal_buffer(cond); }
            a.update_from_trace();
            if (recurse(a, t)) {
                a.tape->eval_metal(a, t);
            } else { ensure_metal_buffer(a); }
            b.update_from_trace();
            if (recurse(b, t)) {
                b.tape->eval_metal(b, t);
            } else { ensure_metal_buffer(b); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::where_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix& g) override {
        matrix zero = matrix::scalar(0, g.type);
        return {matrix::zeros(std::vector<size_m>(cond.shape(), cond.shape() + cond.dims), dtype::Float),
                matrix::where(cond, g, zero).unbroadcast_shape(a.shape(), a.dims),
                matrix::where(cond, zero, g).unbroadcast_shape(b.shape(), b.dims)};
    }
    matrix jvp(std::vector<matrix>& t) override { return matrix::where(cond, t[1], t[2]); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (cond.tape) {
            if (cond.tape->invalidate_pass(id)) inv = true;
            if (cond.tape->version > version) inv = true;
            new_version = std::max(new_version, cond.tape->version);
        }
        if (a.tape) {
            if (a.tape->invalidate_pass(id)) inv = true;
            if (a.tape->version > version) inv = true;
            new_version = std::max(new_version, a.tape->version);
        }
        if (b.tape) {
            if (b.tape->invalidate_pass(id)) inv = true;
            if (b.tape->version > version) inv = true;
            new_version = std::max(new_version, b.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (cond.tape && cond.tape->evaluated) cond.tape->clear_trace_checks();
        if (a.tape && a.tape->evaluated) a.tape->clear_trace_checks();
        if (b.tape && b.tape->evaluated) b.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {cond, a, b}; }
    uint32_t num_inputs() const override { return 3; }
    matrix& input_at(uint32_t i) override {
        if (i == 0) return cond;
        if (i == 1) return a;
        if (i == 2) return b;
        throw std::out_of_range("WherePrimitive input index");
    }
};

// arange: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class ArangePrimitive : public Primitive {
public:
    matrix start;
    matrix step;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    ArangePrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : start(ensure_graph_ready(ins[0])), step(ensure_graph_ready(ins[1])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        start.update_from_trace();
        if (recurse(start, t)) { start.tape->eval_cpu(start, t); }
        step.update_from_trace();
        if (recurse(step, t)) { step.tape->eval_cpu(step, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::arange_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            start.update_from_trace();
            if (recurse(start, t)) {
                start.tape->eval_metal(start, t);
            } else { ensure_metal_buffer(start); }
            step.update_from_trace();
            if (recurse(step, t)) {
                step.tape->eval_metal(step, t);
            } else { ensure_metal_buffer(step); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::arange_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix&) override { return {matrix::zeros(std::vector<size_m>(start.shape(), start.shape() + start.dims), dtype::Float), matrix::zeros(std::vector<size_m>(step.shape(), step.shape() + step.dims), dtype::Float)}; }
    matrix jvp(std::vector<matrix>&) override { return matrix::zeros(output_shape, dtype::Float); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (start.tape) {
            if (start.tape->invalidate_pass(id)) inv = true;
            if (start.tape->version > version) inv = true;
            new_version = std::max(new_version, start.tape->version);
        }
        if (step.tape) {
            if (step.tape->invalidate_pass(id)) inv = true;
            if (step.tape->version > version) inv = true;
            new_version = std::max(new_version, step.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (start.tape && start.tape->evaluated) start.tape->clear_trace_checks();
        if (step.tape && step.tape->evaluated) step.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {start, step}; }
    uint32_t num_inputs() const override { return 2; }
    matrix& input_at(uint32_t i) override {
        if (i == 0) return start;
        if (i == 1) return step;
        throw std::out_of_range("ArangePrimitive input index");
    }
};

// full: owns its graph lifecycle and dispatches its own CPU and Metal backends.
class FullPrimitive : public Primitive {
public:
    matrix value;
    ElementwiseDims collapsed_dims;
    std::vector<size_m> output_shape;
    FullPrimitive(const std::vector<matrix>& ins, const std::vector<size_m>& shape)
        : value(ensure_graph_ready(ins[0])), output_shape(shape) {}

    void eval_cpu(matrix& out, EvalType t) override {
        value.update_from_trace();
        if (recurse(value, t)) { value.tape->eval_cpu(value, t); }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        matrix::full_backend_cpu(out);
    }

    void eval_metal(matrix& out, EvalType t) override {
        // Empty outputs require no input data and cannot have a Metal wrapper.
        if (out.total_size) {
            value.update_from_trace();
            if (recurse(value, t)) {
                value.tape->eval_metal(value, t);
            } else { ensure_metal_buffer(value); }
        }
        if (!out.buffer) {
            if (out_buffer) {
                out.buffer = out_buffer;
                out.metalBuffer = out_metal_buffer;
                out.refCount = out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.total_size ? out.effectiveBufferSize() * dtype_size(out.type) : 0];
                begin_output_refcount(out);
                if (out.total_size) out.buildMetalBuffer();
                out_buffer = static_cast<uint8_t*>(out.buffer);
                out_metal_buffer = out.metalBuffer;
                out_refcount = out.refCount;
                out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // CPU -> Metal rerun: build/adopt the wrapper during COMPILE, never EXECUTE.
        if (out.total_size && !out_metal_buffer) {
            out.buildMetalBuffer(); out_metal_buffer = out.metalBuffer;
        } else if (out.total_size && !out.metalBuffer) {
            out.metalBuffer = out_metal_buffer;
        }
        if (t == EvalType::COMPILE_TRACE) return;
        if (evaluated) return;
        evaluated = true;
        if (out.total_size) matrix::full_backend_gpu(out);
    }

    std::vector<matrix> vjp(matrix& g) override { return {g.unbroadcast_shape(value.shape(), value.dims)}; }
    matrix jvp(std::vector<matrix>& t) override { return matrix::full(output_shape, t[0], t[0].type); }

    bool invalidate_pass(uint64_t id) override {
        if (last_visited_pass_id == id) return !evaluated;
        last_visited_pass_id = id;
        bool inv = false;
        uint64_t new_version = version;
        if (value.tape) {
            if (value.tape->invalidate_pass(id)) inv = true;
            if (value.tape->version > version) inv = true;
            new_version = std::max(new_version, value.tape->version);
        }
        if (inv) { evaluated = false; version = new_version; }
        return inv;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (value.tape && value.tape->evaluated) value.tape->clear_trace_checks();
    }
    matrix vmap(std::function<matrix(const matrix&)>, std::vector<int>) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override { return {value}; }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t) override { return value; }
};

class ArgMaxPrimitive : public Primitive {
public:
    matrix input;
    int axis;
    bool keepdims;
    
    CollapsedDims_2 collapsed_dims;
    bool has_collapsed_dims = false;

    ArgMaxPrimitive(matrix& input_mat, int input_axis, bool input_keepdims) 
        : input(input_mat), axis(input_axis), keepdims(input_keepdims) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        input.argmax(out, axis, keepdims, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        input.argmax(out, axis, keepdims, ExecutionDevice::METAL);
    }
    // No gradient: one zero per input, since build_grad_graph pairs vjp()[i] with get_inputs()[i].
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<size_m> in_shape(input.shape(), input.shape() + input.dims);
        return { matrix::zeros(in_shape, input.type) };
    }
    matrix jvp(std::vector<matrix>& tangents) override { return matrix(0, dtype::UInt8); }
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }
        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

class ArgMinPrimitive : public Primitive {
public:
    matrix input;
    int axis;
    bool keepdims;
    
    CollapsedDims_2 collapsed_dims;
    bool has_collapsed_dims = false;

    ArgMinPrimitive(matrix& input_mat, int input_axis, bool input_keepdims) 
        : input(input_mat), axis(input_axis), keepdims(input_keepdims) {}

    void eval_cpu(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_cpu(input, eval_type); };
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        input.argmin(out, axis, keepdims, ExecutionDevice::CPU);
    }

    void eval_metal(matrix &out, EvalType eval_type) override {
        input.update_from_trace();
        if (recurse(input, eval_type)) { input.tape->eval_metal(input, eval_type); } else {
            ensure_metal_buffer(input);
        }
        if (!out.buffer) {
            if (out.tape->out_buffer) {
                out.buffer = out.tape->out_buffer;
                out.metalBuffer = out.tape->out_metal_buffer;
                out.refCount = out.tape->out_refcount;
                out.refCount->fetch_add(1);
            } else {
                out.buffer = new uint8_t[out.effectiveBufferSize() * dtype_size(out.type)];
                begin_output_refcount(out);
                out.buildMetalBuffer();

                out.tape->out_buffer = (uint8_t*)out.buffer;
                out.tape->out_metal_buffer = out.metalBuffer;
                out.tape->out_refcount = out.refCount;
                out.tape->out_refcount->fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Owning node: build this output's Metal wrapper here, during COMPILE (before the
        // COMPILE_TRACE return). eval_cpu() never builds wrappers, so if this graph last ran on
        // the CPU, `out` already has memory - the allocation branch above is skipped - but no
        // wrapper, and in the DFS this is the only place left to give it one. On EXECUTE
        // out_metal_buffer is already set, so this is a no-op.
        // See .agents/MemoryManagement.md, "CPU -> Metal rerun".
        if (!out_metal_buffer) {
            out.buildMetalBuffer();
            out_metal_buffer = out.metalBuffer;
        }
        if (eval_type == EvalType::COMPILE_TRACE) {return;}
        if (evaluated) {return;} else {evaluated = true;}
        input.argmin(out, axis, keepdims, ExecutionDevice::METAL);
    }
    // No gradient: one zero per input, since build_grad_graph pairs vjp()[i] with get_inputs()[i].
    std::vector<matrix> vjp(matrix& grad_out) override {
        std::vector<size_m> in_shape(input.shape(), input.shape() + input.dims);
        return { matrix::zeros(in_shape, input.type) };
    }
    matrix jvp(std::vector<matrix>& tangents) override { return matrix(0, dtype::UInt8); }
    bool invalidate_pass(uint64_t current_pass_id) override {
        if (this->last_visited_pass_id == current_pass_id) return !this->evaluated;
        this->last_visited_pass_id = current_pass_id;

        bool inv = false;
        uint64_t new_version = this->version;
        if (input.tape) {
            if (input.tape->invalidate_pass(current_pass_id)) { inv = true; }
            if (input.tape->version > this->version) inv = true;
            new_version = std::max(input.tape->version, new_version);
        }
        if (inv) {
            this->evaluated = false;
            this->version = new_version;
            return true;
        }
        return false;
    }
    void clear_trace_checks() override {
        evaluated = false;
        if (input.tape && input.tape->evaluated) {input.tape->clear_trace_checks(); }
    };
    matrix vmap(std::function<matrix(const matrix &)> func, std::vector<int> in_axis) override { return matrix(0, dtype::UInt8); }
    std::vector<matrix> get_inputs() override {
        return {input};
    }
    uint32_t num_inputs() const override { return 1; }
    matrix& input_at(uint32_t i) override { return input; }
};

