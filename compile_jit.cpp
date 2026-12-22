//
//  compile_jit.cpp
//  matrix
//
//  Created by Aditya Dudeja on 23/12/26.
//

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// ---- Compiled graphs (jit_graph_gpu, multi_jit_graph_gpu) ----
// See .agents/MemoryManagement.md §8.2. stage_io = false: inputs must match the sample's layout and
// every output must own a node of its own, else the build or the call throws. stage_io = true: the
// graph is built on contiguous inputs, and inputs and outputs that don't fit are copied.

// The graph's input slot, under a SwapLeafPrimitive: the sample's layout (contiguous with stage_io),
// on a handle of its own. Never the sample's own handle: overwriting a tape sample's tape leaked its
// primitive and buffer.
static matrix make_jit_placeholder(const matrix& sample, bool stage_io) {
    matrix placeholder(sample.dims, sample.type);
    memcpy(placeholder.shape(), sample.shape(), sample.dims * sizeof(size_m));
    if (stage_io) placeholder.calcStrides();
    else {
        memcpy(placeholder.strides(), sample.strides(), sample.dims * sizeof(size_m));
        placeholder.flags = sample.flags & ~NON_OWNERSHIP_FLAG;
    }
    placeholder.total_size = sample.total_size;
    // Zeros, not the sample's values: the graph is only traced and compiled on it, never run.
    placeholder.buffer = new uint8_t[placeholder.effectiveBufferSize() * dtype_size(sample.type)]();
    placeholder.begin_refcount();
    placeholder.buildMetalBuffer();
    placeholder.tape = new SwapLeafPrimitive(placeholder);
    return placeholder;
}

// The node that owns m's memory: m, or the end of its chain of views.
static const matrix& jit_owning_node(const matrix& m) {
    const matrix* node = &m;
    while (node->tape) {
        matrix* borrowed = node->tape->get_borrowed_input();
        if (!borrowed) break;
        node = borrowed;
    }
    return *node;
}

// Each call hands its output's buffer to the node that owns the compiled output's memory, so the
// graph writes straight into it. That needs the node to be computed by the graph, the output to span
// its whole buffer, and (with several outputs) no earlier output to own it. Otherwise the build
// throws, or with stage_io the graph ends with a contiguous copy. (A new matrix, not `output = ...`:
// assigning to a view such as a slice copies into it.)
static matrix check_and_stage_output(matrix output, bool stage_io, const std::vector<matrix>& earlier = {}) {
    const matrix& owner = jit_owning_node(output);
    const char* why = nullptr;
    if (!owner.tape || owner.tape->num_inputs() == 0 || typeid(*owner.tape) == typeid(MultiInputCompilePrimitive))
        why = "is an input, a leaf or a nested multi-output jit's output, not a node the graph computes";
    else if (owner.effectiveBufferSize() * dtype_size(owner.type) != output.effectiveBufferSize() * dtype_size(output.type))
        why = "is a slice or complex part of a node, smaller than the node's buffer";
    else if (std::any_of(earlier.begin(), earlier.end(), [&](const matrix& e) { return jit_owning_node(e).tape == owner.tape; }))
        why = "shares its node with an earlier output";
    if (!why) return output;
    if (!stage_io) throw std::invalid_argument(std::string("matrix: jit => an output ") + why + "; return a copy of it, or build with stage_io = true");
    return matrix::contiguous(output, true);
}

// A call's input, checked against the placeholder the kernels were compiled for. Another shape or
// dtype always throws (a smaller input was read out of bounds). Other strides throw too, or with
// stage_io are copied contiguous.
static matrix check_and_stage_input(const matrix& input, const matrix& placeholder, bool stage_io) {
    if (input.type != placeholder.type || input.dims != placeholder.dims
        || !std::equal(input.shape(), input.shape() + input.dims, placeholder.shape()))
        throw std::invalid_argument("matrix: jit => the input's shape or dtype differs from the sample the graph was compiled for");
    const char* why = nullptr;
    for (uint32_t d = 0; d < input.dims; d++)
        if (input.shape()[d] > 1 && input.strides()[d] != placeholder.strides()[d]) why = "the input's strides differ from the sample's";
    if (why && !stage_io) throw std::invalid_argument(std::string("matrix: jit => ") + why + "; pass a copy, or build with stage_io = true");
    if (why) return matrix::contiguous(input);
    return input;
}

static std::vector<matrix> check_and_stage_inputs(const std::vector<matrix>& inputs, const std::vector<matrix>& placeholders, bool stage_io) {
    if (inputs.size() != placeholders.size())
        throw std::invalid_argument("matrix: jit => expected " + std::to_string(placeholders.size()) + " inputs, got " + std::to_string(inputs.size()));
    std::vector<matrix> fitted;
    fitted.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); i++) fitted.push_back(check_and_stage_input(inputs[i], placeholders[i], stage_io));
    return fitted;
}

std::function<std::vector<matrix>(const std::vector<matrix>&)> matrix::multi_jit_graph_gpu(std::function<std::vector<matrix>(std::vector<matrix>)> func, const std::vector<matrix>& sample_inputs, bool stage_io) {
    std::vector<matrix> placeholders;
    for (const auto& sample : sample_inputs) placeholders.push_back(make_jit_placeholder(sample, stage_io));

    auto fn = std::make_shared<std::function<std::vector<matrix>(std::vector<matrix>)>>(std::move(func));
    std::vector<matrix> traced = (*fn)(placeholders);
    std::vector<matrix> inner_outputs;
    for (auto& o : traced) inner_outputs.push_back(check_and_stage_output(o, stage_io, inner_outputs));
    for (auto& i : inner_outputs) i.compile_metal();
    for (auto& p : placeholders) p.releaseBuffer();

    return [placeholders, inner_outputs, stage_io, fn](const std::vector<matrix>& inputs) mutable -> std::vector<matrix> {
        for (auto& i : inputs) ensure_graph_ready(i);
        std::vector<matrix> fitted = check_and_stage_inputs(inputs, placeholders, stage_io);

        // One MultiInputCompilePrimitive per output, each its output's tape; see MemoryManagement.md §8.3.
        // The outputs are shaped in place, after any copy: copying an empty tapeless matrix is a deep copy,
        // which repacks its strides, so a transposed or broadcast output came back with contiguous ones.
        std::vector<matrix> outer_outputs;
        outer_outputs.reserve(inner_outputs.size());
        for (auto& o : inner_outputs) {
            matrix& out = outer_outputs.emplace_back(o.dims, o.type);
            out.set_array_desc(o.array_desc);
            out.total_size = o.total_size;
            out.flags = o.flags;
        }

        std::vector<MultiInputCompilePrimitive*> prims;
        for (size_t i = 0; i < outer_outputs.size(); i++) {
            prims.push_back(new MultiInputCompilePrimitive(fitted, placeholders, inner_outputs, outer_outputs, (int)i, fn));
        }

        // Patch the tape pointers on the local outer_outputs and the copies stored inside the primitives
        for (size_t i = 0; i < outer_outputs.size(); i++) {
            outer_outputs[i].tape = prims[i];
            for (auto p : prims) {
                matrix& out = p->outer_outputs[i];
                out.set_array_desc(inner_outputs[i].array_desc);
                out.total_size = inner_outputs[i].total_size;
                out.flags = inner_outputs[i].flags;
                out.tape = prims[i];
            }
        }
        for (auto p : prims) p->siblings = prims;
        return outer_outputs;
    };
}


std::function<matrix(const matrix&)> matrix::jit_graph_gpu(std::function<matrix(matrix)> func, const matrix& sample, bool stage_io) {
    matrix placeholder = make_jit_placeholder(sample, stage_io);
    auto fn = std::make_shared<std::function<matrix(matrix)>>(std::move(func));
    matrix output = check_and_stage_output((*fn)(placeholder), stage_io);
    output.compile_metal();
    placeholder.releaseBuffer();
    
    return [placeholder, output, stage_io, fn](const matrix& input) mutable -> matrix {
        ensure_graph_ready(input);
        matrix fitted = check_and_stage_input(input, placeholder, stage_io);
        matrix returnable_output(output.dims, output.type);
        returnable_output.set_array_desc(output.array_desc);
        returnable_output.total_size = output.total_size;
        returnable_output.flags = output.flags;
        returnable_output.tape = new CompiledNodePrimitive(fitted, placeholder, output, fn);
        return returnable_output;
    };
}
