//
//  autograd.cpp
//  matrix
//
//  Created by Aditya Dudeja on 23/12/26.
//

#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

matrix matrix::build_grad_graph(matrix& output_node, matrix& sample_input_node) {
    // Pointers to the graph's own matrices (the output, and the primitives' input members via
    // input_at()): get_inputs() would copy every handle, a vector allocation plus refcount atomics.
    std::vector<matrix*> topo;
    std::unordered_map<void*, bool> depends;
    std::unordered_map<void*, matrix> grads;
    
    auto get_id = [](const matrix& m) -> void* {
        return m.tape ? m.tape : m.buffer;
    };
    
    std::function<void(matrix&)> dfs = [&](matrix& m) {
        void* uuid = get_id(m);
        if (depends.count(uuid)) return;
        
        bool dependent_input = false;
        if (m.tape) {
            for (uint32_t i = 0; i < m.tape->num_inputs(); i++) {
                matrix& inp = m.tape->input_at(i);
                dfs(inp);
                if (depends[get_id(inp)])
                    dependent_input = true;
                
            }
        }
        
        if (uuid == get_id(sample_input_node) || dependent_input)
            depends[uuid] = true;
        else
            depends[uuid] = false;
        
        topo.push_back(&m);
    };
    
    dfs(output_node);
    if (!depends[get_id(output_node)]) return sample_input_node.zeros();
    
    grads.insert({get_id(output_node), output_node.ones()});
    
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        matrix& m = **it;
        // A leaf (no tape, or a Leaf/SwapLeaf/generator: no inputs), or a node that isn't dependent.
        if (!m.tape || m.tape->num_inputs() == 0 || !depends[get_id(m)]) { continue; }
        matrix current_grad = grads.at(get_id(m));
        
        auto input_grads = m.tape->vjp(current_grad);
        uint32_t num_inputs = m.tape->num_inputs();
        if (input_grads.size() != num_inputs) {
            throw std::logic_error("matrix: build_grad_graph => a vjp returned " + std::to_string(input_grads.size()) + " gradients for " + std::to_string(num_inputs) + " inputs");
        }
        
        for (uint32_t i = 0; i < num_inputs; i++) {
            void* in_id = get_id(m.tape->input_at(i));
            auto it = grads.find(in_id);
            if (!depends[in_id]) continue; // node is dependent but one of its input is not
            if (it != grads.end()) {
                // Already exists, accumulate!
                it->second = it->second + input_grads[i];
            } else {
                // Doesn't exist, safely insert it!
                grads.insert({in_id, input_grads[i]});
            }
        }
    }
    auto it = grads.find(get_id(sample_input_node));
    if (it != grads.end()) {
        return it->second;
    }
    return sample_input_node.zeros();
}

// Like MLX: a gradient is only defined for a function returning a single element. Seeding a
// bigger output with ones() would silently differentiate its sum instead (use build_grad_graph
// for that).
static void require_scalar_output(const matrix& value) {
    size_t n = 1;
    for (int i = 0; i < value.dims; i++) n *= value.shape()[i];
    if (n == 1) return;
    std::string shape = "(";
    for (int i = 0; i < value.dims; i++) shape += (i ? ", " : "") + std::to_string(value.shape()[i]);
    shape += ")";
    throw std::invalid_argument("[value_and_grad] The return value of the function whose gradient we want to compute should be a scalar array; but " + shape + " was returned.");
}

std::function<std::pair<matrix, std::vector<matrix>>(const std::vector<matrix>&)> matrix::value_and_grad(std::function<matrix(std::vector<matrix>)> fn) {
    return [fn](const std::vector<matrix>& params) {
        // A node per parameter, as MLX does: passed twice, or built from another one, a parameter would
        // otherwise share its gradient with the other's. See .agents/MemoryManagement.md §8.5.
        std::vector<matrix> inputs;
        inputs.reserve(params.size());
        for (auto& p : params) inputs.push_back(copy(p));
        matrix value = fn(inputs);
        require_scalar_output(value);
        std::vector<matrix> outputs = {value};
        std::vector<matrix> grads = build_grad_graph(outputs, inputs);
        return std::make_pair(value, grads);
    };
}

std::function<std::pair<matrix, matrix>(const matrix&)> matrix::value_and_grad(std::function<matrix(matrix)> fn) {
    return [fn](const matrix& params) {
        matrix input = copy(params);
        matrix value = fn(input);
        require_scalar_output(value);
        matrix grads = build_grad_graph(value, input);
        return std::make_pair(value, grads);
    };
}

std::function<std::vector<matrix>(const std::vector<matrix>&)> matrix::grad(std::function<matrix(std::vector<matrix>)> fn) {
    auto vg = value_and_grad(fn);
    return [vg](const std::vector<matrix>& params) { return vg(params).second; };
}

std::function<matrix(const matrix&)> matrix::grad(std::function<matrix(matrix)> fn) {
    auto vg = value_and_grad(fn);
    return [vg](const matrix& params) { return vg(params).second; };
}

// One reverse pass for all first derivatives, then one more per parameter in argnums (all when
// empty): d_i = df/dp_i, and d(d_i)/dp_i = d2f/dp_i^2. Each d_i is differentiated alone, so no
// mixed terms (d2f/dp_i dp_j) leak in. For a batch of independent points (fn returning their
// sum), every second derivative is per point.
std::function<matrix(const std::vector<matrix>&)> matrix::laplacian(std::function<matrix(std::vector<matrix>)> fn, std::vector<int> argnums) {
    auto df = grad(fn);
    return [df, argnums](const std::vector<matrix>& params) {
        std::vector<matrix> inputs;   // a node per parameter for the second pass too, as in value_and_grad
        inputs.reserve(params.size());
        for (auto& p : params) inputs.push_back(copy(p));
        std::vector<matrix> d = df(inputs);
        std::vector<int> axes = argnums;
        if (axes.empty()) for (int i = 0; i < (int)params.size(); i++) axes.push_back(i);
        matrix lap(0, dtype::Float);
        for (size_t k = 0; k < axes.size(); k++) {
            int i = axes[k] < 0 ? axes[k] + (int)params.size() : axes[k];   // -1 = last parameter
            if (i < 0 || i >= (int)params.size()) throw std::out_of_range("matrix: laplacian => argnum out of range");
            matrix d2 = build_grad_graph(d[i], inputs[i]);
            lap = k == 0 ? d2 : lap + d2;
        }
        return lap;
    };
}

std::vector<matrix> matrix::build_grad_graph(std::vector<matrix>& output_nodes, std::vector<matrix>& sample_input_nodes, const std::vector<matrix>& output_grads) {
    // Pointers to the graph's own matrices (the output, and the primitives' input members via
    // input_at()): get_inputs() would copy every handle, a vector allocation plus refcount atomics.
    std::vector<matrix*> topo;
    std::unordered_map<void*, bool> depends;
    std::unordered_map<void*, matrix> grads;
    
    auto get_id = [](const matrix& m) -> void* {
        return m.tape ? m.tape : m.buffer;
    };
    
    std::unordered_set<void*> param_ids;
    for (auto& sample_input_node : sample_input_nodes) {
        param_ids.insert(get_id(sample_input_node));
    }
    
    std::function<void(matrix&)> dfs = [&](matrix& m) {
        void* uuid = get_id(m);
        if (depends.count(uuid)) return;
        
        bool dependent_input = false;
        if (m.tape) {
            for (uint32_t i = 0; i < m.tape->num_inputs(); i++) {
                matrix& inp = m.tape->input_at(i);
                dfs(inp);
                if (depends[get_id(inp)])
                    dependent_input = true;
            }
        }
        
        if (param_ids.count(uuid) || dependent_input)
            depends[uuid] = true;
        else
            depends[uuid] = false;
        
        topo.push_back(&m);
    };
    
    for (size_t i = 0; i < output_nodes.size(); i++) {
        matrix& output_node = output_nodes[i];
        dfs(output_node);
        if (depends[get_id(output_node)])
            grads.insert({get_id(output_node), output_grads.empty() ? output_node.ones() : output_grads[i]});
    }
    
    
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        matrix& m = **it;
        // A leaf (no tape, or a Leaf/SwapLeaf/generator: no inputs), or a node that isn't dependent.
        if (!m.tape || m.tape->num_inputs() == 0 || !depends[get_id(m)]) { continue; }
        auto g = grads.find(get_id(m));
        if (g == grads.end()) { continue; } // dependent, but no output's gradient reaches it
        matrix current_grad = g->second;
        
        auto input_grads = m.tape->vjp(current_grad);
        uint32_t num_inputs = m.tape->num_inputs();
        if (input_grads.size() != num_inputs) {
            throw std::logic_error("matrix: build_grad_graph => a vjp returned " + std::to_string(input_grads.size()) + " gradients for " + std::to_string(num_inputs) + " inputs");
        }
        
        for (uint32_t i = 0; i < num_inputs; i++) {
            void* in_id = get_id(m.tape->input_at(i));
            if (!depends[in_id]) continue; // node is dependent but one of its input is not
            auto it = grads.find(in_id);
            if (it != grads.end()) {
                // Already exists, accumulate!
                it->second = it->second + input_grads[i];
            } else {
                // Doesn't exist, safely insert it!
                grads.insert({in_id, input_grads[i]});
            }
        }
    }
    std::vector<matrix> grad_out;
    
    for (auto& sample_input_node: sample_input_nodes) {
        auto it = grads.find(get_id(sample_input_node));
        if (it != grads.end()) {
            grad_out.push_back(it->second);
        } else {
            // If it wasn't used in the graph, the gradient is just 0 but was part of the function to be derivated like f(x,y)=x^2 ; y isnt used so not part of graph but part of function
            grad_out.push_back(sample_input_node.zeros());
        }
    }
    return grad_out;
}
