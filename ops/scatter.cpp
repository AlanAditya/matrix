//
//  scatter.cpp
//  matrix
//
//  Created by Aditya Dudeja on 23/12/26.
//

#include <cstring>
#include <stdexcept>

matrix matrix::scatter(const matrix& dst, const matrix& indices, const matrix& updates, int axis, ScatterMode mode) {
    // dst      [s0 .. s_{a-1}, s_a,           s_{a+1} .. s_{n-1}]
    // indices                 [i0 .. i_{m-1}]
    // updates  broadcastable to take(dst, indices, axis)'s shape:
    //          [s0 .. s_{a-1}, i0 .. i_{m-1}, s_{a+1} .. s_{n-1}]
    // out      dst's shape and dtype
    if (dst.dims == 0) throw std::runtime_error("scatter: dst must have at least one dimension");
    if (axis < 0) axis += dst.dims;
    if (axis < 0 || axis >= (int)dst.dims) throw std::runtime_error("scatter: axis out of range");
    if (!is_integral(indices.type)) {
        throw std::runtime_error("scatter: indices must have an integer dtype");
    }
    uint32_t m = indices.dims;
    uint32_t r = dst.dims - 1 + m; // rank of the update space
    if (r > MAX_TENSOR_DIMS) throw std::runtime_error("scatter: update space exceeds MAX_TENSOR_DIMS");
    if (updates.dims > r) throw std::runtime_error("scatter: updates has more dimensions than take(dst, indices, axis)");

    matrix upd = (updates.type != dst.type) ? updates.astype(dst.type) : updates;

    matrix output(dst.dims, dst.type);
    memcpy(output.shape(), dst.shape(), dst.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    size_m upd_shape[MAX_TENSOR_DIMS];
    size_m out_strides[MAX_TENSOR_DIMS];
    size_m upd_strides[MAX_TENSOR_DIMS];
    size_m idx_strides[MAX_TENSOR_DIMS];
    for (uint32_t d = 0; d < r; d++) {
        bool is_idx_dim = d >= (uint32_t)axis && d < axis + m;
        if (d < (uint32_t)axis) {
            upd_shape[d] = dst.shape()[d];
            out_strides[d] = output.strides()[d];
        } else if (is_idx_dim) {
            upd_shape[d] = indices.shape()[d - axis];
            out_strides[d] = 0;
        } else {
            upd_shape[d] = dst.shape()[d - m + 1];
            out_strides[d] = output.strides()[d - m + 1];
        }
        idx_strides[d] = is_idx_dim ? indices.strides()[d - axis] : 0;

        // right-aligned broadcasting of updates onto the update space
        int ud = (int)d - (int)(r - upd.dims);
        if (ud < 0 || upd.shape()[ud] == 1) {
            upd_strides[d] = 0;
        } else if (upd.shape()[ud] == upd_shape[d]) {
            upd_strides[d] = upd.strides()[ud];
        } else {
            throw std::runtime_error("scatter: updates does not broadcast to take(dst, indices, axis)'s shape");
        }
    }

    ScatterPrimitive* prim = new ScatterPrimitive(dst, indices, upd, axis, mode);
    prim->collapsed_dims = collapse_dims(upd_shape, out_strides, upd_strides, idx_strides, r, INT32_MAX);
    prim->out_axis_stride = output.strides()[axis];
    prim->axis_size = dst.shape()[axis];
    size_m count = 1;
    for (uint32_t d = 0; d < r; d++) count *= upd_shape[d];
    prim->update_count = count;
    output.tape = prim;
    return output;
}

// The update space scatter() collapsed, with a rank-0 one (1-D dst, scalar index) as a single-element
// 1-D iteration.
static CollapsedDims_3 scatter_update_space(const ScatterPrimitive* primit) {
    CollapsedDims_3 res = primit->collapsed_dims;
    if (res.out_dims == 0) {
        res.out_dims = 1;
        res.shape[0] = 1;
        res.stridesA[0] = res.stridesB[0] = res.stridesC[0] = 0;
    }
    return res;
}

void matrix::scatter_backend_gpu(matrix& output) {
    ScatterPrimitive* primit = static_cast<ScatterPrimitive*>(output.tape);
    const matrix& dst = primit->dst;
    const matrix& indices = primit->indices;
    const matrix& updates = primit->updates;
    CollapsedDims_3 res = scatter_update_space(primit);
    uint32_t cdims = res.out_dims;
    size_m out_axis_stride = primit->out_axis_stride;
    size_m axis_size = primit->axis_size;
    int mode = (int)primit->mode;
    if (dst.total_size == 0) return;

    int typeCode = (int)output.type;
    int idxTypeCode = (int)indices.type;
    int kernel_code = cdims > 3 ? 3 : cdims - 1;

    // Before anything is encoded: this throws for 64-bit values, which have no kernel.
    if (primit->update_count && !GlobalGPUManager.ScatterInit_nd[typeCode][kernel_code][idxTypeCode]) {
        GlobalGPUManager.initScatter_nd(typeCode, kernel_code, idxTypeCode);
    }
    id<MTLComputePipelineState> pipeline = nil;
    pipeline = GlobalGPUManager.ScatterComputeState_nd[typeCode][kernel_code][idxTypeCode];

    // out starts as a copy of dst (blit when both are contiguous), then the scatter
    // kernel runs after it on the same command buffer.
    matrix::copyGPUinplace(output, dst, 0, Execution::Encode);
    if (primit->update_count == 0) return;

    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    [commandEncoder setComputePipelineState:pipeline];

    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, updates, 1);
    setBufferOrBytes(commandEncoder, indices, 2);
    [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:4];
    [commandEncoder setBytes:res.stridesC length:cdims * sizeof(size_m) atIndex:5];
    [commandEncoder setBytes:&out_axis_stride length:sizeof(size_m) atIndex:6];
    [commandEncoder setBytes:&axis_size length:sizeof(size_m) atIndex:7];
    [commandEncoder setBytes:&mode length:sizeof(int) atIndex:8];

    MTLSize _dispatchExecutionSize;
    if (cdims == 1) {
        _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
    } else if (cdims == 2) {
        _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
    } else if (cdims == 3) {
        _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
    } else {
        [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:9];
        int ndim = cdims;
        [commandEncoder setBytes:&ndim length:sizeof(int) atIndex:10];
        size_m threads_x = res.shape[cdims-1];
        size_m threads_y = res.shape[cdims-2];
        _dispatchExecutionSize = MTLSizeMake(threads_x, threads_y, primit->update_count / (threads_x * threads_y));
    }
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
}

// The index at position i of an integer buffer, for a path that reads one index per row (a block of 16+
// after the axis): a switch on the dtype each time costs nothing there, and keeps that path out of
// dispatch_int_type.
static inline long long scatter_index_at(dtype type, const void* buffer, size_m i) {
    switch (type) {
        case dtype::UInt8:  return ((const uint8_t*)buffer)[i];
        case dtype::UInt16: return ((const uint16_t*)buffer)[i];
        case dtype::UInt32: return ((const uint32_t*)buffer)[i];
        case dtype::UInt64: return (long long)((const uint64_t*)buffer)[i];
        case dtype::Int8:   return ((const int8_t*)buffer)[i];
        case dtype::Int16:  return ((const int16_t*)buffer)[i];
        case dtype::Int32:  return ((const int32_t*)buffer)[i];
        case dtype::Int64:  return ((const int64_t*)buffer)[i];
        default: throw std::runtime_error("scatter: indices must have an integer dtype");
    }
}

void matrix::scatter_set_cpu(matrix& output) {
    ScatterPrimitive* primit = static_cast<ScatterPrimitive*>(output.tape);
    if (primit->update_count == 0) return;
    const matrix& indices = primit->indices;
    const matrix& updates = primit->updates;
    CollapsedDims_3 res = scatter_update_space(primit);
    uint32_t cdims = res.out_dims;
    const long long axis_n = (long long)primit->axis_size;
    const size_m out_axis = primit->out_axis_stride;

    // Under 16 elements a memcpy call costs more than the copy, so short blocks go element by element.
    // The block: the last axis of the collapsed update space, when it's contiguous in out and in updates
    // and has one index (its index stride is 0). The collapse never merges across the scattered axis
    // (out's stride is 0 on the index's axes, the index's is 0 after them), so this is the contiguous
    // part of what comes after the axis. The block loops run over the collapsed axes before it.
    const uint32_t last = cdims - 1;
    const bool block_packed = res.stridesA[last] == 1 && res.stridesB[last] == 1 && res.stridesC[last] == 0
                              && res.shape[last] >= 16;
    const size_m block_n = res.shape[last];
    const int outer = (int)last;
    const size_m *o_shape = res.shape, *o_out = res.stridesA, *o_upd = res.stridesB, *o_idx = res.stridesC;

    if (block_packed) {
        // The whole block after the axis, one memcpy per index. memcpy only needs the byte count and the
        // index is read once per row, so this path needs neither dispatch: it's compiled once.
        const size_t es = dtype_size(output.type);
        const size_t bytes = block_n * es;
        uint8_t* out = (uint8_t*)output.buffer;
        const uint8_t* upd = (const uint8_t*)updates.buffer;
        if (outer == 1) {
            for (size_m i = 0; i < o_shape[0]; i++) {
                size_m out_gid = i * o_out[0];
                size_m upd_gid = i * o_upd[0];
                long long row = scatter_index_at(indices.type, indices.buffer, i * o_idx[0]);
                if (row < 0) row += axis_n;
                memcpy(out + (out_gid + row * out_axis) * es, upd + upd_gid * es, bytes);
            }
        } else if (outer == 2) {
            for (size_m i = 0; i < o_shape[0]; i++)
                for (size_m j = 0; j < o_shape[1]; j++) {
                    size_m out_gid = i * o_out[0] + j * o_out[1];
                    size_m upd_gid = i * o_upd[0] + j * o_upd[1];
                    long long row = scatter_index_at(indices.type, indices.buffer, i * o_idx[0] + j * o_idx[1]);
                    if (row < 0) row += axis_n;
                    memcpy(out + (out_gid + row * out_axis) * es, upd + upd_gid * es, bytes);
                }
        } else if (outer == 3) {
            for (size_m i = 0; i < o_shape[0]; i++)
                for (size_m j = 0; j < o_shape[1]; j++)
                    for (size_m k = 0; k < o_shape[2]; k++) {
                        size_m out_gid = i * o_out[0] + j * o_out[1] + k * o_out[2];
                        size_m upd_gid = i * o_upd[0] + j * o_upd[1] + k * o_upd[2];
                        long long row = scatter_index_at(indices.type, indices.buffer, i * o_idx[0] + j * o_idx[1] + k * o_idx[2]);
                        if (row < 0) row += axis_n;
                        memcpy(out + (out_gid + row * out_axis) * es, upd + upd_gid * es, bytes);
                    }
        } else {
            // no axes before the block (a scalar index on axis 0), or 4+: from a flat counter
            size_t count = 1;
            for (int d = 0; d < outer; d++) count *= o_shape[d];
            for (size_t n = 0; n < count; n++) {
                size_m rem = n, out_gid = 0, upd_gid = 0, idx_gid = 0;
                for (int d = outer - 1; d >= 0; d--) {
                    size_m c = rem % o_shape[d];
                    rem /= o_shape[d];
                    out_gid += c * o_out[d];
                    upd_gid += c * o_upd[d];
                    idx_gid += c * o_idx[d];
                }
                long long row = scatter_index_at(indices.type, indices.buffer, idx_gid);
                if (row < 0) row += axis_n;
                memcpy(out + (out_gid + row * out_axis) * es, upd + upd_gid * es, bytes);
            }
        }
        return;
    }

    // Element by element over the update space (take(dst, indices, axis)'s shape): A = out, B = updates,
    // C = indices. SET only moves elements, so their size is enough; indices in their own dtype.
    dispatch_size(output.type, output.buffer, [&](auto* out) {
        using T = std::remove_pointer_t<decltype(out)>;
        const T* upd = (const T*)updates.buffer;
        dispatch_int_type(indices.type, indices.buffer, [&](auto* idx) {
            if (cdims == 1) {
                for (size_m i = 0; i < res.shape[0]; i++) {
                    size_m out_gid = i * res.stridesA[0];
                    size_m upd_gid = i * res.stridesB[0];
                    long long row = (long long)idx[i * res.stridesC[0]];
                    if (row < 0) row += axis_n;
                    out[out_gid + row * out_axis] = upd[upd_gid];
                }
            } else if (cdims == 2) {
                for (size_m i = 0; i < res.shape[0]; i++)
                    for (size_m j = 0; j < res.shape[1]; j++) {
                        size_m out_gid = i * res.stridesA[0] + j * res.stridesA[1];
                        size_m upd_gid = i * res.stridesB[0] + j * res.stridesB[1];
                        long long row = (long long)idx[i * res.stridesC[0] + j * res.stridesC[1]];
                        if (row < 0) row += axis_n;
                        out[out_gid + row * out_axis] = upd[upd_gid];
                    }
            } else if (cdims == 3) {
                for (size_m i = 0; i < res.shape[0]; i++)
                    for (size_m j = 0; j < res.shape[1]; j++)
                        for (size_m k = 0; k < res.shape[2]; k++) {
                            size_m out_gid = i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2];
                            size_m upd_gid = i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2];
                            long long row = (long long)idx[i * res.stridesC[0] + j * res.stridesC[1] + k * res.stridesC[2]];
                            if (row < 0) row += axis_n;
                            out[out_gid + row * out_axis] = upd[upd_gid];
                        }
            } else {
                // rank 4+: the position from the flat counter, as the Metal kernel does
                for (size_t n = 0; n < primit->update_count; n++) {
                    size_m rem = n, out_gid = 0, upd_gid = 0, idx_gid = 0;
                    for (int d = (int)cdims - 1; d >= 0; d--) {
                        size_m c = rem % res.shape[d];
                        rem /= res.shape[d];
                        out_gid += c * res.stridesA[d];
                        upd_gid += c * res.stridesB[d];
                        idx_gid += c * res.stridesC[d];
                    }
                    long long row = (long long)idx[idx_gid];
                    if (row < 0) row += axis_n;
                    out[out_gid + row * out_axis] = upd[upd_gid];
                }
            }
        });
    });
}

// ADD / PROD / MAX / MIN on the CPU: op(out slot, update) for every update. They do arithmetic, so they
// need the value's real dtype. A negative index wraps once, as in MLX; also as in MLX, indices must be in
// range (no bounds check), so an unsigned one converts unchanged.
// Same layout as scatter_set_cpu: a packed block of 16+ after the axis is combined in one plain loop per
// index (which the compiler vectorizes), anything else element by element over the update space.
template <typename Op>
static void scatter_combine_cpu(matrix& output, Op op) {
    ScatterPrimitive* primit = static_cast<ScatterPrimitive*>(output.tape);
    if (primit->update_count == 0) return;
    const matrix& indices = primit->indices;
    const matrix& updates = primit->updates;
    CollapsedDims_3 res = scatter_update_space(primit);
    uint32_t cdims = res.out_dims;
    const long long axis_n = (long long)primit->axis_size;
    const size_m out_axis = primit->out_axis_stride;

    // The block: the last axis of the collapsed update space, when it's contiguous in out and in updates
    // and has one index (its index stride is 0). The collapse never merges across the scattered axis
    // (out's stride is 0 on the index's axes, the index's is 0 after them), so this is the contiguous
    // part of what comes after the axis. The block loops run over the collapsed axes before it.
    const uint32_t last = cdims - 1;
    const bool block_packed = res.stridesA[last] == 1 && res.stridesB[last] == 1 && res.stridesC[last] == 0
                              && res.shape[last] >= 16;
    const size_m block_n = res.shape[last];
    const int outer = (int)last;
    const size_m *o_shape = res.shape, *o_out = res.stridesA, *o_upd = res.stridesB, *o_idx = res.stridesC;

    dispatch_type(output.type, output.buffer, [&](auto* out) {
        using T = std::decay_t<decltype(*out)>;
        const T* upd = (const T*)updates.buffer;
        if (block_packed) {
            // The whole block after the axis, one loop per index. The index is read once per row, so this
            // path stays out of dispatch_int_type: the vectorized loop is compiled once per dtype.
            if (outer == 1) {
                for (size_m i = 0; i < o_shape[0]; i++) {
                    size_m out_gid = i * o_out[0];
                    size_m upd_gid = i * o_upd[0];
                    long long row = scatter_index_at(indices.type, indices.buffer, i * o_idx[0]);
                    if (row < 0) row += axis_n;
                    T* o = out + out_gid + row * out_axis;
                    const T* u = upd + upd_gid;
                    for (size_m x = 0; x < block_n; x++) op(o[x], u[x]);
                }
            } else if (outer == 2) {
                for (size_m i = 0; i < o_shape[0]; i++)
                    for (size_m j = 0; j < o_shape[1]; j++) {
                        size_m out_gid = i * o_out[0] + j * o_out[1];
                        size_m upd_gid = i * o_upd[0] + j * o_upd[1];
                        long long row = scatter_index_at(indices.type, indices.buffer, i * o_idx[0] + j * o_idx[1]);
                        if (row < 0) row += axis_n;
                        T* o = out + out_gid + row * out_axis;
                        const T* u = upd + upd_gid;
                        for (size_m x = 0; x < block_n; x++) op(o[x], u[x]);
                    }
            } else if (outer == 3) {
                for (size_m i = 0; i < o_shape[0]; i++)
                    for (size_m j = 0; j < o_shape[1]; j++)
                        for (size_m k = 0; k < o_shape[2]; k++) {
                            size_m out_gid = i * o_out[0] + j * o_out[1] + k * o_out[2];
                            size_m upd_gid = i * o_upd[0] + j * o_upd[1] + k * o_upd[2];
                            long long row = scatter_index_at(indices.type, indices.buffer, i * o_idx[0] + j * o_idx[1] + k * o_idx[2]);
                            if (row < 0) row += axis_n;
                            T* o = out + out_gid + row * out_axis;
                            const T* u = upd + upd_gid;
                            for (size_m x = 0; x < block_n; x++) op(o[x], u[x]);
                        }
            } else {
                // no axes before the block (a scalar index on axis 0), or 4+: from a flat counter
                size_t count = 1;
                for (int d = 0; d < outer; d++) count *= o_shape[d];
                for (size_t n = 0; n < count; n++) {
                    size_m rem = n, out_gid = 0, upd_gid = 0, idx_gid = 0;
                    for (int d = outer - 1; d >= 0; d--) {
                        size_m c = rem % o_shape[d];
                        rem /= o_shape[d];
                        out_gid += c * o_out[d];
                        upd_gid += c * o_upd[d];
                        idx_gid += c * o_idx[d];
                    }
                    long long row = scatter_index_at(indices.type, indices.buffer, idx_gid);
                    if (row < 0) row += axis_n;
                    T* o = out + out_gid + row * out_axis;
                    const T* u = upd + upd_gid;
                    for (size_m x = 0; x < block_n; x++) op(o[x], u[x]);
                }
            }
            return;
        }
        // element by element over the update space, indices in their own dtype
        dispatch_int_type(indices.type, indices.buffer, [&](auto* idx) {
            if (cdims == 1) {
                for (size_m i = 0; i < res.shape[0]; i++) {
                    size_m out_gid = i * res.stridesA[0];
                    size_m upd_gid = i * res.stridesB[0];
                    long long row = (long long)idx[i * res.stridesC[0]];
                    if (row < 0) row += axis_n;
                    op(out[out_gid + row * out_axis], upd[upd_gid]);
                }
            } else if (cdims == 2) {
                for (size_m i = 0; i < res.shape[0]; i++)
                    for (size_m j = 0; j < res.shape[1]; j++) {
                        size_m out_gid = i * res.stridesA[0] + j * res.stridesA[1];
                        size_m upd_gid = i * res.stridesB[0] + j * res.stridesB[1];
                        long long row = (long long)idx[i * res.stridesC[0] + j * res.stridesC[1]];
                        if (row < 0) row += axis_n;
                        op(out[out_gid + row * out_axis], upd[upd_gid]);
                    }
            } else if (cdims == 3) {
                for (size_m i = 0; i < res.shape[0]; i++)
                    for (size_m j = 0; j < res.shape[1]; j++)
                        for (size_m k = 0; k < res.shape[2]; k++) {
                            size_m out_gid = i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2];
                            size_m upd_gid = i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2];
                            long long row = (long long)idx[i * res.stridesC[0] + j * res.stridesC[1] + k * res.stridesC[2]];
                            if (row < 0) row += axis_n;
                            op(out[out_gid + row * out_axis], upd[upd_gid]);
                        }
            } else {
                // rank 4+: the position from the flat counter, as the Metal kernel does
                for (size_t n = 0; n < primit->update_count; n++) {
                    size_m rem = n, out_gid = 0, upd_gid = 0, idx_gid = 0;
                    for (int d = (int)cdims - 1; d >= 0; d--) {
                        size_m c = rem % res.shape[d];
                        rem /= res.shape[d];
                        out_gid += c * res.stridesA[d];
                        upd_gid += c * res.stridesB[d];
                        idx_gid += c * res.stridesC[d];
                    }
                    long long row = (long long)idx[idx_gid];
                    if (row < 0) row += axis_n;
                    op(out[out_gid + row * out_axis], upd[upd_gid]);
                }
            }
        });
    });
}

void matrix::scatter_add_cpu(matrix& output) {
    scatter_combine_cpu(output, [](auto& o, auto v) { o = decltype(v)(o + v); });
}

void matrix::scatter_prod_cpu(matrix& output) {
    scatter_combine_cpu(output, [](auto& o, auto v) { o = decltype(v)(o * v); });
}

void matrix::scatter_max_cpu(matrix& output) {
    scatter_combine_cpu(output, [](auto& o, auto v) { o = v > o ? v : o; });
}

void matrix::scatter_min_cpu(matrix& output) {
    scatter_combine_cpu(output, [](auto& o, auto v) { o = v < o ? v : o; });
}
