//
//  copy.cpp
//  matrix
//
//  Created by Aditya Dudeja on 23/12/26.
//

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

matrix matrix::astype(dtype new_type, bool make_contig) const {
    matrix output(dims, new_type);
    memcpy(output.shape(), shape(), dims * sizeof(size_m));
    if (make_contig) {
        output.calcStrides();
    } else {
        memcpy(output.strides(), strides(), dims * sizeof(size_m));
        output.flags = flags;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    }
    output.total_size = total_size;
    output.tape = new AsTypePrimitive(*this, new_type);
    return output;
}

matrix matrix::copy(const matrix& input) {
    matrix output(input.dims, input.type);
    memcpy(output.shape(), input.shape(), input.dims * sizeof(size_m));
    memcpy(output.strides(), input.strides(), input.dims * sizeof(size_m));
    output.total_size = input.total_size;
    output.flags = input.flags & ~NON_OWNERSHIP_FLAG;   // a handle: assigning to it must not write into input
    output.tape = new CopyPrimitive(input);
    return output;
}

matrix matrix::contiguous(const matrix& input, bool always_deep_copy) {
    matrix output(input.dims, input.type);
    memcpy(output.shape(), input.shape(), input.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = input.total_size;
    if (!always_deep_copy && std::equal(input.strides(), input.strides() + input.dims, output.strides())) {
        matrix same = ensure_graph_ready(input);
        same.flags &= ~NON_CONTIGUOUS_FLAG;   // a view can carry it with packed strides
        return same;
    }
    output.tape = new ContiguousPrimitive(input);
    return output;
}

// intrinsic
void matrix::astype(matrix output, dtype type, EvalType eval_type, ExecutionDevice exec_device) const {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = (total_size > 10) ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    if (exec_device == ExecutionDevice::METAL) {
        if (eval_type == EvalType::EXEC_TRACE || eval_type == EvalType::EVAL_INSTANTLY) {
            copyGPUinplaceTypeCasted(output, *this, 0, Execution::Encode);
        }
    } else {
        if (eval_type == EvalType::EXEC_TRACE || eval_type == EvalType::EVAL_INSTANTLY) {
            copyCPUinplaceTypeCasted(output, *this, 0);
        }
    }
}

void matrix::copyGPUinplace(matrix &outMat, const matrix& inMat, int offset, Execution exec) {
    if (exec == Execution::EncodeAndExecute) {
        if (inMat.tape) const_cast<matrix&>(inMat).eval_metal();
        if (outMat.tape) outMat.eval_metal();
    }
#ifdef SAFE_MODE
    if (inMat.total_size > outMat.total_size) {
        std::cerr << "MatrixH: CopyInplace operation requires both mats to be of "
        "same size."
        << "\n";
        throw;
    }
    if (inMat.type != outMat.type) {
        throw std::runtime_error("Type mismatch in copy");
    }
#endif
    if (inMat.type != outMat.type) {
        copyGPUinplaceTypeCasted(outMat, inMat, offset, exec);
        return;
    }
    size_t elem_size = dtype_size(inMat.type);
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    //        Blit fast path for the GPU. A compute shader (even a 1D one)
    //        requires the GPU's ALU execution units to run the copy loop. A
    //        Blit command skips the ALUs entirely and uses the GPU's direct
    //        memory access (DMA) engines to blast the bytes across VRAM. It is
    //        drastically faster.
    if (!(inMat.flags & NON_CONTIGUOUS_FLAG) &&
        !(outMat.flags & NON_CONTIGUOUS_FLAG)) {
        // Blit needs a real MTLBuffer on both sides - there's no setBytes-style
        // inline path for a blit encoder (no argument table to splice into, unlike
        // compute/render encoders). A small or CPU-only-materialized operand can
        // reach here without one, so build it now rather than losing the DMA fast
        // path to a setBytes fallback that doesn't exist for blit.
        if (!inMat.metalBuffer && inMat.buffer) const_cast<matrix&>(inMat).buildMetalBuffer();
        if (!outMat.metalBuffer && outMat.buffer) outMat.buildMetalBuffer();
        GlobalGPUManager.endCommandEncoding();
        id<MTLBlitCommandEncoder> blitEncoder =
        [commandBuffer blitCommandEncoder];
        [blitEncoder copyFromBuffer:inMat.metalBuffer
                       sourceOffset:offset * elem_size
                           toBuffer:outMat.metalBuffer
                  destinationOffset:offset * elem_size
                               size:inMat.total_size * elem_size];
        [blitEncoder endEncoding];
        if (exec == Execution::EncodeAndExecute) {
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            GlobalGPUManager.setCommandBuffer(nil);
            GlobalGPUManager.setCommandEncoder(nil);
        }
        return;
    }
    uint8_t typeCode = static_cast<int>(inMat.type);
    
    auto res = collapse_dims(inMat.shape(), outMat.strides(), inMat.strides(),
                             inMat.dims, INT32_MAX);
    uint32_t cdims = res.out_dims;
    
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    auto _dispatchExecutionSize = MTLSizeMake(inMat.total_size, 1, 1);
    if (!outMat.metalBuffer && outMat.buffer) outMat.buildMetalBuffer();
    if (!inMat.metalBuffer && inMat.buffer) const_cast<matrix&>(inMat).buildMetalBuffer();
    setBufferOrBytes(commandEncoder, outMat, 0);
    setBufferOrBytes(commandEncoder, inMat, 1);
    if (cdims == 0) {
        size_m ones = 1;
        [commandEncoder setBytes:&ones length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&ones length: sizeof(size_m) atIndex:3];
    } else {
        [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
    }
    [commandEncoder setBytes:&offset length:sizeof(int) atIndex:4];
    
    if (cdims == 1 || cdims == 0) {
        if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][0]) {
            GlobalGPUManager.initCopyInplace(typeCode, typeCode, 0);
        }
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[typeCode]
         [typeCode][0]];
    } else if (cdims == 2) {
        if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][1]) {
            GlobalGPUManager.initCopyInplace(typeCode, typeCode, 1);
        }
        _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[typeCode]
         [typeCode][1]];
    } else if (cdims == 3) {
        if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][2]) {
            GlobalGPUManager.initCopyInplace(typeCode, typeCode, 2);
        }
        _dispatchExecutionSize =
        MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[typeCode]
         [typeCode][2]];
        
    } else {
        if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][3]) {
            GlobalGPUManager.initCopyInplace(typeCode, typeCode, 3);
        }
        size_m acc = 1;
        for (int i = 0; i < cdims - 2; i++) {
            acc *= res.shape[i];
        }
        _dispatchExecutionSize =
        MTLSizeMake(res.shape[cdims - 1], res.shape[cdims - 2], acc);
        [commandEncoder setBytes:res.shape
                          length:cdims * sizeof(size_m)
                         atIndex:5];
        [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:6];
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[typeCode]
         [typeCode][3]];
    }
    
    const int kernel_slot = cdims <= 1 ? 0 : (cdims == 2 ? 1 : (cdims == 3 ? 2 : 3));
    const NSUInteger max_threads = GlobalGPUManager.CopyInplace_ComputeState[typeCode][typeCode][kernel_slot].maxTotalThreadsPerThreadgroup;
    [commandEncoder dispatchThreads:_dispatchExecutionSize
              threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, max_threads)];
    if (exec == Execution::EncodeAndExecute) {
        GlobalGPUManager.endCommandEncoding();
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        GlobalGPUManager.setCommandBuffer(nil);
    }
}

void matrix::copyGPUinplaceTypeCasted(matrix &outMat, const matrix &inMat, int offset, Execution exec) {
    const_cast<matrix&>(inMat).update_from_trace();
    outMat.update_from_trace();
    if (exec == Execution::EncodeAndExecute) {
        if (inMat.tape) const_cast<matrix&>(inMat).eval_metal();
        if (outMat.tape) outMat.eval_metal();
    }
#ifdef SAFE_MODE
    if (inMat.total_size > outMat.total_size) {
        std::cerr << "MatrixH: CopyInplace operation requires both mats to be of "
        "same size."
        << "\n";
        throw;
    }
    if (inMat.type != outMat.type) {
        throw std::runtime_error("Type mismatch in copy");
    }
#endif
    uint8_t typeCode = static_cast<int>(inMat.type);
    uint8_t dstTypeCode = static_cast<int>(outMat.type);
    
    auto res = collapse_dims(inMat.shape(), outMat.strides(), inMat.strides(),
                             inMat.dims, INT32_MAX);
    uint32_t cdims = res.out_dims;
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    auto _dispatchExecutionSize = MTLSizeMake(inMat.total_size, 1, 1);
    if (!outMat.metalBuffer && outMat.buffer) outMat.buildMetalBuffer();
    if (!inMat.metalBuffer && inMat.buffer) const_cast<matrix&>(inMat).buildMetalBuffer();
    setBufferOrBytes(commandEncoder, outMat, 0);
    setBufferOrBytes(commandEncoder, inMat, 1);
    if (cdims == 0) {
        size_m ones = 1;
        [commandEncoder setBytes:&ones length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&ones length: sizeof(size_m) atIndex:3];
    } else {
        [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
    }
    [commandEncoder setBytes:&offset length:sizeof(int) atIndex:4];
    if (cdims == 1 || cdims == 0) {
        if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][0]) {
            GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 0);
        }
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[dstTypeCode]
         [typeCode][0]];
    } else if (cdims == 2) {
        if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][1]) {
            GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 1);
        }
        _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[dstTypeCode]
         [typeCode][1]];
    } else if (cdims == 3) {
        if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][2]) {
            GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 2);
        }
        _dispatchExecutionSize =
        MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[dstTypeCode]
         [typeCode][2]];
        
    } else {
        if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][3]) {
            GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 3);
        }
        size_m acc = 1;
        for (int i = 0; i < cdims - 2; i++) {
            acc *= res.shape[i];
        }
        _dispatchExecutionSize =
        MTLSizeMake(res.shape[cdims - 1], res.shape[cdims - 2], acc);
        [commandEncoder setBytes:res.shape
                          length:cdims * sizeof(size_m)
                         atIndex:5];
        [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:6];
        [commandEncoder
         setComputePipelineState:GlobalGPUManager
            .CopyInplace_ComputeState[dstTypeCode]
         [typeCode][3]];
    }
    
    const int kernel_slot = cdims <= 1 ? 0 : (cdims == 2 ? 1 : (cdims == 3 ? 2 : 3));
    const NSUInteger max_threads = GlobalGPUManager.CopyInplace_ComputeState[dstTypeCode][typeCode][kernel_slot].maxTotalThreadsPerThreadgroup;
    [commandEncoder dispatchThreads:_dispatchExecutionSize
              threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, max_threads)];
    if (exec == Execution::EncodeAndExecute) {
        GlobalGPUManager.endCommandEncoding();
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        GlobalGPUManager.setCommandBuffer(nil);
    }
}

void matrix::copyCPUinplace(matrix &outMat, const matrix &inMat, int offset) {
    const_cast<matrix&>(inMat).update_from_trace();
    outMat.update_from_trace();

    if (inMat.tape) const_cast<matrix&>(inMat).eval_cpu();
    if (outMat.tape) outMat.eval_cpu();
    
    
#ifdef SAFE_MODE
    if (inMat.total_size > outMat.total_size) {
        std::cerr << "MatrixH: CopyInplace operation requires both mats to be of "
        "same size."
        << "\n";
        throw;
    }
    if (inMat.dims != outMat.dims) {
        throw std::runtime_error("Type mismatch in copy");
    }
#endif
    if (inMat.type != outMat.type) {
        copyCPUinplaceTypeCasted(outMat, inMat, offset);
        return;
    }
    size_t elem_size = dtype_size(inMat.type);
    if (!(inMat.flags & NON_CONTIGUOUS_FLAG) &&
        !(outMat.flags & NON_CONTIGUOUS_FLAG)) {
        size_t bytes = inMat.total_size * elem_size;
        // // Native CPU fast-paths skipping dynamic memcpy linkage (Critical for
        // nested loops plotting 32-bit floats or 4-channel uint8!)
        if (bytes == 4) {
            *reinterpret_cast<uint32_t *>(outMat.buffer) =
            *reinterpret_cast<const uint32_t *>(inMat.buffer);
        } else if (bytes == 1) {
            *reinterpret_cast<uint8_t *>(outMat.buffer) =
            *reinterpret_cast<const uint8_t *>(inMat.buffer);
        } else if (bytes == 8) {
            *reinterpret_cast<uint64_t *>(outMat.buffer) =
            *reinterpret_cast<const uint64_t *>(inMat.buffer);
        } else {
            memcpy(outMat.buffer, inMat.buffer, bytes);
        }
        return;
    }
    
    auto res = collapse_dims(inMat.shape(), outMat.strides(), inMat.strides(),
                             inMat.dims, INT32_MAX);
    auto cdims = res.out_dims;
    dispatch_size(inMat.type, inMat.buffer, [&](auto *in_data) {   // same dtype: bits only, so Complex64 too
        using T = std::decay_t<decltype(*in_data)>;
        T *out_data = static_cast<T *>(outMat.buffer) + offset;
        // us stands for unsafe and fast subscripting so it doesnt suppor negative
        // indices and is super fast.
        if (cdims == 0) {
            out_data[0] = in_data[0];
        } else if (cdims == 1) {
            for (uint32_t i = 0; i < inMat.total_size; i++) {
                out_data[i * res.stridesA[0]] = in_data[i * res.stridesB[0]];
            }
        } else if (cdims == 2) {
            if (res.stridesA[cdims - 1] == 1 && res.stridesB[cdims - 1] == 1) {
                for (uint32_t i = 0; i < res.shape[0]; i++) {
                    memcpy(out_data + res.stridesA[0] * i,
                           in_data + res.stridesB[0] * i, res.shape[1] * elem_size);
                }
                return;
            }
            for (uint32_t i = 0; i < res.shape[0]; i++) {
                for (uint32_t j = 0; j < res.shape[1]; j++) {
                    out_data[i * res.stridesA[0] + j * res.stridesA[1]] =
                    in_data[i * res.stridesB[0] + j * res.stridesB[1]];
                }
            }
        } else if (cdims == 3) {
            if (res.stridesA[cdims - 1] == 1 && res.stridesB[cdims - 1] == 1) {
                for (uint32_t i = 0; i < res.shape[0]; i++) {
                    for (uint32_t j = 0; j < res.shape[1]; j++) {
                        memcpy(out_data + res.stridesA[0] * i + res.stridesA[1] * j,
                               in_data + res.stridesB[0] * i + res.stridesB[1] * j,
                               res.shape[2] * elem_size);
                    }
                }
                return;
            }
            for (uint32_t i = 0; i < res.shape[0]; i++) {
                for (uint32_t j = 0; j < res.shape[1]; j++) {
                    for (uint32_t k = 0; k < res.shape[2]; k++) {
                        out_data[i * res.stridesA[0] + j * res.stridesA[1] +
                                 k * res.stridesA[2]] =
                        in_data[i * res.stridesB[0] + j * res.stridesB[1] +
                                k * res.stridesB[2]];
                    }
                }
            }
            
        } else {
            uint32_t outer_iterations = 1;
            for (uint32_t o = 0; o <= cdims - 4; o++) {
                outer_iterations *= res.shape[o];
            }
            for (uint32_t o = 0; o < outer_iterations; o++) {
                uint32_t inMatIndex = 0;
                uint32_t outMatIndex = 0;
                uint32_t rem = o;
                for (int i = cdims - 4; i >= 0; i--) {
                    inMatIndex += (rem % res.shape[i]) * res.stridesB[i];
                    outMatIndex += (rem % res.shape[i]) * res.stridesA[i];
                    rem /= res.shape[i];
                }
                if (res.stridesA[cdims - 1] == 1 && res.stridesB[cdims - 1] == 1) {
                    for (uint32_t i = 0; i < res.shape[cdims - 3]; i++) {
                        for (uint32_t j = 0; j < res.shape[cdims - 2]; j++) {
                            memcpy(out_data + outMatIndex + res.stridesA[cdims - 3] * i +
                                   res.stridesA[cdims - 2] * j,
                                   in_data + inMatIndex + res.stridesB[cdims - 3] * i +
                                   res.stridesB[cdims - 2] * j,
                                   res.shape[cdims - 1] * elem_size);
                        }
                    }
                    continue;
                }
                for (uint32_t i = 0; i < res.shape[cdims - 3]; i++) {
                    for (uint32_t j = 0; j < res.shape[cdims - 2]; j++) {
                        for (uint32_t k = 0; k < res.shape[cdims - 1]; k++) {
                            out_data[outMatIndex + i * res.stridesA[cdims - 3] +
                                     j * res.stridesA[cdims - 2] +
                                     k * res.stridesA[cdims - 1]] =
                            in_data[inMatIndex + i * res.stridesB[cdims - 3] +
                                    j * res.stridesB[cdims - 2] +
                                    k * res.stridesB[cdims - 1]];
                        }
                    }
                }
            }
        }
    });
}

void matrix::copyCPUinplaceTypeCasted(matrix &outMat, const matrix &inMat, int offset) {
    const_cast<matrix&>(inMat).update_from_trace();
    outMat.update_from_trace();
    if (inMat.tape) const_cast<matrix&>(inMat).eval_cpu();
    if (outMat.tape) outMat.eval_cpu();
    
    auto res = collapse_dims(inMat.shape(), outMat.strides(), inMat.strides(),
                             inMat.dims, INT32_MAX);
    auto cdims = res.out_dims;
    dispatch_any_type(outMat.type, outMat.buffer, [&](auto *out_data) {
        dispatch_any_type(inMat.type, inMat.buffer, [&](auto *in_data) {
            using DstT = std::decay_t<decltype(*out_data)>;
            out_data = out_data + offset;
            // us stands for unsafe and fast subscripting so it doesnt suppor
            // negative indices and is super fast.
            if (cdims == 0) {
                out_data[0] = dtype_cast<DstT>(in_data[0]);
            } else if (cdims == 1) {
                for (uint32_t i = 0; i < inMat.total_size; i++) {
                    out_data[i * res.stridesA[0]] = dtype_cast<DstT>(in_data[i * res.stridesB[0]]);
                }
            } else if (cdims == 2) {
                for (uint32_t i = 0; i < res.shape[0]; i++) {
                    for (uint32_t j = 0; j < res.shape[1]; j++) {
                        out_data[i * res.stridesA[0] + j * res.stridesA[1]] = dtype_cast<DstT>(in_data[i * res.stridesB[0] + j * res.stridesB[1]]);
                    }
                }
            } else if (cdims == 3) {
                for (uint32_t i = 0; i < res.shape[0]; i++) {
                    for (uint32_t j = 0; j < res.shape[1]; j++) {
                        for (uint32_t k = 0; k < res.shape[2]; k++) {
                            out_data[i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2]] = dtype_cast<DstT>(in_data[i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2]]);
                        }
                    }
                }
                
            } else {
                uint32_t outer_iterations = 1;
                for (uint32_t o = 0; o <= cdims - 4; o++) {
                    outer_iterations *= res.shape[o];
                }
                for (uint32_t o = 0; o < outer_iterations; o++) {
                    uint32_t inMatIndex = 0;
                    uint32_t outMatIndex = 0;
                    uint32_t rem = o;
                    for (int i = cdims - 4; i >= 0; i--) {
                        inMatIndex += (rem % res.shape[i]) * res.stridesB[i];
                        outMatIndex += (rem % res.shape[i]) * res.stridesA[i];
                        rem /= res.shape[i];
                    }
                    for (uint32_t i = 0; i < res.shape[cdims - 3]; i++) {
                        for (uint32_t j = 0; j < res.shape[cdims - 2]; j++) {
                            for (uint32_t k = 0; k < res.shape[cdims - 1]; k++) {
                                out_data[outMatIndex + i * res.stridesA[cdims - 3] +
                                         j * res.stridesA[cdims - 2] +
                                         k * res.stridesA[cdims - 1]] =
                                dtype_cast<DstT>(in_data[inMatIndex + i * res.stridesB[cdims - 3] + j * res.stridesB[cdims - 2] + k * res.stridesB[cdims - 1]]);
                            }
                        }
                    }
                }
            }
        });
    });
}
