////
////  Matrix.m
////  AdityaIntelligenceProMax
////
////  Created by Aditya Dudeja on 22/10/25.
////
//
// #import <Foundation/Foundation.h>
// #import <Metal/Metal.h>
// #import <simd/simd.h>
#import <iostream>
@import Utils;
@import GPUManager;
#include "matrix.h"
#include "dtype.cpp"
#include "primitives.cpp"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#import <Accelerate/Accelerate.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <arm_fp16.h>
#include <arm_neon.h>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <type_traits>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cerrno>
#include <limits>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if !TARGET_OS_IPHONE
    #import <CoreServices/CoreServices.h>
#else
    #import <MobileCoreServices/MobileCoreServices.h>
#endif

//using R = AxisRange;

// enum class dtype {
//     Float = 0,
//     Float16 = 1,
//     UInt8 = 2,
//     Int32 = 3,
//     Int16 = 4,
//     UInt32 = 5,
//     UInt16 = 6
//     // Add more as needed
// };

// template<dtype code> struct type_from_dtype;
//
// template<> struct type_from_dtype<dtype::Float>   { using type = float; };
// template<> struct type_from_dtype<dtype::Float16>  { using type = float16_t;
// }; template<> struct type_from_dtype<dtype::UInt8>   { using type = uint8_t;
// }; template<> struct type_from_dtype<dtype::Int32>   { using type = int; };
// template<> struct type_from_dtype<dtype::Int16>   { using type = int16_t; };
// template<> struct type_from_dtype<dtype::UInt32>  { using type = uint32_t; };
// template<> struct type_from_dtype<dtype::UInt16>  { using type = uint16_t; };
//
//
// template<typename T> dtype dtype_from_type();
//
// template<> constexpr inline dtype dtype_from_type<float>()           { return
// dtype::Float; } template<> constexpr inline dtype
// dtype_from_type<float16_t>()       { return dtype::Float16; } template<>
// constexpr inline dtype dtype_from_type<uint8_t>()         { return
// dtype::UInt8; } template<> constexpr inline dtype dtype_from_type<int>() {
// return dtype::Int32; }
//
// template<> constexpr inline dtype dtype_from_type<int16_t>()           {
// return dtype::Int16; } template<> constexpr inline dtype
// dtype_from_type<uint32_t>()        { return dtype::UInt32; } template<>
// constexpr inline dtype dtype_from_type<uint16_t>()        { return
// dtype::UInt16; }
//
//
// constexpr size_t dtype_size(dtype d) {
//     //     switch (d) {
//     //     case dtype::Float:   return sizeof(float);
//     //     case dtype::Float16: return sizeof(float16_t);
//     //     case dtype::UInt8:   return sizeof(uint8_t);
//     //     case dtype::Int32:   return sizeof(int32_t);
//     //     case dtype::Int16:   return sizeof(int16_t);
//     //     case dtype::UInt16:  return sizeof(uint16_t);
//     //     case dtype::UInt32:  return sizeof(uint32_t);
//     // }
//     static constexpr size_t sizes[] = {
//         sizeof(float),     // 0: Float
//         sizeof(float16_t), // 1: Float16
//         sizeof(uint8_t),   // 2: UInt8
//         sizeof(int32_t),   // 3: Int32
//         sizeof(int16_t),   // 4: Int16
//         sizeof(uint32_t),  // 5: UInt32
//         sizeof(uint16_t)   // 6: UInt16
//     };
//     return sizes[static_cast<size_t>(d)];
// }

//
// struct SharedArrayDescriptor {
//     std::atomic<uint32_t> refCount;
//inline size_m *SharedArrayDescriptor::shape() {
//    return reinterpret_cast<size_m *>(this + 1);
//}
//inline size_m *SharedArrayDescriptor::strides(int dims) {
//    return shape() + dims;
//}
//SharedArrayDescriptor* SharedArrayDescriptor::retain() {
//    refCount.fetch_add(1, std::memory_order_relaxed);
//    return this;
//}

//    static SharedArrayDescriptor* create(uint32_t dims) {
//        size_t total_bytes = sizeof(SharedArrayDescriptor) + (dims * 2 *
//        sizeof(size_m)); void* mem = ::operator new(total_bytes);
//        SharedArrayDescriptor* shared = new (mem) SharedArrayDescriptor();
//        shared->refCount.store(1, std::memory_order_relaxed);
//        return shared;
//    }

void SharedArrayDescriptor::release() {
    if (refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        this->~SharedArrayDescriptor();
        ::operator delete(this);
    }
}
//};

inline size_m *BroadcastDescriptor::shape() {
    return reinterpret_cast<size_m *>(this + 1);
}
inline size_m *BroadcastDescriptor::strides(int dims) {
    return reinterpret_cast<size_m *>(this + 1) + dims;
}

// `out_shape` always belongs to a result matrix that already has rank out_dim, and for
// out_dim > SBO_MAX_DIMS its constructor already created a heap SharedArrayDescriptor.
// Reuse that descriptor when we're its only holder, the same exclusivity rule as
// matrix::detach_shape(). If it's shared, swap in a fresh one and release our hold on the
// shared one. Unconditionally calling create() here, as the old code did, overwrote the
// constructor's descriptor without releasing it: one leaked descriptor per 4D+ broadcast
// or matmul op. See .agents/MemoryManagement.md, section 3.3c.
static void ensure_exclusive_out_desc(array_descriptor &out_shape, int out_dim) {
    SharedArrayDescriptor *existing = out_shape.shared_arr_desc;
    if (existing && existing->refCount.load(std::memory_order_acquire) == 1) return;
    out_shape.shared_arr_desc = SharedArrayDescriptor::create(out_dim);
    if (existing) existing->release();
}

void broadcast_shapes(const array_descriptor &arr_desc1,
                      const array_descriptor &arr_desc2,
                      array_descriptor &out_shape,
                      BroadcastDescriptor *new_desc1,
                      BroadcastDescriptor *new_desc2, int dim1, int dim2, int skip_axis, size_m skip_len) {
    int out_dim = std::max(dim1, dim2);
    
    if (out_dim > SBO_MAX_DIMS) {
        ensure_exclusive_out_desc(out_shape, out_dim);
    }
    assert(new_desc1 && "broadcast_shapes: new_desc1 must not be null");
    assert(new_desc2 && "broadcast_shapes: new_desc2 must not be null");
    
    const size_m *shape1 = (dim1 > SBO_MAX_DIMS)
    ? arr_desc1.shared_arr_desc->shape()
    : arr_desc1.inline_buffer;
    const size_m *shape2 = (dim2 > SBO_MAX_DIMS)
    ? arr_desc2.shared_arr_desc->shape()
    : arr_desc2.inline_buffer;
    size_m *shape_out = (out_dim > SBO_MAX_DIMS)
    ? out_shape.shared_arr_desc->shape()
    : out_shape.inline_buffer;
    size_m *strides_out = (out_dim > SBO_MAX_DIMS)
    ? out_shape.shared_arr_desc->strides(out_dim)
    : out_shape.inline_buffer + SBO_MAX_DIMS;
    const size_m *strides1 = (dim1 > SBO_MAX_DIMS)
    ? arr_desc1.shared_arr_desc->strides(dim1)
    : arr_desc1.inline_buffer + SBO_MAX_DIMS;
    const size_m *strides2 = (dim2 > SBO_MAX_DIMS)
    ? arr_desc2.shared_arr_desc->strides(dim2)
    : arr_desc2.inline_buffer + SBO_MAX_DIMS;
    
    memcpy(new_desc1->strides(out_dim) + (out_dim - dim1), strides1,
           dim1 * sizeof(size_m));
    memcpy(new_desc2->strides(out_dim) + (out_dim - dim2), strides2,
           dim2 * sizeof(size_m));
    memset(new_desc1->strides(out_dim), 0, (out_dim - dim1) * sizeof(size_m));
    memset(new_desc2->strides(out_dim), 0, (out_dim - dim2) * sizeof(size_m));
    memcpy(new_desc1->shape() + (out_dim - dim1), shape1, dim1 * sizeof(size_m));
    memcpy(new_desc2->shape() + (out_dim - dim2), shape2, dim2 * sizeof(size_m));
    
    for (int i = 0; i < out_dim; i++) {
        if (out_dim - i - 1 == skip_axis) {
            shape_out[skip_axis] = skip_len;
            continue;
        }
        // dims - i-1 < 0
        if (dim1 < i + 1) {
            new_desc1->shape()[out_dim - i - 1] = shape2[dim2 - i - 1];
            shape_out[out_dim - i - 1] = shape2[dim2 - i - 1];
        } else if (dim2 < i + 1) {
            new_desc2->shape()[out_dim - i - 1] = shape1[dim1 - i - 1];
            shape_out[out_dim - i - 1] = shape1[dim1 - i - 1];
        } else if (shape1[dim1 - i - 1] != shape2[dim2 - i - 1]) {
            if (shape1[dim1 - i - 1] == 1) {
                new_desc1->shape()[out_dim - i - 1] = shape2[dim2 - i - 1];
                shape_out[out_dim - i - 1] = shape2[dim2 - i - 1];
                new_desc1->strides(out_dim)[out_dim - i - 1] = 0;
            } else if (shape2[dim2 - i - 1] == 1) {
                new_desc2->shape()[out_dim - i - 1] = shape1[dim1 - i - 1];
                shape_out[out_dim - i - 1] = shape1[dim1 - i - 1];
                new_desc2->strides(out_dim)[out_dim - i - 1] = 0;
            } else {
                throw std::invalid_argument(
                                            "MatrixH: Incompatible shapes for broadcasting");
            }
        } else {
            shape_out[out_dim - i - 1] = shape1[dim1 - i - 1];
        }
    }
    size_m acc = 1;
    for (int i = out_dim - 1; i >= 0; i--) {
        strides_out[i] = acc;
        acc *= shape_out[i];
    }
}

void broadcast_shapes_matmul(const array_descriptor &arr_desc1,
                             const array_descriptor &arr_desc2,
                             array_descriptor &out_shape,
                             BroadcastDescriptor *new_desc1,
                             BroadcastDescriptor *new_desc2, int dim1, int dim2) {
    int out_dim = std::max(dim1, dim2);
    
    if (out_dim > SBO_MAX_DIMS) {
        ensure_exclusive_out_desc(out_shape, out_dim);
    }
    assert(new_desc1 && "broadcast_shapes: new_desc1 must not be null");
    assert(new_desc2 && "broadcast_shapes: new_desc2 must not be null");
    
    const size_m *shape1 = (dim1 > SBO_MAX_DIMS)
    ? arr_desc1.shared_arr_desc->shape()
    : arr_desc1.inline_buffer;
    const size_m *shape2 = (dim2 > SBO_MAX_DIMS)
    ? arr_desc2.shared_arr_desc->shape()
    : arr_desc2.inline_buffer;
    size_m *shape_out = (out_dim > SBO_MAX_DIMS)
    ? out_shape.shared_arr_desc->shape()
    : out_shape.inline_buffer;
    size_m *strides_out = (out_dim > SBO_MAX_DIMS)
    ? out_shape.shared_arr_desc->strides(out_dim)
    : out_shape.inline_buffer + SBO_MAX_DIMS;
    const size_m *strides1 = (dim1 > SBO_MAX_DIMS)
    ? arr_desc1.shared_arr_desc->strides(dim1)
    : arr_desc1.inline_buffer + SBO_MAX_DIMS;
    const size_m *strides2 = (dim2 > SBO_MAX_DIMS)
    ? arr_desc2.shared_arr_desc->strides(dim2)
    : arr_desc2.inline_buffer + SBO_MAX_DIMS;
    
//    array_desc1 => [....., M, K]
//    array_desc2 => [....., N, K] from B.T
    if (dim1 < 2 || dim2 < 2) {
        throw std::invalid_argument("ValueError: matmul: Input operand does not have enough dimensions (has to be >= 2)");
    }
    if (shape1[dim1-1] != shape2[dim2-1]) {
        auto format_shape = [](const size_m* shape, int dims) {
            std::string res = "(";
            for (int i = 0; i < dims; ++i) {
                res += std::to_string(shape[i]);
                if (i < dims - 1) res += ", ";
                else if (dims == 1) res += ",";
            }
            res += ")";
            return res;
        };
        std::string err = "ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size " + std::to_string(shape2[dim2-1]) + " is different from " + std::to_string(shape1[dim1-1]) + "). Shapes are " + format_shape(shape1, dim1) + " and " + format_shape(shape2, dim2);
        throw std::invalid_argument(err);
    }
    shape_out[out_dim - 2] = shape1[dim1 - 2]; // M
    shape_out[out_dim - 1] = shape2[dim2 - 2]; // N
    
    memcpy(new_desc1->strides(out_dim) + (out_dim - dim1), strides1,
           dim1 * sizeof(size_m));
    memcpy(new_desc2->strides(out_dim) + (out_dim - dim2), strides2,
           dim2 * sizeof(size_m));
    memset(new_desc1->strides(out_dim), 0, (out_dim - dim1) * sizeof(size_m));
    memset(new_desc2->strides(out_dim), 0, (out_dim - dim2) * sizeof(size_m));
    memcpy(new_desc1->shape() + (out_dim - dim1), shape1, dim1 * sizeof(size_m));
    memcpy(new_desc2->shape() + (out_dim - dim2), shape2, dim2 * sizeof(size_m));
    
    for (int i = 2; i < out_dim; i++) {
        // dims - i-1 < 0
        if (dim1 < i + 1) {
            new_desc1->shape()[out_dim - i - 1] = shape2[dim2 - i - 1];
            shape_out[out_dim - i - 1] = shape2[dim2 - i - 1];
        } else if (dim2 < i + 1) {
            new_desc2->shape()[out_dim - i - 1] = shape1[dim1 - i - 1];
            shape_out[out_dim - i - 1] = shape1[dim1 - i - 1];
        } else if (shape1[dim1 - i - 1] != shape2[dim2 - i - 1]) {
            if (shape1[dim1 - i - 1] == 1) {
                new_desc1->shape()[out_dim - i - 1] = shape2[dim2 - i - 1];
                shape_out[out_dim - i - 1] = shape2[dim2 - i - 1];
                new_desc1->strides(out_dim)[out_dim - i - 1] = 0;
            } else if (shape2[dim2 - i - 1] == 1) {
                new_desc2->shape()[out_dim - i - 1] = shape1[dim1 - i - 1];
                shape_out[out_dim - i - 1] = shape1[dim1 - i - 1];
                new_desc2->strides(out_dim)[out_dim - i - 1] = 0;
            } else {
                throw std::invalid_argument(
                                            "MatrixH: Incompatible shapes for broadcasting");
            }
        } else {
            shape_out[out_dim - i - 1] = shape1[dim1 - i - 1];
        }
    }
    
    size_m acc = 1;
    for (int i = out_dim - 1; i >= 0; i--) {
        strides_out[i] = acc;
        acc *= shape_out[i];
    }
}




matrix matrix::broadcast_to_impl(const size_m* broadcasted_shape, int broadcasted_dim) const {
    matrix out_mat(broadcasted_dim, type);

    const size_m* src_shape   = shape();
    const size_m* src_strides = strides();
    size_m* dst_strides       = out_mat.strides();

    for (int i = 0; i < broadcasted_dim; i++) {
        int src_i = dims - i - 1;
        int dst_i = broadcasted_dim - i - 1;

        if (dims < i + 1) {
            dst_strides[dst_i] = 0;
        } else if (src_shape[src_i] == broadcasted_shape[dst_i]) {
            dst_strides[dst_i] = src_strides[src_i];
        } else if (src_shape[src_i] == 1) {
            dst_strides[dst_i] = 0;
        } else {
            throw std::invalid_argument("matrix: Incompatible shapes for broadcasting");
        }
    }
    memcpy(out_mat.shape(), broadcasted_shape, broadcasted_dim * sizeof(size_m));
    
    
//    if (tape) {
    out_mat.tape = new BrodcastPrimitive(const_cast<matrix&>(*this), out_mat.array_desc, broadcasted_dim);
//    }
    out_mat.total_size = out_mat.accumul(0, broadcasted_dim);
    out_mat.flags = flags;
    out_mat.flags |= NON_CONTIGUOUS_FLAG;
    return out_mat;
}

matrix matrix::broadcast_toV2(size_m* broadcasted_shape, int broadcasted_dim) const {
    return broadcast_to_impl(broadcasted_shape, broadcasted_dim);
}

matrix matrix::broadcast_toV2(std::initializer_list<size_m> shape) const {
    return broadcast_to_impl(shape.begin(), shape.size());
}
template <typename... Args> requires (std::convertible_to<Args, size_m> && ...)
matrix matrix::reshape(Args... newShape) {
    constexpr size_t newDims = sizeof...(newShape);
    matrix output(newDims, type);
    memcpy(output.shape(), (size_m[]){static_cast<size_m>(newShape)...}, sizeof(size_m) * newDims);
    output.total_size = output.accumul(0, newDims);
    if (output.total_size != total_size) {
        std::cerr << "Matrix: Reshape total size mismatch. Original size: " << total_size << ", New size: " << output.total_size << "\n";
        throw;
    }
    output.calcStrides();
    output.flags = flags;
    output.flags &= ~NON_CONTIGUOUS_FLAG;
    
    output.total_size = total_size;

    bool REQUIRES_NEW_BUFFER = (flags & NON_CONTIGUOUS_FLAG) != 0;
    if (REQUIRES_NEW_BUFFER) {
        output.flags &= ~NON_OWNERSHIP_FLAG;
    }
    output.tape = new ReshapePrimitive(*this, output.array_desc, output.dims, REQUIRES_NEW_BUFFER);
    return output;
}

template matrix matrix::reshape(size_m);
template matrix matrix::reshape(size_m, size_m);
template matrix matrix::reshape(size_m, size_m, size_m);
template matrix matrix::reshape(size_m, size_m, size_m, size_m);
template matrix matrix::reshape(size_m, size_m, size_m, size_m, size_m);
template matrix matrix::reshape(size_m, size_m, size_m, size_m, size_m, size_m);

template matrix matrix::reshape(int);
template matrix matrix::reshape(int, int);
template matrix matrix::reshape(int, int, int);
template matrix matrix::reshape(int, int, int, int);
template matrix matrix::reshape(int, int, int, int, int);

void matrix::reshape_eval(matrix& output, array_descriptor reshape_desc, size_t reshape_dims, ExecutionDevice execDev) {

    // Create a temporary view of output that perfectly matches the input's shape
    // This is necessary because copyGPUinplace and copyCPUinplace rely on collapse_dims
    // which assumes the number of dimensions in inMat and outMat match.
    matrix output_view(dims, type);
    memcpy(output_view.shape(), shape(), dims * sizeof(size_m));
    output_view.calcStrides();
    output.shareBuffer(output_view);
    output_view.metalBuffer = output.metalBuffer;
    output_view.total_size = total_size;
    output_view.flags = output.flags;
    
    if (execDev == ExecutionDevice::AUTO) {
        execDev = (total_size > 10) ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    if (execDev == ExecutionDevice::METAL) {
        copyGPUinplace(output_view, *this, 0, Execution::Encode);
    } else {
        copyCPUinplace(output_view, *this, 0);
    }
    
}

matrix matrix::reshape(array_descriptor reshape_desc, size_t reshape_dims) {
    matrix output(reshape_dims, type);
    output.set_array_desc(reshape_desc, reshape_dims);
    output.dims = reshape_dims;
    output.total_size = output.accumul(0, reshape_dims);
    
    if (output.total_size != total_size) {
        throw std::runtime_error(
            "Matrix: Reshape total size mismatch. Original: " +
            std::to_string(total_size) + ", New: " +
            std::to_string(output.total_size)
        );
    }
    
    output.calcStrides();
    
    output.flags = flags;
    output.flags &= ~NON_CONTIGUOUS_FLAG;
    

//    if (!(flags & NON_CONTIGUOUS_FLAG)) {
//        output.buffer = buffer;
//        output.metalBuffer = metalBuffer;
//        if (refCount) {
//            refCount->fetch_add(1);
//        }
//    }
    bool REQUIRES_NEW_BUFFER = (flags & NON_CONTIGUOUS_FLAG) != 0;
    output.tape = new ReshapePrimitive(*this, output.array_desc, output.dims, REQUIRES_NEW_BUFFER);

    return output;
}

matrix matrix::reshape(const std::vector<size_m>& new_shape) const {
    matrix desc((uint32_t)new_shape.size(), type);   // only lends its shape descriptor; reshape retains its own hold
    std::copy(new_shape.begin(), new_shape.end(), desc.shape());
    desc.calcStrides();
    return const_cast<matrix*>(this)->reshape(desc.array_desc, desc.dims);
}


matrix matrix::unsqueeze(int axis) const {
    if (axis < 0) axis += dims+1;
    matrix output(dims+1, type);
    memcpy(output.shape(), shape(), axis * sizeof(size_m));
    output.shape()[axis]=1;
    memcpy(output.shape() + axis + 1, shape() + axis, (dims-axis) * sizeof(size_m));
    if (flags & NON_CONTIGUOUS_FLAG) {
        memcpy(output.strides(), strides(), axis * sizeof(size_m));
        output.strides()[axis] = (axis < dims) ? strides()[axis] : 1; 
        memcpy(output.strides() + axis + 1, strides() + axis, (dims-axis) * sizeof(size_m));
        output.flags = flags;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    } else {
        output.calcStrides();
        output.flags = flags;
        output.flags &= ~NON_CONTIGUOUS_FLAG;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    }
    output.total_size = total_size;
//    output.refCount = refCount;

//    if (!(flags & NON_CONTIGUOUS_FLAG)) {
//        output.buffer = buffer;
//        output.metalBuffer = metalBuffer;
//        if (refCount) {
//            refCount->fetch_add(1);
//        }
//    }
    output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, false);
    return output;
}

matrix matrix::unsqueeze(int insertion_axis, int num) const {
    if (num == 0) return *this;
    int axis = insertion_axis;
    if (axis < 0) axis += dims+1;
    matrix output(dims+num, type);
    memcpy(output.shape(), shape(), axis * sizeof(size_m));
    for (int i =0; i < num; i++) output.shape()[axis+i] = 1;
    memcpy(output.shape() + axis + num, shape() + axis, (dims-axis) * sizeof(size_m));
    if (flags & NON_CONTIGUOUS_FLAG) {
        memcpy(output.strides(), strides(), axis * sizeof(size_m));
        size_m base_stride = (axis < dims) ? strides()[axis] : 1;
        for (int i = 0; i < num; i++) {
            output.strides()[axis + i] = base_stride;
        }
        memcpy(output.strides() + axis + num, strides() + axis, (dims-axis) * sizeof(size_m));
        output.flags = flags;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    } else {
        output.calcStrides();
        output.flags = flags;
        output.flags &= ~NON_CONTIGUOUS_FLAG;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    }
    output.total_size = total_size;

    output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, false);
    return output;
}


matrix matrix::squeeze(int axis) const {
    if (axis < 0) axis += dims;
    if (shape()[axis] != 1) {
        matrix output(dims, type);
        memcpy(output.shape(), shape(), dims * sizeof(size_m));
        if (flags & NON_CONTIGUOUS_FLAG) {
            memcpy(output.strides(), strides(), dims * sizeof(size_m));
            output.flags = flags;
            output.flags &= ~NON_OWNERSHIP_FLAG;
        } else {
            output.calcStrides();
            output.flags = flags;
            output.flags &= ~NON_CONTIGUOUS_FLAG;
            output.flags &= ~NON_OWNERSHIP_FLAG;
        }
        output.total_size = total_size;
        output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, false);
        return output;
    }
    
    matrix output(dims - 1, type);
    if (axis > 0) {
        memcpy(output.shape(), shape(), axis * sizeof(size_m));
    }
    if (axis < dims - 1) {
        memcpy(output.shape() + axis, shape() + axis + 1, (dims - axis - 1) * sizeof(size_m));
    }
    if (flags & NON_CONTIGUOUS_FLAG) {
        if (axis > 0) {
            memcpy(output.strides(), strides(), axis * sizeof(size_m));
        }
        if (axis < dims - 1) {
            memcpy(output.strides() + axis, strides() + axis + 1, (dims - axis - 1) * sizeof(size_m));
        }
        output.flags = flags;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    } else {
        output.calcStrides();
        output.flags = flags;
        output.flags &= ~NON_CONTIGUOUS_FLAG;
        output.flags &= ~NON_OWNERSHIP_FLAG;
    }
    output.total_size = total_size;
    output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, false);
    return output;
}

matrix matrix::squeeze() const {
    int new_dims = 0;
    for (int i = 0; i < dims; i++) {
        if (shape()[i] != 1) new_dims++;
    }
    if (new_dims == dims) {
        return *this;
    }
    
    // In edge case where matrix is literally size 1 (e.g. {1,1}) we squeeze to 0D? Or 1D?
    // Let's assume minimum dimensionality might be allowed as 0D (if supported),
    // but if not supported, we should at least leave 1 dim.
    // Assuming 0D is supported in this codebase.
    matrix output(new_dims, type);
    int curr = 0;
    for (int i = 0; i < dims; i++) {
        if (shape()[i] != 1) {
            output.shape()[curr] = shape()[i];
//            if (flags & NON_CONTIGUOUS_FLAG) {
                output.strides()[curr] = strides()[i];
//            }
            curr++;
        }
    }
    
//    if (flags & NON_CONTIGUOUS_FLAG) {
        output.flags = flags;
////        output.flags &= ~NON_OWNERSHIP_FLAG;
//    } else {
//        output.calcStrides();
//        output.flags = flags;
//        output.flags &= ~NON_CONTIGUOUS_FLAG;
//        output.flags &= ~NON_OWNERSHIP_FLAG;
//    }
    output.total_size = total_size;
    output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, false);
    return output;
}

matrix matrix::flatten(int start_dim, int end_dim) const {
    // Handle negative indexing
    if (end_dim < 0) end_dim += dims;
    if (start_dim < 0) start_dim += dims;
    
    int new_dims = dims - (end_dim - start_dim);
    matrix output(new_dims, type);
    
    // 1. Copy dimensions before start_dim
    if (start_dim > 0) {
        memcpy(output.shape(), shape(), start_dim * sizeof(size_m));
    }
    
    // 2. Collapse the specified range into a single dimension
    size_m collapsed_size = 1;
    for (int i = start_dim; i <= end_dim; i++) {
        collapsed_size *= shape()[i];
    }
    output.shape()[start_dim] = collapsed_size;
    
    // 3. Copy dimensions after end_dim
    if (end_dim < dims - 1) {
        memcpy(output.shape() + start_dim + 1, shape() + end_dim + 1, (dims - 1 - end_dim) * sizeof(size_m));
    }
    
    output.calcStrides();
    output.flags = flags;
    output.total_size = total_size;
    output.flags &= ~NON_CONTIGUOUS_FLAG;
    output.flags &= ~NON_OWNERSHIP_FLAG;
    bool REQUIRES_NEW_BUFFER = (flags & NON_CONTIGUOUS_FLAG) != 0;
    output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, REQUIRES_NEW_BUFFER);
    
    return output;
}


matrix matrix::unsqueeze(uint32_t* axes, uint32_t num_axes) const {
    if (num_axes == 0) return *this;
    // normalize and sort axes (negative axis support optional)
    uint32_t new_dims = dims + num_axes;
    
    // sort axes (need them in order to insert correctly)
    uint32_t sorted_axes[num_axes];
    memcpy(sorted_axes, axes, num_axes * sizeof(uint32_t));
    std::sort(sorted_axes, sorted_axes + num_axes);
    
    matrix output(new_dims, type);
    
    // build new shape by walking both old shape and insertion points
    uint32_t old_i = 0;
    uint32_t new_i = 0;
    uint32_t ax_i = 0;
    
    while (new_i < new_dims) {
        if (ax_i < num_axes && sorted_axes[ax_i] == new_i) {
            output.shape()[new_i] = 1;
            ax_i++;
        } else {
            output.shape()[new_i] = shape()[old_i];
            old_i++;
        }
        new_i++;
    }
    
    
    old_i = 0;
    new_i = 0;
    ax_i = 0;
    while (new_i < new_dims) {
        if (ax_i < num_axes && sorted_axes[ax_i] == new_i) {
            output.strides()[new_i] = (old_i < dims) ? strides()[old_i] : 1;
            ax_i++;
        } else {
            output.strides()[new_i] = strides()[old_i];
            old_i++;
        }
        new_i++;
    }
    output.flags = flags;

    output.total_size = total_size;
    output.tape = new ReshapePrimitive(const_cast<matrix&>(*this), output.array_desc, output.dims, false);
    return output;
}

matrix matrix::unsqueeze(const std::vector<int>& axes) const {
    uint32_t num_axes = (uint32_t)axes.size();
    if (num_axes == 0) return *this;
    // axes index into the output, so negatives wrap around the new rank
    int new_dims = dims + num_axes;
    std::vector<uint32_t> norm_axes(num_axes);
    for (uint32_t i = 0; i < num_axes; i++) {
        int axis = axes[i];
        if (axis < 0) axis += new_dims;
        assert(axis >= 0 && axis < new_dims && "unsqueeze: axis out of range");
        norm_axes[i] = (uint32_t)axis;
    }
    return unsqueeze(norm_axes.data(), num_axes);
}

//template <typename Func>
//inline void dispatch_type(dtype type, void *buffer, Func &&function_to_run) {
//    if (!buffer)
//        return;
//    
//    // The switch statement happens exactly ONCE here.
//    // It casts the void* to the strict C++ type, and passes it into your lambda.
//    switch (type) {
//        case dtype::Float:
//            function_to_run(static_cast<float *>(buffer));
//            break;
//        case dtype::Float16:
//            // Standard C++ doesn't have a native 16-bit float yet on all compilers.
//            // We cast it to uint16_t for storage/printing purposes.
//            function_to_run(static_cast<uint16_t *>(buffer));
//            break;
//        case dtype::Int32:
//            function_to_run(static_cast<int32_t *>(buffer));
//            break;
//        case dtype::UInt32:
//            function_to_run(static_cast<uint32_t *>(buffer));
//            break;
//        case dtype::UInt8:
//            function_to_run(static_cast<uint8_t *>(buffer));
//            break;
//        case dtype::Int16:
//            function_to_run(static_cast<int16_t *>(buffer));
//            break;
//        case dtype::UInt16:
//            function_to_run(static_cast<uint16_t *>(buffer));
//            break;
//        default:
//            throw std::runtime_error("Unsupported dtype during dispatch");
//    }
//}

//// Detect if a type is an initializer_list
// template <typename T> struct is_init_list : std::false_type {};
// template <typename T> struct is_init_list<std::initializer_list<T>> :
// std::true_type {};
//
//// Count the depth of the nested initializer lists (Compile-time)
// template <typename T> struct init_list_depth { static constexpr int value =
// 0; }; template <typename T> struct init_list_depth<std::initializer_list<T>>
// {
//     static constexpr int value = 1 + init_list_depth<T>::value;
// };
//
//// Find the lowest-level base type (e.g., float, int) (Compile-time)
// template <typename T> struct init_list_base { using type = T; };
// template <typename T> struct init_list_base<std::initializer_list<T>> {
//     using type = typename init_list_base<T>::type;
// };

// class matrix {
// public:
//     static constexpr int SBO_MAX_DIMS = 3;
//
//     union array_descriptor {
//         size_m inline_buffer[SBO_MAX_DIMS * 2]; // For dims <= 3
//         SharedArrayDescriptor* shared_arr_desc;  // For dims > 3
//     } array_desc;
//
//
//     void* buffer = nullptr;
//     size_t total_size;
//     id<MTLBuffer> metalBuffer = nil;
//     std::atomic<uint32_t>* refCount = nil;
//     primitive* tape = nullptr;
//
//     dtype type;
//     uint32_t dims = 0;
//     uint8_t flags = 0;

//    template <typename Type>
//        dims = 1;
//        if (total_size > 10) {
//            buildMetalBuffer();
//        }
//    }

matrix::matrix(uint32_t rank, size_t total_size_inp, dtype type_inp) {
    dims = rank;
    total_size = total_size_inp;
    type = type_inp;
    
    if (dims > SBO_MAX_DIMS) {
        array_desc.shared_arr_desc = SharedArrayDescriptor::create(dims);
    }
    // total_size describes the buffer: an empty matrix has no buffer (not a zero-byte allocation, which
    // copying would then deep-copy and wrap in a zero-length Metal buffer).
    buffer = total_size > 0 ? new uint8_t[total_size * dtype_size(type)] : nullptr;
    if (total_size_inp > 10) {
        buildMetalBuffer();
    }
}

matrix::matrix(uint32_t rank, dtype type_inp) {
    dims = rank;
    type = type_inp;
    total_size = 0;   // no buffer yet (buffer defaults to nullptr): the caller sets both when it allocates

    if (dims > SBO_MAX_DIMS) {
        array_desc.shared_arr_desc = SharedArrayDescriptor::create(dims);
    }
}

//    template <typename Type>
//    matrix(std::initializer_list<std::initializer_list<Type>> list) {
//        setup_from_list<2, Type>(list);
//    }
//    template <typename Type>
//    matrix(std::initializer_list<std::initializer_list<std::initializer_list<Type>>>
//    list) {
//        setup_from_list<3, Type>(list);
//    }
//    template <typename Type>
//    matrix(std::initializer_list<std::initializer_list<std::initializer_list<std::initializer_list<Type>>>>
//    list) {
//        setup_from_list<4, Type>(list);
//    }

//// MARK: // --- Unified Initialization Logic ---
//template <int Dims, typename BaseType, typename NestedList>
//void matrix::setup_from_list(const NestedList &list) {
//    this->dims = Dims;
//    
//    type = dtype_from_type<BaseType>();
//    
//    // 2. Trigger SBO logic if dimensions exceed threshold
//    if (this->dims > SBO_MAX_DIMS) {
//        array_desc.shared_arr_desc = SharedArrayDescriptor::create(this->dims);
//    }
//    
//    // 3. Extract the shape dynamically
//    extract_shape(this->shape(), list, 0);
//    
//    // 4. Calculate strides and total size
//    this->total_size = 1;
//    for (int i = 0; i < this->dims; ++i) {
//        this->total_size *= this->shape()[i];
//    }
//    
//    size_m current_stride = 1;
//    for (int i = this->dims - 1; i >= 0; --i) {
//        this->strides()[i] = current_stride;
//        current_stride *= this->shape()[i];
//    }
//    
//    // 5. Allocate raw memory
//    this->buffer = new uint8_t[this->total_size * sizeof(BaseType)];
//    
//    // 6. Flatten and copy data
//    BaseType *raw_ptr = static_cast<BaseType *>(this->buffer);
//    size_m offset = 0;
//    copy_data(raw_ptr, list, offset);
//}
//
//// --- Recursive Helpers (from previous step) ---
//template <typename ListType>
//void matrix::extract_shape(size_m *shape_arr,
//                           const std::initializer_list<ListType> &list,
//                           int current_dim) {
//    shape_arr[current_dim] = static_cast<size_m>(list.size());
//    if constexpr (is_init_list<ListType>::value) {
//        if (list.size() > 0) {
//            extract_shape(shape_arr, *list.begin(), current_dim + 1);
//        }
//    }
//}
//
//template <typename ListType, typename BaseType>
//void matrix::copy_data(BaseType *dest,
//                       const std::initializer_list<ListType> &list,
//                       size_m &offset) {
//    if constexpr (is_init_list<ListType>::value) {
//        for (const auto &sub_list : list) {
//            copy_data(dest, sub_list, offset);
//        }
//    } else {
//        for (const auto &item : list) {
//            dest[offset++] = item;
//        }
//    }
//}


void matrix::shareBuffer(matrix &mat) const {
    if (mat.tape) {
        mat.tape->update_cache((uint8_t*)buffer, metalBuffer, refCount);
    }
    mat.releaseBuffer();
    mat.buffer = buffer;
    mat.metalBuffer = metalBuffer;
    if (refCount) {
        mat.refCount = refCount;
        refCount->fetch_add(1, std::memory_order_relaxed);
    } else {
        mat.flags |= NON_OWNERSHIP_FLAG;
    }
}

inline void matrix::update_from_trace() {
    if (tape && tape->out_buffer != buffer) {
        releaseBuffer();
        buffer = tape->out_buffer;
        metalBuffer = tape->out_metal_buffer;
        refCount = tape->out_refcount;
//        if (refCount) {
            refCount->fetch_add(1);
//        }
    } else if (tape && tape->out_metal_buffer) {
        // A CPU -> Metal pass may add a wrapper without moving the buffer. Sibling
        // handles must adopt it too, or small inputs use setBytes with the previous
        // pass's host values while this pass is still queued on the GPU. Keep a
        // locally built wrapper when the tape has none (e.g. a tapeless/view input).
        metalBuffer = tape->out_metal_buffer;
    }
}
void matrix::calcStrides() {
    size_m *l_strides = strides();
    size_m *l_shape = shape();
    size_m acc = 1;
    for (int i = dims - 1; i >= 0; i--) {
        l_strides[i] = acc;
        acc *= l_shape[i];
    }
}

size_t matrix::accumul(const size_m* shape, uint32_t start, uint32_t end) {
    size_t acc = 1;
    for (uint32_t i = start; i < end; i++) {
        acc *= shape[i];
    }
    return acc;
}
size_t matrix::effectiveBufferSize() const {
    if (flags & NON_CONTIGUOUS_FLAG) {
        // CORRECT: Calculate the maximum memory offset generated by the strides
        size_t max_offset = 0;
        for (int d = 0; d < dims; ++d) {
            if (shape()[d] > 0) {
                // The max index for this dimension is (count - 1) * stride
                max_offset += (shape()[d] - 1) * strides()[d];
            }
        }
        // Buffer must be large enough to hold the last element
        return (max_offset + 1);
    } else {
        return total_size;
    }
}

inline void matrix::set_array_desc(const array_descriptor& new_array_desc) {
    const_cast<array_descriptor&>(new_array_desc).retain(dims);
    array_desc.release(dims);
    array_desc = new_array_desc;
}

inline void matrix::set_array_desc(const array_descriptor& new_array_desc, uint32_t new_dims) {
    const_cast<array_descriptor&>(new_array_desc).retain(new_dims);
    array_desc.release(dims);
    array_desc = new_array_desc;
}

matrix matrix::transpose(std::initializer_list<size_m> new_axis_order) const {
    assert(new_axis_order.size() == dims && "matrix: transpose => error: new_axis_order size must match matrix dimensions!");
    matrix output_view(dims, type);
    const size_m* input_shape = shape();
    const size_m* input_strides = strides();
    size_m* output_shape = output_view.shape();
    size_m* output_strides = output_view.strides();
//    shareBuffer(output_view);
    for (int i = 0; i < dims; i++) {
        int new_axii = *(new_axis_order.begin() + i);
        output_shape[i] = input_shape[new_axii];
        output_strides[i] = input_strides[new_axii];
    }
    output_view.total_size = total_size;
    output_view.flags = flags;
    output_view.flags |= NON_CONTIGUOUS_FLAG;
    auto prim = new TransposePrimitive(const_cast<matrix&>(*this), output_view.array_desc);
    prim->set_perm(new_axis_order.begin());
    output_view.tape = prim;
    return output_view;
}

matrix matrix::transpose(const std::vector<size_m>& new_axis_order) const {
    assert(new_axis_order.size() == dims && "matrix: transpose => error: new_axis_order size must match matrix dimensions!");
    matrix output_view(dims, type);
    const size_m* input_shape = shape();
    const size_m* input_strides = strides();
    size_m* output_shape = output_view.shape();
    size_m* output_strides = output_view.strides();
    for (int i = 0; i < dims; i++) {
        int new_axii = new_axis_order[i];
        output_shape[i] = input_shape[new_axii];
        output_strides[i] = input_strides[new_axii];
    }
    output_view.total_size = total_size;
    output_view.flags = flags | NON_CONTIGUOUS_FLAG;
    auto prim = new TransposePrimitive(const_cast<matrix&>(*this), output_view.array_desc);
    prim->set_perm(new_axis_order.data());
    output_view.tape = prim;
    return output_view;
}

// wraps a negative axis (counts from the end) and throws if it's still out of range, as MLX does
static size_m normalize_axis(int axis, uint32_t dims, const char* op) {
    int a = axis < 0 ? axis + (int)dims : axis;
    if (a < 0 || a >= (int)dims) {
        throw std::invalid_argument(std::string(op) + ": axis " + std::to_string(axis) + " is out of range for a " + std::to_string(dims) + "-dim matrix");
    }
    return (size_m)a;
}

matrix matrix::swapaxes(int axis1, int axis2) const {
    size_m a = normalize_axis(axis1, dims, "swapaxes");
    size_m b = normalize_axis(axis2, dims, "swapaxes");
    std::vector<size_m> order(dims);
    for (uint32_t i = 0; i < dims; i++) order[i] = i;
    std::swap(order[a], order[b]);
    return transpose(order);
}

matrix matrix::moveaxis(int source, int destination) const {
    size_m src = normalize_axis(source, dims, "moveaxis");
    size_m dst = normalize_axis(destination, dims, "moveaxis");
    // take `src` out of 0..dims-1, then put it back at `dst`
    std::vector<size_m> order;
    order.reserve(dims);
    for (uint32_t i = 0; i < dims; i++) if (i != src) order.push_back(i);
    order.insert(order.begin() + dst, src);
    return transpose(order);
}


matrix matrix::T() const {
    matrix output_view(dims, type);
    const size_m* input_shape   = shape();
    const size_m* input_strides = strides();
    size_m* output_shape   = output_view.shape();
    size_m* output_strides = output_view.strides();
    for (int i = 0; i < dims; i++) {
        output_shape[i]   = input_shape[dims - 1 - i];
        output_strides[i] = input_strides[dims - 1 - i];
    }
    output_view.total_size = total_size;
    output_view.flags      = flags;
    output_view.flags     |= NON_CONTIGUOUS_FLAG;
    size_m reversed[MAX_TENSOR_DIMS];
    for (int i = 0; i < dims; i++) reversed[i] = dims - 1 - i;
    auto prim = new TransposePrimitive(const_cast<matrix&>(*this), output_view.array_desc);
    prim->set_perm(reversed);
    output_view.tape = prim;
    return output_view;
}

matrix matrix::transpose(array_descriptor transpose_desc) const {
    matrix output_view(dims, type);
    output_view.set_array_desc(transpose_desc);
    output_view.total_size = total_size;
    output_view.flags = flags;
    output_view.flags |= NON_CONTIGUOUS_FLAG;
    output_view.tape = new TransposePrimitive(const_cast<matrix&>(*this), output_view.array_desc);
    return output_view;
}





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


//    static matrix matrix::withShape(std::initializer_list<size_m> shape, dtype
//    type) {
//        matrix output(shape.size(), type);
//        memcpy(output.shape(), shape.begin(), output.dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, output.dims);
//        output.buffer = new uint8_t[output.total_size * dtype_size(type)];
//        if (output.total_size > 10) {
//            output.buildMetalBuffer();
//        }
//        return output;
//    }

void matrix::print() const {
    const_cast<matrix&>(*this).update_from_trace();
    const_cast<matrix&>(*this).eval();
    if (!buffer)
        return;
    
    
    // The single dispatch call that handles the type erasure
    dispatch_type(this->type, this->buffer, [&](auto *typed_data) {
        // Extract the exact C++ type we are currently working with
        using T = std::decay_t<decltype(*typed_data)>;
        const size_m *s = shape();
        const size_m *st = strides();
        // 1. PRE-PASS: Find the maximum character width for alignment
        uint32_t max_width = 0;
        if (!(flags & NON_CONTIGUOUS_FLAG)) {
            for (size_t i = 0; i < total_size; ++i) {
                std::ostringstream oss;
                // Treat chars as numbers for printing
                if constexpr (std::is_same_v<T, char> ||
                              std::is_same_v<T, unsigned char> ||
                              std::is_same_v<T, int8_t>) {
                    oss << static_cast<int>(typed_data[i]);
                } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                    oss << static_cast<float>(typed_data[i]);
                } else {
                    oss << typed_data[i];
                }
                
                uint32_t current_length = (uint32_t)oss.str().length();
                if (current_length > max_width)
                    max_width = current_length;
            }
            
        } else {
            
            if (dims == 1) {
                for (size_t i = 0; i < s[0]; i++) {
                    std::ostringstream oss;
                    if constexpr (std::is_same_v<T, char> ||
                                  std::is_same_v<T, unsigned char> ||
                                  std::is_same_v<T, int8_t>) {
                        oss << static_cast<int>(typed_data[st[0]*i]);
                    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                        oss << static_cast<float>(typed_data[st[0]*i]);
                    } else {
                        oss << typed_data[st[0]*i];
                    }
                    uint32_t l = (uint32_t)oss.str().length();
                    if (l > max_width) max_width = l;
                }

            } else if (dims == 2) {
                for (size_t i = 0; i < s[0]; i++)
                for (size_t j = 0; j < s[1]; j++) {
                    std::ostringstream oss;
                    if constexpr (std::is_same_v<T, char> ||
                                  std::is_same_v<T, unsigned char> ||
                                  std::is_same_v<T, int8_t>) {
                        oss << static_cast<int>(typed_data[st[0]*i + st[1]*j]);
                    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                        oss << static_cast<float>(typed_data[st[0]*i + st[1]*j]);
                    } else {
                        oss << typed_data[st[0]*i + st[1]*j];
                    }
                    uint32_t l = (uint32_t)oss.str().length();
                    if (l > max_width) max_width = l;
                }

            } else if (dims == 3) {
                for (size_t i = 0; i < s[0]; i++)
                for (size_t j = 0; j < s[1]; j++)
                for (size_t k = 0; k < s[2]; k++) {
                    std::ostringstream oss;
                    if constexpr (std::is_same_v<T, char> ||
                                  std::is_same_v<T, unsigned char> ||
                                  std::is_same_v<T, int8_t>) {
                        oss << static_cast<int>(typed_data[st[0]*i + st[1]*j + st[2]*k]);
                    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                        oss << static_cast<float>(typed_data[st[0]*i + st[1]*j + st[2]*k]);
                    } else {
                        oss << typed_data[st[0]*i + st[1]*j + st[2]*k];
                    }
                    uint32_t l = (uint32_t)oss.str().length();
                    if (l > max_width) max_width = l;
                }

            } else if (dims == 4) {
                for (size_t l = 0; l < s[0]; l++)
                for (size_t i = 0; i < s[1]; i++)
                for (size_t j = 0; j < s[2]; j++)
                for (size_t k = 0; k < s[3]; k++) {
                    std::ostringstream oss;
                    if constexpr (std::is_same_v<T, char> ||
                                  std::is_same_v<T, unsigned char> ||
                                  std::is_same_v<T, int8_t>) {
                        oss << static_cast<int>(typed_data[st[0]*l + st[1]*i + st[2]*j + st[3]*k]);
                    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                        oss << static_cast<float>(typed_data[st[0]*l + st[1]*i + st[2]*j + st[3]*k]);
                    } else {
                        oss << typed_data[st[0]*l + st[1]*i + st[2]*j + st[3]*k];
                    }
                    uint32_t len = (uint32_t)oss.str().length();
                    if (len > max_width) max_width = len;
                }
            }
        }
        

        
        // Tiny helper to print a single element with correct width and casting
        auto print_elem = [&](size_t flat_index) {
            std::cout << std::setw(max_width);
            if constexpr (std::is_same_v<T, char> ||
                          std::is_same_v<T, unsigned char> ||
                          std::is_same_v<T, int8_t>) {
                std::cout << static_cast<int>(typed_data[flat_index]);
            } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                std::cout << static_cast<float>(typed_data[flat_index]);
            } else {
                std::cout << typed_data[flat_index];
            }
        };
        
        // 2. YOUR HARDCODED LOOPS (Strictly typed, zero branching!)
        if (dims == 0) {
            std::cout << "matrix: 0D \n";
            print_elem(0);
            std::cout << " \n";
        } else if (dims == 1) {
            std::cout << "{ ";
            for (size_t i = 0; i < s[0]; i++) {
                print_elem(st[0] * i);
                std::cout << " ";
            }
            std::cout << "}\n";
        } else if (dims == 2) {
            std::cout << "{\n";
            for (size_t i = 0; i < s[0]; i++) {
                std::cout << "  { ";
                for (size_t j = 0; j < s[1]; j++) {
                    print_elem(st[0] * i + st[1] * j);
                    if (j < s[1] - 1)
                        std::cout << ", ";
                }
                std::cout << " }\n";
            }
            std::cout << "}\n";
        } else if (dims == 3) {
            std::cout << "{\n";
            for (size_t i = 0; i < s[0]; i++) {
                std::cout << "  {\n";
                for (size_t j = 0; j < s[1]; j++) {
                    std::cout << "    { ";
                    for (size_t k = 0; k < s[2]; k++) {
                        print_elem(st[0] * i + st[1] * j + st[2] * k);
                        if (k < s[2] - 1)
                            std::cout << ", ";
                    }
                    std::cout << " }";
                    if (j < s[1] - 1)
                        std::cout << ",\n";
                }
                std::cout << "\n  }";
                if (i < s[0] - 1)
                    std::cout << ",\n";
            }
            std::cout << "\n}\n";
        } else if (dims == 4) {
            std::cout << "{ \n";
            for (size_t l = 0; l < s[0]; l++) {
                std::cout << "  { \n";
                for (size_t i = 0; i < s[1]; i++) {
                    std::cout << "      { ";
                    for (size_t j = 0; j < s[2]; j++) {
                        std::cout << "{ ";
                        for (size_t k = 0; k < s[3]; k++) {
                            print_elem(st[0] * l + st[1] * i + st[2] * j + st[3] * k);
                            std::cout << " ";
                        }
                        std::cout << "} ";
                    }
                    std::cout << "} ";
                    std::cout << "\n";
                }
                std::cout << "  } \n";
                
            }
            std::cout << "}";
        } else {
            std::cerr << "Printing only supported up to 4D matrices.\n";
        }
    }); // End of lambda & dispatcher
}

inline void setBufferOrBytes(id<MTLComputeCommandEncoder> commandEncoder,
                             const matrix &tensor, NSUInteger index) {
    if (tensor.metalBuffer) {
        NSUInteger offset = (uint8_t*)tensor.buffer - (uint8_t*)[tensor.metalBuffer contents];
        [commandEncoder setBuffer:tensor.metalBuffer offset:offset atIndex:index];
    } else {
        [commandEncoder setBytes:tensor.buffer length:tensor.effectiveBufferSize() * dtype_size(tensor.type) atIndex:index];
    }
}

// A threadgroup for dispatchThreads over `grid`: up to 256 threads, filled along x, then y, then z.
// A fixed width larger than the grid's x gets clipped by Metal: the old fixed 16 against a [M, 3]
// output's 3 columns left groups of 3 threads, most of each 32-lane SIMD group idle.
static MTLSize threadgroup_for_grid(MTLSize grid, NSUInteger max_threads) {
    const NSUInteger budget = std::min<NSUInteger>(256, max_threads);
    const NSUInteger x = std::max<NSUInteger>(1, std::min<NSUInteger>(grid.width, budget));
    const NSUInteger y = std::max<NSUInteger>(1, std::min<NSUInteger>(grid.height, budget / x));
    const NSUInteger z = std::max<NSUInteger>(1, std::min<NSUInteger>(grid.depth, budget / (x * y)));
    return MTLSizeMake(x, y, z);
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

//    static matrix matrix::zeros(std::initializer_list<size_m> shapeI, dtype
//    type = dtype::Float) {
//        matrix output((uint32_t)shapeI.size(), type);
//
//        if (output.dims > SBO_MAX_DIMS) {
//            output.array_desc.shared_arr_desc =
//            SharedArrayDescriptor::create(output.dims);
//        }
//        memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, output.dims);
//        output.buffer = new uint8_t[output.total_size * dtype_size(type)];
//        if (output.total_size > 10) {
//            output.buildMetalBuffer();
//        }
//        memset(output.buffer, 0, output.total_size * dtype_size(type));
//        return output;
//    }
//
//    static matrix matrix::ones(std::initializer_list<size_m> shapeI, dtype
//    type = dtype::Float) {
//        matrix output((uint32_t)shapeI.size(), type);
//
//        if (output.dims > SBO_MAX_DIMS) {
//            output.array_desc.shared_arr_desc =
//            SharedArrayDescriptor::create(output.dims);
//        }
//        memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, output.dims);
//        output.buffer = new uint8_t[output.total_size * dtype_size(type)];
//        if (output.total_size > 10) {
//            output.buildMetalBuffer();
//        }
//        dispatch_type(type, output.buffer, [&](auto* typed_ptr) {
//            std::fill(typed_ptr, typed_ptr + output.total_size, 1);
//        });
//        return output;
//    }

matrix matrix::ones() const {
    matrix output(dims, type);
    memcpy(output.shape(), shape(), dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, dims);
    output.buffer = new uint8_t[output.total_size * dtype_size(type)];
    if (total_size > 10) {
        output.buildMetalBuffer();
    }
    dispatch_type(type, output.buffer, [&](auto *typed_ptr) {
        std::fill(typed_ptr, typed_ptr + output.total_size, 1);
    });
    return output;
}

matrix matrix::zeros() const {
    matrix output(dims, type);
    memcpy(output.shape(), shape(), dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, dims);
    output.buffer = new uint8_t[output.total_size * dtype_size(type)];
    if (total_size > 10) {
        output.buildMetalBuffer();
    }
    memset(output.buffer, 0, output.total_size * dtype_size(type));
    return output;
}

matrix matrix::zeros(std::initializer_list<size_m> shapeI, dtype type) {
    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    output.tape = new GeneratorPrimitive(
        [](matrix& out) {
            memset(out.buffer, 0, out.total_size * dtype_size(out.type));
        },
        [](matrix& out) {
            // Zero is the one fill value that's the same byte pattern for every dtype,
            // so this can be a real device-side blit instead of a CPU write.
            id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
            GlobalGPUManager.endCommandEncoding();
            id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer blitCommandEncoder];
            [blitEncoder fillBuffer:out.metalBuffer range:NSMakeRange(0, out.total_size * dtype_size(out.type)) value:0];
            [blitEncoder endEncoding];
        });
    return output;
}

matrix matrix::zeros(const std::vector<size_m>& shapeI, dtype type) {
    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.data(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    output.tape = new GeneratorPrimitive(
        [](matrix& out) {
            memset(out.buffer, 0, out.total_size * dtype_size(out.type));
        },
        [](matrix& out) {
            id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
            GlobalGPUManager.endCommandEncoding();
            id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer blitCommandEncoder];
            [blitEncoder fillBuffer:out.metalBuffer range:NSMakeRange(0, out.total_size * dtype_size(out.type)) value:0];
            [blitEncoder endEncoding];
        });
    return output;
}

matrix matrix::ones(std::initializer_list<size_m> shapeI, dtype type) {
    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    // Unlike zero, "one" is a different bit pattern per dtype, so there's no single-byte
    // blit fill available.
    auto fill_ones_cpu = [](matrix& out) {
        dispatch_type(out.type, out.buffer, [&](auto* data) {
            std::fill(data, data + out.total_size, static_cast<std::decay_t<decltype(*data)>>(1));
        });
    };
    auto fill_ones_gpu = [](matrix& out) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)out.type;
        if (!GlobalGPUManager.FillOnesInit[typeCode]) {
            GlobalGPUManager.initFillOnes(typeCode);
        }
        [commandEncoder setComputePipelineState:GlobalGPUManager.FillOnesComputeState[typeCode]];
        setBufferOrBytes(commandEncoder, out, 0);
        uint size = (uint)out.total_size;
        [commandEncoder setBytes:&size length:sizeof(uint) atIndex:1];

        auto dispatchSize = MTLSizeMake(size, 1, 1);
        auto threadsPerGroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
        [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];
    };
    output.tape = new GeneratorPrimitive(fill_ones_cpu, fill_ones_gpu);
    return output;
}

matrix matrix::gaussian(std::initializer_list<size_m> shapeI, float std_dev, bool normalize, dtype type) {
    if (type != dtype::Float && type != dtype::Float16) {
        throw std::invalid_argument("matrix::gaussian: only Float and Float16 are supported");
    }

    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    auto fill_gaussian = [std_dev, normalize](matrix& out) {
        dispatch_type(out.type, out.buffer, [&](auto* buf) {
            using T = std::decay_t<decltype(*buf)>;
            float sum = 0.0f;

            if (out.dims == 1) {
                float c0 = (out.shape()[0] - 1) / 2.0f;
                for (size_m i = 0; i < out.shape()[0]; ++i) {
                    float dx = i - c0;
                    float val = std::exp(-(dx*dx) / (2 * std_dev * std_dev));
                    buf[i] = (T)val;
                    sum += val;
                }
            } else if (out.dims == 2) {
                float c0 = (out.shape()[0] - 1) / 2.0f;
                float c1 = (out.shape()[1] - 1) / 2.0f;
                for (size_m i = 0; i < out.shape()[0]; ++i) {
                    for (size_m j = 0; j < out.shape()[1]; ++j) {
                        float dx = i - c0;
                        float dy = j - c1;
                        float val = std::exp(-(dx*dx + dy*dy) / (2 * std_dev * std_dev));
                        buf[i * out.strides()[0] + j] = (T)val;
                        sum += val;
                    }
                }
            } else if (out.dims == 3) {
                float c0 = (out.shape()[0] - 1) / 2.0f;
                float c1 = (out.shape()[1] - 1) / 2.0f;
                float c2 = (out.shape()[2] - 1) / 2.0f;
                for (size_m i = 0; i < out.shape()[0]; ++i) {
                    for (size_m j = 0; j < out.shape()[1]; ++j) {
                        for (size_m k = 0; k < out.shape()[2]; ++k) {
                            float dx = i - c0;
                            float dy = j - c1;
                            float dz = k - c2;
                            float val = std::exp(-(dx*dx + dy*dy + dz*dz) / (2 * std_dev * std_dev));
                            buf[i * out.strides()[0] + j * out.strides()[1] + k] = (T)val;
                            sum += val;
                        }
                    }
                }
            }

            if (normalize && sum > 0.0f) {
                for (size_t i = 0; i < out.total_size; ++i) {
                    buf[i] = (T)((float)buf[i] / sum);
                }
            }
        });
    };
    auto gpu_gen = [std_dev, normalize](matrix& out) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)out.type;
        if (!GlobalGPUManager.GaussianFillInit[typeCode]) {
            GlobalGPUManager.initGaussianFill(typeCode);
        }

        // Padded to 3 entries: an unused trailing dim gets shape=1/stride=0, which pins its
        // index to 0 in the kernel and zeroes its (dx/dy/dz) term, so one kernel body covers
        // the 1D/2D/3D cases without branching on dims (mirrors the CPU loop above).
        simd_uint3 shape3 = simd_make_uint3(
            (uint32_t)out.shape()[0],
            out.dims >= 2 ? (uint32_t)out.shape()[1] : 1,
            out.dims >= 3 ? (uint32_t)out.shape()[2] : 1);
        simd_uint3 strides3 = simd_make_uint3(
            (uint32_t)out.strides()[0],
            out.dims >= 2 ? (uint32_t)out.strides()[1] : 0,
            out.dims >= 3 ? (uint32_t)out.strides()[2] : 0);

        // Scratch buffer for the running sum (only consumed when normalizing). Kept float
        // regardless of out.type since summing in half would lose too much precision.
        // Safe to zero straight from the CPU since no GPU command has touched it yet.
        id<MTLBuffer> sumBuffer = [GlobalGPUManager.metalDevice newBufferWithLength:sizeof(float)
                                                                             options:MTLResourceStorageModeShared];
        memset(sumBuffer.contents, 0, sizeof(float));

        [commandEncoder setComputePipelineState:GlobalGPUManager.GaussianFillComputeState[typeCode]];
        setBufferOrBytes(commandEncoder, out, 0);
        [commandEncoder setBuffer:sumBuffer offset:0 atIndex:1];
        uint size = (uint)out.total_size;
        [commandEncoder setBytes:&size length:sizeof(uint) atIndex:2];
        [commandEncoder setBytes:&shape3 length:sizeof(simd_uint3) atIndex:3];
        [commandEncoder setBytes:&strides3 length:sizeof(simd_uint3) atIndex:4];
        [commandEncoder setBytes:&std_dev length:sizeof(float) atIndex:5];

        auto dispatchSize = MTLSizeMake(size, 1, 1);
        auto threadsPerGroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
        [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];

        if (normalize) {
            // Same encoder, same buffers: Metal's resource hazard tracking serializes this
            // dispatch after the fill above, so it always sees the completed sum/fill - the
            // same assumption every chained op in this graph already relies on.
            if (!GlobalGPUManager.GaussianNormalizeInit[typeCode]) {
                GlobalGPUManager.initGaussianNormalize(typeCode);
            }
            [commandEncoder setComputePipelineState:GlobalGPUManager.GaussianNormalizeComputeState[typeCode]];
            setBufferOrBytes(commandEncoder, out, 0);
            [commandEncoder setBytes:&size length:sizeof(uint) atIndex:1];
            [commandEncoder setBuffer:sumBuffer offset:0 atIndex:2];
            [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];
        }
    };
    output.tape = new GeneratorPrimitive(fill_gaussian, gpu_gen);
    return output;
}

// Classic improved-Perlin (Ken Perlin, 2002), ported from the CPU reference in
// MatrixH.mm's noise_texture(). grad()/fade()/lerp() all take the full x/y/z of the
// sample point, so every axis of shapeI (up to 3) correlates identically - a 2D or 1D
// output is a real fixed-z (or fixed-y,z) slice of one coherent 3D field, not a 1D
// noise line reshaped into more dimensions.
matrix matrix::perlin(std::initializer_list<size_m> shapeI, float scale, int octaves, float persistence, float lacunarity) {
    return matrix::perlin(shapeI, ScalarArg(scale), ScalarArg(octaves), ScalarArg(persistence), ScalarArg(lacunarity));
}

// One perlin() parameter, resolved: either a constant baked into the closures, or an index
// into the generator's `inputs` (a tracked 1-element matrix, read when the kernel runs).
struct PerlinParam {
    int input = -1;
    float constant = 0.0f;
};

static PerlinParam perlin_param(const ScalarArg& arg, dtype expected, const char* name, std::vector<matrix>& inputs) {
    PerlinParam p;
    if (!arg.is_tracked) {
        p.constant = arg.constant;
        return p;
    }
    if (arg.tracked.total_size != 1) {
        throw std::invalid_argument(std::string("matrix::perlin: tracked `") + name + "` must have exactly 1 element");
    }
    // The GPU kernel reads the bound bytes as the parameter's own type, so a tracked matrix
    // must already be that type (a Float matrix bound as `int octaves` would be garbage).
    if (arg.tracked.type != expected) {
        throw std::invalid_argument(std::string("matrix::perlin: tracked `") + name + "` must be " +
                                    (expected == dtype::Int32 ? "Int32" : "Float"));
    }
    p.input = (int)inputs.size();
    inputs.push_back(arg.tracked);
    return p;
}

matrix matrix::perlin(std::initializer_list<size_m> shapeI, const ScalarArg& scale_arg, const ScalarArg& octaves_arg, const ScalarArg& persistence_arg, const ScalarArg& lacunarity_arg) {
    std::vector<matrix> inputs;
    PerlinParam scale_p       = perlin_param(scale_arg,       dtype::Float, "scale",       inputs);
    PerlinParam octaves_p     = perlin_param(octaves_arg,     dtype::Int32, "octaves",     inputs);
    PerlinParam persistence_p = perlin_param(persistence_arg, dtype::Float, "persistence", inputs);
    PerlinParam lacunarity_p  = perlin_param(lacunarity_arg,  dtype::Float, "lacunarity",  inputs);

    matrix output((uint32_t)shapeI.size(), dtype::Float);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    // Same rationale as randint()/rand(): draw once at graph-build time so the CPU and
    // GPU closures (only one of which ever fires) agree, and re-evaluating this node
    // later (lazy eval) doesn't depend on unrelated rand() calls in between.
    std::mt19937 seed_rng((uint32_t)std::rand());
    std::uniform_real_distribution<float> seed_dist(0.0f, 1000.0f);
    simd_float3 seed_offset = simd_make_float3(seed_dist(seed_rng), seed_dist(seed_rng), seed_dist(seed_rng));

    auto fill_perlin_cpu = [scale_p, octaves_p, persistence_p, lacunarity_p, seed_offset](matrix& out, std::vector<matrix>& ins) {
        // Tracked inputs are already evaluated on the CPU by GeneratorPrimitive's DFS.
        const float scale       = scale_p.input       < 0 ? scale_p.constant       : *(float*)ins[scale_p.input].buffer;
        const int   octaves     = octaves_p.input     < 0 ? (int)octaves_p.constant : *(int32_t*)ins[octaves_p.input].buffer;
        const float persistence = persistence_p.input < 0 ? persistence_p.constant : *(float*)ins[persistence_p.input].buffer;
        const float lacunarity  = lacunarity_p.input  < 0 ? lacunarity_p.constant  : *(float*)ins[lacunarity_p.input].buffer;
        static constexpr int p[512] = {
            151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,
            8,99,37,240,21,10,23,190,6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,
            35,11,32,57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,74,165,71,
            134,139,48,27,166,77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,
            55,46,245,40,244,102,143,54,65,25,63,161,1,216,80,73,209,76,132,187,208,89,
            18,169,200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,52,217,226,
            250,124,123,5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,
            189,28,42,223,183,170,213,119,248,152,2,44,154,163,70,221,153,101,155,167,43,
            172,9,129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,218,246,97,
            228,251,34,242,193,238,210,144,12,191,179,162,241,81,51,145,235,249,14,239,
            107,49,192,214,31,181,199,106,157,184,84,204,176,115,121,50,45,127,4,150,254,
            138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180,
            151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,
            8,99,37,240,21,10,23,190,6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,
            35,11,32,57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,74,165,71,
            134,139,48,27,166,77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,
            55,46,245,40,244,102,143,54,65,25,63,161,1,216,80,73,209,76,132,187,208,89,
            18,169,200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,52,217,226,
            250,124,123,5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,
            189,28,42,223,183,170,213,119,248,152,2,44,154,163,70,221,153,101,155,167,43,
            172,9,129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,218,246,97,
            228,251,34,242,193,238,210,144,12,191,179,162,241,81,51,145,235,249,14,239,
            107,49,192,214,31,181,199,106,157,184,84,204,176,115,121,50,45,127,4,150,254,
            138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
        };
        auto fade = [](float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
        auto lerp = [](float t, float a, float b) { return a + t * (b - a); };
        auto grad = [](int hash, float x, float y, float z) {
            int h = hash & 15;
            float u = h < 8 ? x : y;
            float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
            return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
        };
        auto perlin3d = [&](float x, float y, float z) -> float {
            int X = (int)std::floor(x) & 255;
            int Y = (int)std::floor(y) & 255;
            int Z = (int)std::floor(z) & 255;
            x -= std::floor(x); y -= std::floor(y); z -= std::floor(z);
            float u = fade(x), v = fade(y), w = fade(z);
            int A = p[X] + Y, AA = p[A] + Z, AB = p[A + 1] + Z;
            int B = p[X + 1] + Y, BA = p[B] + Z, BB = p[B + 1] + Z;
            return lerp(w, lerp(v, lerp(u, grad(p[AA], x, y, z), grad(p[BA], x - 1, y, z)),
                                    lerp(u, grad(p[AB], x, y - 1, z), grad(p[BB], x - 1, y - 1, z))),
                           lerp(v, lerp(u, grad(p[AA + 1], x, y, z - 1), grad(p[BA + 1], x - 1, y, z - 1)),
                                    lerp(u, grad(p[AB + 1], x, y - 1, z - 1), grad(p[BB + 1], x - 1, y - 1, z - 1))));
        };
        auto fbm = [&](float x, float y, float z) -> float {
            float value = 0.0f, amplitude = 1.0f, frequency = 1.0f, max_value = 0.0f;
            for (int o = 0; o < octaves; ++o) {
                value += perlin3d(x * frequency, y * frequency, z * frequency) * amplitude;
                max_value += amplitude;
                amplitude *= persistence;
                frequency *= lacunarity;
            }
            float noise_val = max_value > 0.0f ? value / max_value : 0.0f;
            // perlin3d/fbm is signed, roughly in [-1, 1] - remap to [0, 1] for display,
            // matching the original CPU reference in MatrixH.mm's noise_texture().
            return std::max(0.0f, std::min(1.0f, noise_val * 0.5f + 0.5f));
        };

        float* buf = (float*)out.buffer;
        if (out.dims == 1) {
            for (size_m i = 0; i < out.shape()[0]; ++i) {
                float x = (float(i) / float(out.shape()[0])) * scale + seed_offset.x;
                buf[i] = fbm(x, seed_offset.y, seed_offset.z);
            }
        } else if (out.dims == 2) {
            for (size_m i = 0; i < out.shape()[0]; ++i) {
                float x = (float(i) / float(out.shape()[0])) * scale + seed_offset.x;
                for (size_m j = 0; j < out.shape()[1]; ++j) {
                    float y = (float(j) / float(out.shape()[1])) * scale + seed_offset.y;
                    buf[i * out.strides()[0] + j] = fbm(x, y, seed_offset.z);
                }
            }
        } else if (out.dims == 3) {
            for (size_m i = 0; i < out.shape()[0]; ++i) {
                float x = (float(i) / float(out.shape()[0])) * scale + seed_offset.x;
                for (size_m j = 0; j < out.shape()[1]; ++j) {
                    float y = (float(j) / float(out.shape()[1])) * scale + seed_offset.y;
                    for (size_m k = 0; k < out.shape()[2]; ++k) {
                        float z = (float(k) / float(out.shape()[2])) * scale + seed_offset.z;
                        buf[i * out.strides()[0] + j * out.strides()[1] + k] = fbm(x, y, z);
                    }
                }
            }
        }
    };

    auto fill_perlin_gpu = [scale_p, octaves_p, persistence_p, lacunarity_p, seed_offset](matrix& out, std::vector<matrix>& ins) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        if (!GlobalGPUManager.PerlinInit) {
            GlobalGPUManager.initPerlin();
        }

        // Same padding trick as fill_gaussian_f32: unused trailing axes get shape=1/stride=0.
        simd_uint3 shape3 = simd_make_uint3(
            (uint32_t)out.shape()[0],
            out.dims >= 2 ? (uint32_t)out.shape()[1] : 1,
            out.dims >= 3 ? (uint32_t)out.shape()[2] : 1);
        simd_uint3 strides3 = simd_make_uint3(
            (uint32_t)out.strides()[0],
            out.dims >= 2 ? (uint32_t)out.strides()[1] : 0,
            out.dims >= 3 ? (uint32_t)out.strides()[2] : 0);

        [commandEncoder setComputePipelineState:GlobalGPUManager.PerlinComputeState];
        setBufferOrBytes(commandEncoder, out, 0);
        uint size = (uint)out.total_size;
        [commandEncoder setBytes:&size length:sizeof(uint) atIndex:1];
        [commandEncoder setBytes:&shape3 length:sizeof(simd_uint3) atIndex:2];
        [commandEncoder setBytes:&strides3 length:sizeof(simd_uint3) atIndex:3];
        // Constants go in with setBytes. Tracked inputs are bound with setBufferOrBytes rather
        // than read on the host here: one computed earlier in this same command buffer only
        // has its value once its kernel has run, which the GPU orders but the host can't see.
        auto bind_float = [&](const PerlinParam& p, NSUInteger index) {
            if (p.input < 0) { float v = p.constant; [commandEncoder setBytes:&v length:sizeof(float) atIndex:index]; }
            else { setBufferOrBytes(commandEncoder, ins[p.input], index); }
        };
        bind_float(scale_p, 4);
        [commandEncoder setBytes:&seed_offset length:sizeof(simd_float3) atIndex:5];
        if (octaves_p.input < 0) { int oct = (int)octaves_p.constant; [commandEncoder setBytes:&oct length:sizeof(int) atIndex:6]; }
        else { setBufferOrBytes(commandEncoder, ins[octaves_p.input], 6); }
        bind_float(persistence_p, 7);
        bind_float(lacunarity_p, 8);

        auto dispatchSize = MTLSizeMake(size, 1, 1);
        auto threadsPerGroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
        [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];
    };

    output.tape = new GeneratorPrimitive(fill_perlin_cpu, fill_perlin_gpu, inputs);
    return output;
}

matrix matrix::randint(int low, int high, std::initializer_list<size_m> shapeI, dtype type) {
    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    // Drawn once at graph-build time so both closures (only one of which ever fires) agree,
    // and so re-running this node (e.g. a JIT-compiled graph resetting `evaluated`) is reproducible.
    simd_uint2 key = simd_make_uint2((uint32_t)std::rand(), (uint32_t)std::rand());

    auto cpu_gen = [low, high, key](matrix& out) {
        // Seeded from the captured key, not the global std::rand() stream: eval() can fire an
        // arbitrary amount of time after this node was built (lazy), so drawing from the shared,
        // mutable global RNG here would make the output depend on unrelated rand() calls that
        // happened to run in between, rather than on this node's own key.
        std::mt19937 rng(key.x ^ (key.y * 0x9E3779B9u));
        std::uniform_int_distribution<int> dist(low, high - 1);
        dispatch_type(out.type, out.buffer, [&](auto* data) {
            for (size_t i = 0; i < out.total_size; i++) {
                data[i] = dist(rng);
            }
        });
    };

    auto gpu_gen = [low, high, key](matrix& out) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)out.type;
        if (!GlobalGPUManager.RandintInit[typeCode]) {
            GlobalGPUManager.initRandint(typeCode);
        }
        [commandEncoder setComputePipelineState:GlobalGPUManager.RandintComputeState[typeCode]];
        setBufferOrBytes(commandEncoder, out, 0);
        uint size = (uint)out.total_size;
        [commandEncoder setBytes:&key length:sizeof(simd_uint2) atIndex:1];
        [commandEncoder setBytes:&size length:sizeof(uint) atIndex:2];

        uint threadCount;
        if (out.type == dtype::Int64) {
            // randint_i64 (random_kernel.metal) takes 64-bit bounds and fills one element per thread
            int64_t l = low;
            uint64_t range = (uint64_t)((int64_t)high - low);
            [commandEncoder setBytes:&l length:sizeof(int64_t) atIndex:3];
            [commandEncoder setBytes:&range length:sizeof(uint64_t) atIndex:4];
            threadCount = size;
        } else {
            int l = low;
            uint32_t range = (uint32_t)(high - low);
            [commandEncoder setBytes:&l length:sizeof(int) atIndex:3];
            [commandEncoder setBytes:&range length:sizeof(uint32_t) atIndex:4];
            threadCount = (size + 1) / 2;   // each thread fills 2 elements
        }
        auto dispatchSize = MTLSizeMake(threadCount, 1, 1);
        auto threadsPerGroup = MTLSizeMake((threadCount < 256 ? threadCount : 256), 1, 1);
        [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];
    };

    output.tape = new GeneratorPrimitive(cpu_gen, gpu_gen);
    return output;
}

matrix matrix::rand(std::initializer_list<size_m> shapeI, dtype type) {
    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    simd_uint2 key = simd_make_uint2((uint32_t)std::rand(), (uint32_t)std::rand());

    auto cpu_gen = [key](matrix& out) {
        // Same rationale as randint(): seed from the captured key, not the global rand() stream.
        std::mt19937 rng(key.x ^ (key.y * 0x9E3779B9u));
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        dispatch_type(out.type, out.buffer, [&](auto* data) {
            for (size_t i = 0; i < out.total_size; i++) {
                data[i] = dist(rng);
            }
        });
    };

    auto gpu_gen = [key](matrix& out) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)out.type;
        if (!GlobalGPUManager.RandInit[typeCode]) {
            GlobalGPUManager.initRand(typeCode);
        }
        [commandEncoder setComputePipelineState:GlobalGPUManager.RandComputeState[typeCode]];
        setBufferOrBytes(commandEncoder, out, 0);
        uint size = (uint)out.total_size;
        [commandEncoder setBytes:&key length:sizeof(simd_uint2) atIndex:1];
        [commandEncoder setBytes:&size length:sizeof(uint) atIndex:2];

        uint threadCount = (size + 1) / 2;   // each thread fills 2 elements
        auto dispatchSize = MTLSizeMake(threadCount, 1, 1);
        auto threadsPerGroup = MTLSizeMake((threadCount < 256 ? threadCount : 256), 1, 1);
        [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];
    };

    output.tape = new GeneratorPrimitive(cpu_gen, gpu_gen);
    return output;
}

matrix matrix::randn(std::initializer_list<size_m> shapeI, dtype type) {
    matrix output((uint32_t)shapeI.size(), type);
    memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    simd_uint2 key = simd_make_uint2((uint32_t)std::rand(), (uint32_t)std::rand());

    auto cpu_gen = [key](matrix& out) {
        // Same rationale as randint(): seed from the captured key, not the global rand() stream.
        std::mt19937 rng(key.x ^ (key.y * 0x9E3779B9u));
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        dispatch_type(out.type, out.buffer, [&](auto* data) {
            for (size_t i = 0; i < out.total_size; i += 2) {
                float u1 = dist(rng);
                float u2 = dist(rng);
                float z0 = std::sqrt(-2.0f * std::log(u1 + 1e-7f)) * std::cos(2.0f * (float)M_PI * u2);
                data[i] = z0;
                if (i + 1 < out.total_size) {
                    float z1 = std::sqrt(-2.0f * std::log(u1 + 1e-7f)) * std::sin(2.0f * (float)M_PI * u2);
                    data[i+1] = z1;
                }
            }
        });
    };

    auto gpu_gen = [key](matrix& out) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)out.type;
        if (!GlobalGPUManager.RandnInit[typeCode]) {
            GlobalGPUManager.initRandn(typeCode);
        }
        [commandEncoder setComputePipelineState:GlobalGPUManager.RandnComputeState[typeCode]];
        setBufferOrBytes(commandEncoder, out, 0);
        uint size = (uint)out.total_size;
        [commandEncoder setBytes:&key length:sizeof(simd_uint2) atIndex:1];
        [commandEncoder setBytes:&size length:sizeof(uint) atIndex:2];

        auto dispatchSize = MTLSizeMake(size, 1, 1);   // fill_normal: 1 output/thread
        auto threadsPerGroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
        [commandEncoder dispatchThreads:dispatchSize threadsPerThreadgroup:threadsPerGroup];
    };

    output.tape = new GeneratorPrimitive(cpu_gen, gpu_gen);
    return output;
}

matrix matrix::eye(uint m, uint n, int k, dtype type ) {
    matrix output = matrix::zeros({ m, n }, type);
    output.eval(); // zeros() is now lazy; need the zero-filled buffer materialized before writing the diagonal directly
    // Diagonal length: k >= 0 starts at [0, k] and runs out of columns first; k < 0 starts at
    // [|k|, 0] and runs out of rows. Past the edge (|k| >= n or m) there's no diagonal at all.
    uint ak = (uint)std::abs(k);
    uint iteration = k >= 0 ? (ak < n ? MIN(m, n - ak) : 0)
                            : (ak < m ? MIN(m - ak, n) : 0);
    dispatch_type(type, output.buffer, [&](auto *outBuff) {
        
        if (0 <= k) {
            for (int i = 0; i < iteration; i++) {
                // [i, j+k]
                outBuff[i * output.shape()[1] + i + k] = 1;
            }

        } else {
            for (int i = 0; i < iteration; i++) {
                // [i, i-abs(k)] => same as shifting it down => [i+abs(k), i]
                // Since k is -ve => [i-k, i]
                // Moving the Diagnol Left is Same as moving it above as y = (x + k) ==> (y - k) = x
                outBuff[(i - k) * output.shape()[1] + i] = 1;
            }
        }
    });

    // The diagonal was written by hand, so the zeros() tape must go: re-running it (clear_trace_checks)
    // zero-filled the buffer again. Tapeless, like matrix::of: the caller decides whether it's a leaf.
    output.releaseTape();   // the matrix keeps its own hold on the buffer; the cache's goes with the tape
    if (!output.metalBuffer && output.total_size > 10) output.buildMetalBuffer();
    return output;
}

matrix matrix::leaf(std::initializer_list<size_m> shape, dtype type) {
    matrix output = matrix::zeros(shape, type);
    output.eval(); // zeros() is now lazy; materialize (and refcount) the buffer before wrapping it as a leaf
    if (!output.metalBuffer) output.buildMetalBuffer();
    output.releaseTape(); // drop the GeneratorPrimitive tape before attaching LeafPrimitive
    output.tape = new LeafPrimitive(output);
    return output;
}

matrix matrix::leaf(const std::vector<size_m>& shape, dtype type) {
    matrix output = matrix::zeros(shape, type);
    output.eval();
    if (!output.metalBuffer) output.buildMetalBuffer();
    output.releaseTape();
    output.tape = new LeafPrimitive(output);
    return output;
}

matrix matrix::host_op(const std::vector<size_m>& shape, dtype type,
                       std::function<void(matrix& out, std::vector<matrix>& ins)> fn,
                       const std::vector<matrix>& inputs) {
    matrix output((uint32_t)shape.size(), type);
    memcpy(output.shape(), shape.data(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    // The inputs were evaluated by the DFS just before this runs, but on Metal that only means
    // their kernels are encoded into this thread's command buffer. Host code reads their memory
    // directly, so finish that work first (later nodes in the pass start a new command buffer).
    auto gpu_fn = [fn](matrix& out, std::vector<matrix>& ins) {
        if (GlobalGPUManager._thread_gCommandBuffer) {
            GlobalGPUManager.endCommandEncoding();
            GlobalGPUManager.commitCommandBuffer();
        }
        fn(out, ins);
    };
    output.tape = new GeneratorPrimitive(fn, gpu_fn, inputs);
    return output;
}

GpuFunc gpu_func(const std::string& name, DispatchGrid grid) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) {
        throw std::invalid_argument("gpu_func: every axis of the dispatch grid of '" + name + "' must be at least 1");
    }
    GlobalGPUManager.create_custom(name);
    return GpuFunc{name, grid};
}

// Binds `t` as block `block` of a gpu_func kernel: buffer, shape, strides, dims (see GpuFunc).
static void bind_gpu_func_tensor(id<MTLComputeCommandEncoder> encoder, const matrix& t, NSUInteger block) {
    const NSUInteger base = 4 * block;
    setBufferOrBytes(encoder, t, base);
    uint32_t dims = t.dims;
    if (dims == 0) {
        size_m one = 1;
        [encoder setBytes:&one length:sizeof(size_m) atIndex:base + 1];
        [encoder setBytes:&one length:sizeof(size_m) atIndex:base + 2];
    } else {
        [encoder setBytes:t.shape() length:dims * sizeof(size_m) atIndex:base + 1];
        [encoder setBytes:t.strides() length:dims * sizeof(size_m) atIndex:base + 2];
    }
    [encoder setBytes:&dims length:sizeof(uint32_t) atIndex:base + 3];
}

matrix matrix::host_op(const std::vector<size_m>& shape, dtype type, const GpuFunc& kernel,
                       const std::vector<matrix>& inputs) {
    if (inputs.size() > 6) {
        throw std::invalid_argument("host_op: gpu_func '" + kernel.name + "' takes at most 6 inputs (4 buffer slots each, 31 in all)");
    }
    matrix output((uint32_t)shape.size(), type);
    memcpy(output.shape(), shape.data(), output.dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    auto cpu_fn = [name = kernel.name](matrix&, std::vector<matrix>&) {
        throw std::runtime_error("host_op: gpu_func '" + name + "' has no CPU path - evaluate it with eval_metal()");
    };
    // The inputs' kernels are already encoded on this thread's encoder, which runs dispatches in
    // order, so this one reads their results without a flush.
    auto gpu_fn = [kernel](matrix& out, std::vector<matrix>& ins) {
        id<MTLComputePipelineState> state = GlobalGPUManager.custom_state(kernel.name);
        id<MTLComputeCommandEncoder> encoder = GlobalGPUManager.getCommandEncoder();
        [encoder setComputePipelineState:state];
        bind_gpu_func_tensor(encoder, out, 0);
        for (size_t i = 0; i < ins.size(); ++i) {
            bind_gpu_func_tensor(encoder, ins[i], i + 1);
        }

        const DispatchGrid& g = kernel.grid;
        NSUInteger max_threads = state.maxTotalThreadsPerThreadgroup;
        NSUInteger tx = std::min<NSUInteger>(g.x, state.threadExecutionWidth);
        NSUInteger ty = std::min<NSUInteger>(g.y, std::max<NSUInteger>(1, max_threads / tx));
        NSUInteger tz = std::min<NSUInteger>(g.z, std::max<NSUInteger>(1, max_threads / (tx * ty)));
        [encoder dispatchThreads:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    };
    output.tape = new GeneratorPrimitive(cpu_fn, gpu_fn, inputs);
    return output;
}

matrix matrix::leaf_scalar(float value, dtype type) {
    matrix output = matrix::scalar(value, type);  // host memory, refcounted, no tape
    output.make_leaf();
    return output;
}

void matrix::mark_changed() {
    if (!tape) {
        throw std::runtime_error("matrix::mark_changed: no tape - make it a leaf (make_leaf()/leaf_scalar()) so the graph can track it");
    }
    tape->evaluated = false;
    tape->version = ++global_epoch;
}

void matrix::make_leaf() {
    this->eval();
    this->begin_refcount(); // Ensure the evaluated buffer is reference counted!
    this->releaseTape();    // Free the old tape (e.g. RepeatPrimitive) so it doesn't leak
    this->tape = new LeafPrimitive(*this);
}

matrix matrix::eye(uint m, dtype type ) {
    return matrix::eye(m, m, 0, type);
}


//    static matrix repeating(std::initializer_list<size_m> shapeI, const
//    matrix& pattern) {
//        #ifdef SAFE_MODE
//        if (shapeI.size() + dimsI != dims) {
//            std::cerr << "Dimensions Dont Add up, Pattern: " << dimsI << " +
//            Repeat:" << shapeI.size() << " != Total Dim" << dims << "\n";
//            throw std::invalid_argument("MatrixH: Repeating shape dimensions
//            mismatch.");
//        }
//        #endif
//        matrix output(pattern.dims + shapeI.size(), pattern.type);
//
//        memcpy(output.shape(), shapeI.begin(), shapeI.size() *
//        sizeof(size_m)); memcpy(output.shape() + shapeI.size(),
//        pattern.shape(), pattern.dims * sizeof(size_m)); output.calcStrides();
//        output.total_size = output.accumul(0, output.dims);
//        output.buffer = new uint8_t[output.total_size *
//        dtype_size(pattern.type)]; PatternFill(output.buffer, pattern.buffer,
//        pattern.total_size * dtype_size(pattern.type), output.accumul(0,
//        shapeI.size())); if (output.total_size > 10 || pattern.metalBuffer)
//            output.buildMetalBuffer();
//        return output;
//    }
//
//    static matrix repeatingGPU(std::initializer_list<size_m> shapeI, const
//    matrix& pattern) {
//        #ifdef SAFE_MODE
//        if (shapeI.size() + dimsI != dims) {
//            std::cerr << "Dimensions Dont Add up, Pattern: " << dimsI << " +
//            Repeat:" << shapeI.size() << " != Total Dim" << dims << "\n";
//            throw std::invalid_argument("Repeating shape dimensions
//            mismatch."); // FIXED
//        }
//        #endif
//        matrix output(pattern.dims + shapeI.size(), pattern.type);
//        matrix patternView(pattern.dims + shapeI.size(), pattern.type);
//
//        pattern.shareBuffer(patternView);
//        memcpy(patternView.shape(), shapeI.begin(), shapeI.size() *
//        sizeof(size_m)); memcpy(patternView.shape() + shapeI.size(),
//        pattern.shape(), pattern.dims * sizeof(size_m));
//        memset(patternView.strides(), 0, shapeI.size() * sizeof(size_m));
//        memcpy(patternView.strides() + shapeI.size(), pattern.strides(),
//        pattern.dims * sizeof(size_m)); patternView.total_size =
//        patternView.accumul(0, patternView.dims); patternView.metalBuffer =
//        pattern.metalBuffer; patternView.flags |= NON_CONTIGUOUS_FLAG;
//
//        memcpy(output.shape(), patternView.shape(), patternView.dims *
//        sizeof(size_m)); output.calcStrides(); output.total_size =
//        patternView.total_size; output.buffer = new uint8_t[output.total_size
//        * dtype_size(pattern.type)]; output.buildMetalBuffer();
//
//        copyGPUinplace(output, patternView, 0);
//        return output;
//    }
//
//    static matrix fromImage(std::string path_str =
//    std::string("/Users/adityadude/Documents/TUSHU.HEIC"), CFDictionaryRef*
//    meta_out = nullptr) {
//        #if !TARGET_OS_IPHONE
//        CFStringRef path = CFStringCreateWithCString(NULL, path_str.c_str(),
//        kCFStringEncodingUTF8); CFURLRef url =
//        CFURLCreateWithFileSystemPath(NULL, path, kCFURLPOSIXPathStyle,
//        false); CGImageSourceRef source; CGImageRef cgImage; for (int i = 0; i
//        < 3; i++) {
//            source = CGImageSourceCreateWithURL(url, NULL);
//            cgImage = CGImageSourceCreateImageAtIndex(source, 0, NULL);
//            if (cgImage) {break;}
//        }
//        CFRelease(url);
//        CFRelease(path);
//        #endif
//
//        #if TARGET_OS_IPHONE
//        UIImage *image = [UIImage imageNamed:@"IMG_1278"];
//        CGImageRef cgImage = image.CGImage;
//        #endif
//
//        if (meta_out && source)
//            *meta_out = CGImageSourceCopyPropertiesAtIndex(source, 0,
//            nullptr);
//
//        if (!cgImage) {
//            std::cerr << "Failed to create CGImage" << std::endl;
//        }
//        size_t Imgwidth = CGImageGetWidth(cgImage);
//        size_t Imgheight = CGImageGetHeight(cgImage);
//        CGBitmapInfo bitmapInfo = CGImageGetBitmapInfo(cgImage);
//        bool isFloat = (bitmapInfo & kCGBitmapFloatComponents) != 0;
//        if (isFloat) {
//            size_t bytesPerRow = 4 * sizeof(float) * Imgwidth;
//            float* data = static_cast<float*>(malloc(bytesPerRow *
//            Imgheight));
//
//            CGColorSpaceRef space =
//            CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
//            CGContextRef ctx = CGBitmapContextCreate(data, Imgwidth,
//            Imgheight, 32, bytesPerRow, space,
//                                                     kCGBitmapFloatComponents
//                                                     |
//                                                     kCGImageAlphaPremultipliedLast);
//            CGColorSpaceRelease(space);
//            CGContextDrawImage(ctx, CGRectMake(0, 0, Imgwidth, Imgheight),
//            cgImage); CGContextRelease(ctx); CGImageRelease(cgImage);
//
//            matrix result(3, dtype::Float);
//            result.buffer = data;
//            result.shape()[0] = Imgheight;
//            result.shape()[1] = Imgwidth;
//            result.shape()[2] = 4;
//            result.calcStrides();
//            result.total_size = Imgwidth * Imgheight * 4;
//            result.buildMetalBuffer();  // MTLPixelFormatRGBA32Float
//            return result;
//        }
//        std::cout << "Img of Width: " <<Imgwidth<<"and Height: " << Imgheight
//        << "Loaded \n"; size_t bytesPerRow = 4 * Imgwidth; void *data =
//        malloc(bytesPerRow * Imgheight); CGContextRef context =
//        CGBitmapContextCreate(data, Imgwidth, Imgheight, 8, bytesPerRow,
//                                                     CGImageGetColorSpace(cgImage),
//                                                     kCGImageAlphaPremultipliedLast
//                                                     |
//                                                     kCGBitmapByteOrder32Big);
//        CGContextDrawImage(context, CGRectMake(0, 0, Imgwidth, Imgheight),
//        cgImage); CGContextRelease(context); CGImageRelease(cgImage);
//
//        uint8_t* pixelData = static_cast<uint8_t*>(data);
//
//        matrix result(3, dtype::UInt8);
//        result.buffer = pixelData;
//        result.shape()[0] = Imgheight;
//        result.shape()[1] = Imgwidth;
//        result.shape()[2] = 4;
//        result.calcStrides();
//        result.total_size = Imgwidth * Imgheight * 4;
//        result.buildMetalBuffer();
//        return result;
//    }
matrix matrix::slice(R slice_range, int slice_axis) const{
    const_cast<matrix&>(*this).update_from_trace();
    uint32_t out_dims = slice_range.is_index ? dims - 1 : dims;
    
    matrix slicedMat = matrix(out_dims, type);
    const size_m *src_shape = this->shape();
    const size_m *src_strides = this->strides();
    size_m *dst_shape = slicedMat.shape();
    size_m *dst_strides = slicedMat.strides();
    
    size_t offsets = 0;
    
    size_t actual_start = slice_range.start < 0 ? src_shape[slice_axis] + slice_range.start : slice_range.start;
    size_t actual_end;
    if (slice_range.is_all()) {
        actual_end = src_shape[slice_axis];
    } else {
        actual_end = slice_range.end < 0 ? src_shape[slice_axis] + slice_range.end : slice_range.end;
    }
    std::vector<size_m> indices(2 * dims, 0);
    size_t dst_index = 0;
    for (int i = 0; i < dims; i++) {
        if (i == slice_axis) {
            indices[2*i]   = actual_start;
            indices[2*i+1] = actual_end;
            offsets += actual_start * src_strides[i];
            if (slice_range.is_index) {
                continue;  // squeeze: no dst write, axis dropped, dst_index does NOT advance
            }
            dst_shape[dst_index]   = (uint32_t)(actual_end - actual_start);
            dst_strides[dst_index] = src_strides[i];
            dst_index++;
        } else {
            indices[2*i]   = 0;
            indices[2*i+1] = src_shape[i];   // full range, not {0,0}
            dst_shape[dst_index]   = src_shape[i];
            dst_strides[dst_index] = src_strides[i];
            dst_index++;
        }
    }
    
    slicedMat.total_size = slicedMat.accumul(0, out_dims);
    slicedMat.flags |= NON_OWNERSHIP_FLAG;
    slicedMat.flags |= NON_CONTIGUOUS_FLAG;
    std::vector<size_m> unsqueze_mask = slice_range.is_index ? std::vector<size_m>{ (size_m)slice_axis } : std::vector<size_m>{};
    slicedMat.tape = new SlicePrimitive(*this, slicedMat.array_desc, indices, unsqueze_mask, slicedMat.total_size, offsets);
    
    return slicedMat;
}


matrix matrix::slice(array_descriptor slice_range, std::vector<size_m>& slice_indices, const std::vector<size_m>& unsqueeze_axis, size_t offset) const {
    const_cast<matrix&>(*this).update_from_trace();
    matrix slicedMat = matrix(dims, type);

    slicedMat.array_desc = slice_range;
    if (dims > SBO_MAX_DIMS) { slicedMat.array_desc.shared_arr_desc->refCount.fetch_add(1); }

    slicedMat.total_size = slicedMat.accumul(0, dims);
    slicedMat.flags |= NON_OWNERSHIP_FLAG;
    slicedMat.flags |= NON_CONTIGUOUS_FLAG;
    slicedMat.tape = new SlicePrimitive(*this, slicedMat.array_desc, slice_indices, unsqueeze_axis, slicedMat.total_size, offset);

    return slicedMat;
}


matrix matrix::slice(std::initializer_list<std::optional<std::pair<size_m, size_m>>> slice_range) const {
    const_cast<matrix&>(*this).update_from_trace();
    matrix slicedMat = matrix(dims, type);
    const size_m *src_shape = this->shape();
    const size_m *src_strides = this->strides();
    size_m *dst_shape = slicedMat.shape();
    size_m *dst_strides = slicedMat.strides();
    std::vector<size_m> indices(2 * dims, 0);
    size_t index = 0;
    size_t offsets = 0;
    for (auto i : slice_range) {
        if (i.has_value()) {
#ifdef SAFE_MODE
            if (i->second > src_shape[index]) {
                std::cerr << "matrix: index " << i->second << " excedes the shape "
                << src_shape[index] << "of axis " << index << "\n";
            }
            if (i->first > src_shape[index]) {
                std::cerr << "matrix: index " << i->second << " excedes the shape "
                << src_shape[index] << "of axis " << index << "\n";
            }
#endif
            indices[2 * index] = i->first;
            indices[2 * index + 1] = i->second;
            dst_shape[index] = (i->second - i->first);
            offsets += i->first * src_strides[index];
        } else {
            dst_shape[index] = src_shape[index];
            indices[2 * index + 1] = src_shape[index];
        }

        index++;
    }
    if (slice_range.size() < dims) {
        memcpy(dst_shape + slice_range.size(), src_shape + slice_range.size(),
               (dims - slice_range.size()) * sizeof(size_m));
    }
    memcpy(dst_strides, src_strides, dims * sizeof(size_m));
    slicedMat.total_size = slicedMat.accumul(0, dims);
    slicedMat.flags |= NON_OWNERSHIP_FLAG;
    slicedMat.flags |= NON_CONTIGUOUS_FLAG;
    slicedMat.tape = new SlicePrimitive(*this, slicedMat.array_desc, indices, {}, slicedMat.total_size, offsets);
    return slicedMat;
}

matrix matrix::slice(std::initializer_list<R> slice_range) const {
    const_cast<matrix&>(*this).update_from_trace();
    const size_m *src_shape = this->shape();
    const size_m *src_strides = this->strides();

    // 1. FAST FIRST PASS: Count dimensions after slicing
    size_t out_dims = dims;
    for (const auto& i : slice_range) {
        if (i.is_index) out_dims--;
    }

    matrix slicedMat(out_dims, type);
    size_m *dst_shape = slicedMat.shape();
    size_m *dst_strides = slicedMat.strides();

    std::vector<size_m> indices(2 * dims, 0);
    // Renamed to unsqueeze_mask: tracks dimensions that need to be restored during backprop
    std::vector<size_m> unsqueeze_mask(dims, 0);

    uint32_t src_axis = 0;
    uint32_t dst_axis = 0;
    size_t offsets = 0;

    for (const auto& i : slice_range) {
        size_t actual_start = (i.start < 0) ? (src_shape[src_axis] + i.start) : i.start;
        size_t actual_end;

        if (i.is_all()) {
            actual_end = src_shape[src_axis];
        } else if (i.is_index) {
            actual_end = actual_start + 1;
        } else {
            actual_end = (i.end < 0) ? (src_shape[src_axis] + i.end) : i.end;
        }

#ifdef SAFE_MODE
        if (!i.is_all()) {
            if (actual_end > src_shape[src_axis] || actual_start > src_shape[src_axis]) {
                std::cerr << "matrix: index out of bounds on axis " << src_axis
                          << ". Shape is " << src_shape[src_axis] << "\n";
            }
        }
#endif

        indices[2 * src_axis] = actual_start;
        indices[2 * src_axis + 1] = actual_end;
        offsets += actual_start * src_strides[src_axis];

        if (i.is_index) {
            // Mark axis to be unsqueezed when routing gradients back to the original shape
            unsqueeze_mask[src_axis] = 1;
        } else {
            dst_shape[dst_axis] = actual_end - actual_start;
            dst_strides[dst_axis] = src_strides[src_axis];
            dst_axis++;
        }
        src_axis++;
    }

    // Fill trailing dimensions natively
    while (src_axis < dims) {
        indices[2 * src_axis] = 0;
        indices[2 * src_axis + 1] = src_shape[src_axis];
        
        dst_shape[dst_axis] = src_shape[src_axis];
        dst_strides[dst_axis] = src_strides[src_axis];
        
        src_axis++;
        dst_axis++;
    }

    slicedMat.total_size = slicedMat.accumul(0, out_dims);
    slicedMat.flags |= NON_OWNERSHIP_FLAG;
    slicedMat.flags |= NON_CONTIGUOUS_FLAG;
    
    // Pass the unsqueeze_mask to the autograd tape
    slicedMat.tape = new SlicePrimitive(*this, slicedMat.array_desc, indices, unsqueeze_mask, slicedMat.total_size, offsets);

    return slicedMat;
}

matrix matrix::slice_assign(R slice_range, int slice_axis, const matrix& rhs) {
    update_from_trace();
    matrix outMat = matrix(dims, type);
    memcpy(outMat.shape(), this->shape(), dims * sizeof(size_m));
    memcpy(outMat.strides(), this->strides(), dims * sizeof(size_m));
    outMat.total_size = this->total_size;

    matrix virtual_slice = this->slice(slice_range, slice_axis);
    SlicePrimitive* sp = static_cast<SlicePrimitive*>(virtual_slice.tape);
    outMat.tape = new SliceAssignPrimitive(*this, rhs, virtual_slice.array_desc, sp->slice_indices, virtual_slice.total_size, sp->offset);
    
    return outMat;
}

matrix matrix::slice_assign(array_descriptor slice_range, std::vector<size_m>& slice_indices, size_t offset, const matrix& rhs) {
    update_from_trace();
    matrix outMat = matrix(dims, type);
    memcpy(outMat.shape(), this->shape(), dims * sizeof(size_m));
    memcpy(outMat.strides(), this->strides(), dims * sizeof(size_m));
    outMat.total_size = this->total_size;

    matrix virtual_slice = this->slice(slice_range, slice_indices, {},  offset);
    SlicePrimitive* sp = static_cast<SlicePrimitive*>(virtual_slice.tape);
    outMat.tape = new SliceAssignPrimitive(*this, rhs, virtual_slice.array_desc, sp->slice_indices, virtual_slice.total_size, sp->offset);
    
    return outMat;
}

matrix matrix::slice_assign(std::initializer_list<std::optional<std::pair<size_m, size_m>>> slice_range, const matrix& rhs) {
    update_from_trace();
    matrix outMat = matrix(dims, type);
    memcpy(outMat.shape(), this->shape(), dims * sizeof(size_m));
    memcpy(outMat.strides(), this->strides(), dims * sizeof(size_m));
    outMat.total_size = this->total_size;

    matrix virtual_slice = this->slice(slice_range);
    SlicePrimitive* sp = static_cast<SlicePrimitive*>(virtual_slice.tape);
    outMat.tape = new SliceAssignPrimitive(*this, rhs, virtual_slice.array_desc, sp->slice_indices, virtual_slice.total_size, sp->offset);
    
    return outMat;
}

matrix matrix::slice_assign(std::initializer_list<R> slice_range, const matrix& rhs) {
    update_from_trace();
    matrix outMat = matrix(dims, type);
    memcpy(outMat.shape(), this->shape(), dims * sizeof(size_m));
    memcpy(outMat.strides(), this->strides(), dims * sizeof(size_m));
    outMat.total_size = this->total_size;

    matrix virtual_slice = this->slice(slice_range);
    SlicePrimitive* sp = static_cast<SlicePrimitive*>(virtual_slice.tape);
    outMat.tape = new SliceAssignPrimitive(*this, rhs, virtual_slice.array_desc, sp->slice_indices, virtual_slice.total_size, sp->offset);
    
    return outMat;
}
// fronted
matrix matrix::pad(int left, int right, int axis, const matrix& val) const {
    axis < 0 ? axis += dims : axis;
    matrix output(dims, type);
    memcpy(output.shape(), shape(), dims*sizeof(size_m));
    output.shape()[axis] += left + right;
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    std::vector<size_m> padding_range(2 * dims, 0);
    for (int i = 0; i < dims; ++i) {
        if (i == axis) {
            padding_range[2 * i] = left;
            padding_range[2 * i + 1] = left + shape()[i];
        } else {
            padding_range[2 * i] = 0;
            padding_range[2 * i + 1] = shape()[i];
        }
    }
    output.tape = new PaddingPrimitive(*this, val, left * strides()[axis], padding_range, std::vector<size_m>(output.shape(), output.shape() + dims));
    return output;
}

matrix matrix::pad(std::initializer_list<std::pair<size_m, size_m>> padding_range, const matrix& value) const {
    matrix padded_mat(dims, type);
    const size_m *src_shape = this->shape();
    const size_m *src_strides = this->strides();
    size_m *dst_shape = padded_mat.shape();
    size_m *dst_strides = padded_mat.strides();
    
    for (int i = 0; i < padding_range.size(); i++) {
        dst_shape[i] = src_shape[i] + (padding_range.begin() + i)->first + (padding_range.begin() + i)->second;
    }
    memcpy(dst_shape + padding_range.size(), src_shape + padding_range.size(), (dims - padding_range.size()) * sizeof(size_m));
    padded_mat.calcStrides();
    size_t offset = 0;
    for (int i = 0; i < padding_range.size(); i++) {
        offset += (padding_range.begin() + i)->first * src_strides[i];
    }
    padded_mat.total_size = padded_mat.accumul(0, dims);
    
    std::vector<size_m> pad_flat(dims * 2, 0);
    for (int i = 0; i < dims; i++ ) {
        if (i < padding_range.size()) {
            pad_flat[2 * i] = (padding_range.begin() + i)->first;
            pad_flat[2 * i + 1] = (padding_range.begin() + i)->first + src_shape[i];
        } else {
            pad_flat[2 * i] = 0;
            pad_flat[2 * i + 1] = src_shape[i];
        }
    }
    padded_mat.tape = new PaddingPrimitive(*this, value, offset, pad_flat, std::vector<size_m>(dst_shape, dst_shape + dims));
    return padded_mat;
}

matrix matrix::pad(const std::vector<size_m>& padding_range, const matrix& value) const {
    if (padding_range.size() != dims*2) {
        throw std::runtime_error("Matrix: This padding overload takes padding along all axis");
    }
    matrix padded_mat(dims, type);
    const size_m *src_shape = this->shape();
    const size_m *src_strides = this->strides();
    size_m *dst_shape = padded_mat.shape();
    
    for (int i = 0; i < dims; i++) {
        dst_shape[i] = src_shape[i] + padding_range[2 * i] + padding_range[2 * i + 1];
    }
    padded_mat.calcStrides();
    size_t offset = 0;
    for (int i = 0; i < dims; i++) {
        offset += padding_range[2 * i] * src_strides[i];
    }
    padded_mat.total_size = padded_mat.accumul(0, dims);
    
    std::vector<size_m> pad_flat(dims * 2, 0);
    for (int i = 0; i < dims; ++i) {
        pad_flat[2 * i] = padding_range[2 * i];
        pad_flat[2 * i + 1] = padding_range[2 * i] + src_shape[i];
    }
    padded_mat.tape = new PaddingPrimitive(*this, value, offset, pad_flat, std::vector<size_m>(dst_shape, dst_shape + dims));
    
    return padded_mat;
}

matrix matrix::pad_range_normalised(const std::vector<size_m>& padding_range, const size_m* target_shape, const matrix& value) const {
    if (padding_range.size() != dims*2) {
        throw std::runtime_error("Matrix: This padding overload takes padding along all axis");
    }
    if (!target_shape) {
        throw std::runtime_error("Matrix: target_shape must be provided for pad_range_normalised.");
    }
    
    matrix padded_mat(dims, type);
    const size_m *src_strides = this->strides();
    size_m *dst_shape = padded_mat.shape();
    
    memcpy(dst_shape, target_shape, dims * sizeof(size_m));
    padded_mat.calcStrides();
    
    size_t offset = 0;
    for (int i = 0; i < dims; i++) {
        offset += padding_range[2 * i] * src_strides[i];
    }
    padded_mat.total_size = padded_mat.accumul(0, dims);
    padded_mat.tape = new PaddingPrimitive(*this, value, offset, padding_range, std::vector<size_m>(dst_shape, dst_shape + dims));
    
    return padded_mat;
}


void matrix::pad_backend(std::vector<size_m>& padding_range, matrix& padded_mat, const matrix& value, ExecutionDevice exec_device) {
    update_from_trace();
    const size_m *src_shape = this->shape();
    const size_m *src_strides = this->strides();
    size_m *dst_shape = padded_mat.shape();
    size_m *dst_strides = padded_mat.strides();
    
    PaddingPrimitive* prim = (PaddingPrimitive*)padded_mat.tape;

    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = padded_mat.total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    if (exec_device == ExecutionDevice::CPU) {
        // Same as the Padding.metal kernels: an output coordinate outside [limits[2d], limits[2d+1])
        // on any axis d gets `value` (already this dtype: PaddingPrimitive converts it), otherwise the
        // source element at sum(coord[d] * src_strides[d]) - offset. Padding only moves elements, so
        // it runs on their size, a row (the last axis) at a time: a row padded on an outer axis is all
        // fill, any other row is fill, the source run (one memcpy when it's contiguous), fill.
        const size_m* limits = prim->padding_range.data();
        const size_t offset = prim->offset;
        const uint32_t cdims = padded_mat.dims;
        dispatch_size(padded_mat.type, padded_mat.buffer, [&](auto* dst) {
            using T = std::remove_pointer_t<decltype(dst)>;
            const T* src = (const T*)this->buffer;
            const T fill = *(const T*)value.buffer;
            if (cdims == 0) { dst[0] = src[0]; return; }

            const uint32_t last = cdims - 1;
            const size_m n = dst_shape[last];
            if (n == 0) return;
            const size_m lo = std::min(limits[2 * last], n), hi = std::max(lo, std::min(limits[2 * last + 1], n));
            const size_t sx = src_strides[last], dx = dst_strides[last];
            const bool run_contiguous = sx == 1 && dx == 1;
            const size_t rows = padded_mat.total_size / n;

            size_m coord[MAX_TENSOR_DIMS] = {};
            size_t src_row = 0, dst_row = 0;
            for (size_t r = 0; r < rows; r++) {
                bool padded_row = false;
                for (uint32_t d = 0; d < last; d++) {
                    if (coord[d] < limits[2 * d] || coord[d] >= limits[2 * d + 1]) { padded_row = true; break; }
                }
                T* out = dst + dst_row;
                if (padded_row) {
                    for (size_m x = 0; x < n; x++) out[x * dx] = fill;
                } else {
                    for (size_m x = 0; x < lo; x++) out[x * dx] = fill;
                    const T* in = src + (src_row + lo * sx - offset);
                    if (run_contiguous) {
                        memcpy(out + lo, in, (hi - lo) * sizeof(T));
                    } else {
                        for (size_m x = lo; x < hi; x++) out[x * dx] = in[(x - lo) * sx];
                    }
                    for (size_m x = hi; x < n; x++) out[x * dx] = fill;
                }
                for (int d = (int)last - 1; d >= 0; d--) {
                    if (++coord[d] < dst_shape[d]) { src_row += src_strides[d]; dst_row += dst_strides[d]; break; }
                    coord[d] = 0;
                    src_row -= (size_t)(dst_shape[d] - 1) * src_strides[d];
                    dst_row -= (size_t)(dst_shape[d] - 1) * dst_strides[d];
                }
            }
        });
        return;
    }

    size_t elem_size = dtype_size(padded_mat.type);
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();

    uint8_t typeCode = static_cast<int>(padded_mat.type);
    
    uint32_t cdims = padded_mat.dims;
    
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    auto _dispatchExecutionSize = MTLSizeMake(padded_mat.total_size, 1, 1);
    setBufferOrBytes(commandEncoder, padded_mat, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    [commandEncoder setBytes:dst_strides length:cdims * sizeof(size_m) atIndex:2];
    [commandEncoder setBytes:src_strides length:cdims * sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:prim->padding_range.data() length: 2 * cdims * sizeof(size_m) atIndex:4];
    
    [commandEncoder setBytes:&(prim->offset) length:sizeof(int) atIndex:5];
    // A buffer, not setBytes: the fill can be this pass's own GPU output (PaddingPrimitive's astype),
    // which setBytes would read from host memory before the GPU has written it.
    setBufferOrBytes(commandEncoder, value, 6);
    id<MTLComputePipelineState> pipeline = nil;
    if (cdims == 1) {
        if (!GlobalGPUManager.PaddingInit[typeCode][0]) {
            GlobalGPUManager.initPadding(typeCode, 0);
        }
        pipeline = GlobalGPUManager.Padding_ComputeState[typeCode][0];
        [commandEncoder setComputePipelineState:pipeline];
    } else if (cdims == 2) {
        if (!GlobalGPUManager.PaddingInit[typeCode][1]) {
            GlobalGPUManager.initPadding(typeCode, 1);
        }
        pipeline = GlobalGPUManager.Padding_ComputeState[typeCode][1];
        [commandEncoder setComputePipelineState:pipeline];
        _dispatchExecutionSize = MTLSizeMake(dst_shape[1], dst_shape[0], 1);

    } else if (cdims == 3) {
        if (!GlobalGPUManager.PaddingInit[typeCode][2]) {
            GlobalGPUManager.initPadding(typeCode, 2);
        }
        pipeline = GlobalGPUManager.Padding_ComputeState[typeCode][2];
        [commandEncoder setComputePipelineState:pipeline];
        _dispatchExecutionSize = MTLSizeMake(dst_shape[2], dst_shape[1], dst_shape[0]);
        
    } else {
        if (!GlobalGPUManager.PaddingInit[typeCode][3]) {
            GlobalGPUManager.initPadding(typeCode, 3);
        }
        size_m acc = 1;
        for (int i = 0; i < cdims - 2; i++) {
            acc *= dst_shape[i];
        }
        _dispatchExecutionSize = MTLSizeMake(dst_shape[cdims - 1], dst_shape[cdims - 2], acc);
        [commandEncoder setBytes:dst_shape length:cdims * sizeof(size_m) atIndex:7];
        [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:8];
        pipeline = GlobalGPUManager.Padding_ComputeState[typeCode][3];
        [commandEncoder setComputePipelineState:pipeline];
    }
    
    [commandEncoder dispatchThreads:_dispatchExecutionSize
              threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    
}


matrix matrix::broadcast_to(const size_m *target_shape, int target_dims) const {
    throw std::runtime_error("matrix: depreceated function use broadcast_toV2");
    if (target_dims < dims)
        throw std::runtime_error("matrix: Cannot broadcast to fewer dimensions.");
    
    matrix view(target_dims, type);
    view.tape = tape;
    if (view.tape) view.tape->primitive_refCount.fetch_add(1, std::memory_order_relaxed);
    view.flags = flags | NON_OWNERSHIP_FLAG | NON_CONTIGUOUS_FLAG;
    view.buffer = buffer;
    view.metalBuffer = metalBuffer;
    
    // Safely share the data
    if (refCount) {
        view.refCount = refCount;
        view.refCount->fetch_add(1, std::memory_order_relaxed);
    } else if (!(flags & NON_OWNERSHIP_FLAG)) {
        const_cast<matrix *>(this)->refCount = new BufferCount(2, buffer);
        view.refCount = this->refCount;
    }
    
    if (view.dims > SBO_MAX_DIMS) {
        view.array_desc.shared_arr_desc = SharedArrayDescriptor::create(view.dims);
    }
    
    // ==========================================
    // THE BROADCASTING LOGIC (Right-to-Left)
    // ==========================================
    int src_d = dims - 1;
    view.total_size = 1;
    
    for (int dst_d = target_dims - 1; dst_d >= 0; --dst_d) {
        size_m dst_size = target_shape[dst_d];
        view.shape()[dst_d] = dst_size;
        view.total_size *= dst_size;
        
        if (src_d >= 0) {
            size_m src_size = shape()[src_d];
            if (src_size == dst_size) {
                // Dimension matches perfectly, copy the stride
                view.strides()[dst_d] = strides()[src_d];
            } else if (src_size == 1) {
                // Source dimension is 1, stretch it by setting stride to 0!
                view.strides()[dst_d] = 0;
            } else {
                throw std::runtime_error("MatrixH: Shapes are not broadcastable.");
            }
        } else {
            // We ran out of source dimensions (e.g. promoting [4] to [10, 4])
            // Pretend the missing dimension was a 1, so set stride to 0!
            view.strides()[dst_d] = 0;
        }
        src_d--;
    }
    
    return view;
}

std::pair<matrix, matrix> matrix::meshgrid(const matrix& x, const matrix& y, bool sparse) {
    int num = 2;
    
    size_m out_shape[num * x.dims];
//    out_shape = [Y.shape | X.shape]
    
    memcpy(out_shape, y.shape(), y.dims * sizeof(size_m));
    memcpy(out_shape + y.dims, x.shape(), x.dims * sizeof(size_m));
    
    matrix X = x.broadcast_toV2(out_shape, num * x.dims);
    uint32_t axii[x.dims];
    for (uint32_t i = 0; i < x.dims; i++) {
        axii[i] = i + y.dims;
    }
    matrix Y_unsq = y.unsqueeze(axii, x.dims);
    if (sparse) return {x, Y_unsq};
    
    matrix Y = Y_unsq.broadcast_toV2(out_shape, num * x.dims);
    return {X, Y};
}

std::tuple<matrix, matrix, matrix> matrix::meshgrid(const matrix& x, const matrix& y, const matrix& z, bool sparse) {
    int total_dims = x.dims + y.dims + z.dims;
    
    size_m out_shape[total_dims];
    memcpy(out_shape, z.shape(), z.dims * sizeof(size_m));
    memcpy(out_shape + z.dims, y.shape(), y.dims * sizeof(size_m));
    memcpy(out_shape + z.dims + y.dims, x.shape(), x.dims * sizeof(size_m));
    // out_shape = [Z.shape | Y.shape | X.shape]

    
    // careful: unsqueeze axes are in the NEW tensor's index space
    // Y starts as (m,), we want (m, 1) so axis = y.dims = 1
    uint32_t y_axes[x.dims];
    for (uint32_t i = 0; i < x.dims; i++)
        y_axes[i] = y.dims + i;          // (m,) → (m, 1)
    matrix Y_unsq = y.unsqueeze(y_axes, x.dims);

    // Z: append y.dims + x.dims axes
    uint32_t z_axes[y.dims + x.dims];
    for (uint32_t i = 0; i < y.dims + x.dims; i++)
        z_axes[i] = z.dims + i;          // (p,) → (p, 1, 1)
    matrix Z_unsq = z.unsqueeze(z_axes, y.dims + x.dims);

    if (sparse) return {x, Y_unsq, Z_unsq};

    matrix X_out = x.broadcast_toV2(out_shape, total_dims);
    matrix Y_out = Y_unsq.broadcast_toV2(out_shape, total_dims);
    matrix Z_out = Z_unsq.broadcast_toV2(out_shape, total_dims);
    return {X_out, Y_out, Z_out};
}

matrix matrix::operator[](AxisRange range) {
    return slice({range});
}
matrix matrix::operator[](AxisRange range1, AxisRange range2) {
    return slice({range1, range2});
}
matrix matrix::operator[](AxisRange range1, AxisRange range2, AxisRange range3) {
    return slice({range1, range2, range3});
}
matrix matrix::operator[](const matrix& idx, int axis) {
    if (axis < 0)
        axis += this->dims;
    matrix output = this->take(idx, axis);
    TakePrimitive* prim = static_cast<TakePrimitive*>(output.tape);
    prim->scatter_handle = this;
    return output;
}

matrix& matrix::operator+=(const matrix& other) & {
    *this = *this + other;
    return *this;
}

matrix& matrix::operator-=(const matrix& other) & {
    *this = *this - other;
    return *this;
}

matrix& matrix::operator*=(const matrix& other) & {
    *this = *this * other;
    return *this;
}

matrix& matrix::operator/=(const matrix& other) & {
    *this = *this / other;
    return *this;
}

void matrix::operator+=(const matrix& other) && {
    if (this->tape && typeid(*this->tape) == typeid(TakePrimitive)) {
        TakePrimitive* prim = static_cast<TakePrimitive*>(this->tape);
        if (!prim->scatter_handle) return;
        *prim->scatter_handle = matrix::scatter(prim->source, prim->indices, other, prim->axis, ScatterMode::ADD);
        return;
    }

    return;
}

void matrix::operator-=(const matrix& other) && {
    if (this->tape && typeid(*this->tape) == typeid(TakePrimitive)) {
        TakePrimitive* prim = static_cast<TakePrimitive*>(this->tape);
        if (!prim->scatter_handle) return;
        *prim->scatter_handle = matrix::scatter(prim->source, prim->indices, -1 * other, prim->axis, ScatterMode::ADD);
        return;
    }

    return;
}

void matrix::operator*=(const matrix& other) && {
    if (this->tape && typeid(*this->tape) == typeid(TakePrimitive)) {
        TakePrimitive* prim = static_cast<TakePrimitive*>(this->tape);
        if (!prim->scatter_handle) return;
        *prim->scatter_handle = matrix::scatter(prim->source, prim->indices, other, prim->axis, ScatterMode::PROD);
        return;
    }

    return;
}


// copy assignment on temporaries
void matrix::operator=(const matrix& other) && {
    if (this->tape && typeid(*this->tape) == typeid(TakePrimitive)) {
        TakePrimitive* prim = static_cast<TakePrimitive*>(this->tape);
        if (!prim->scatter_handle) return;
        *prim->scatter_handle = matrix::scatter(prim->source, prim->indices, other, prim->axis, ScatterMode::SET);
        return;
    }
    
    //legacy path for slice we do inplace modifications to call the operator= for &
    *this = other;

    return;
}


//matrix matrix::operator[](int i, int j) const {
//#ifdef SAFE_MODE
//    if (i < 0) {
//        i = shape[0] + i;
//    }
//    if (i >= shape[0]) {
//        throw std::invalid_argument("Index Out Of range");
//    }
//    
//    if (j < 0) {
//        j = shape[1] + j;
//    }
//    if (j >= shape[1]) {
//        throw std::invalid_argument("Index Out Of range");
//    }
//#endif
//    matrix slicedMat(dims - 2, type);
//    const size_m *curr_stride = strides();
//    
//    slicedMat.buffer =
//    (uint8_t *)buffer +
//    (curr_stride[0] * i + curr_stride[1] * j) * dtype_size(type);
//    
//    int sub_dims = dims - 2;
//    if (sub_dims == 1) {
//        // Highly optimized fast-path for 3D tensors returning a 1D pixel natively
//        slicedMat.strides()[0] = curr_stride[2];
//        slicedMat.shape()[0] = shape()[2];
//        slicedMat.total_size = shape()[2];
//    } else {
//        memcpy(slicedMat.strides(), curr_stride + 2, sub_dims * sizeof(size_m));
//        memcpy(slicedMat.shape(), shape() + 2, sub_dims * sizeof(size_m));
//        slicedMat.total_size = accumul(2, dims);
//    }
//    
//    if (slicedMat.total_size > 10) {
//        slicedMat.buildMetalBuffer();
//    }
//    slicedMat.flags |= NON_OWNERSHIP_FLAG;
//    return slicedMat;
//}

void matrix::CopyToTexture(id<MTLTexture> texture, Execution exec) {
#ifdef SAFE_MODE
    if (dims < 2) {
        throw std::runtime_error(
                                 "Matrix must be at least 2D to blit to a texture.");
    }
#endif
    *this = this->astype(dtype::UInt8);
    eval();
    // The blit below reads from metalBuffer, and blit encoders have no setBytes fallback.
    // A matrix evaluated on the CPU (eval_cpu(), at(), or eval() on <= 10 elements) has
    // memory but no wrapper, since the CPU path never builds one, so build it here. Same
    // rule as the blit copy path in matrix.h. See .agents/MemoryManagement.md, section 6.2.
    if (!metalBuffer && buffer) buildMetalBuffer();
    NSUInteger width = (NSUInteger)shape()[1];
    NSUInteger height = (NSUInteger)shape()[0];
    MTLRegion region = MTLRegionMake2D(0, 0, width, height);
    
    NSUInteger bytesPerRow = strides()[0] * dtype_size(type);
    // 0 unless buffer points into the MTLBuffer (a view, or a copy of one)
    size_t source_offset = (uint8_t *)buffer - (uint8_t *)metalBuffer.contents;
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    GlobalGPUManager.endCommandEncoding();
    id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer blitCommandEncoder];
    
    [blitEncoder copyFromBuffer:metalBuffer
                   sourceOffset:source_offset
              sourceBytesPerRow:bytesPerRow
            sourceBytesPerImage:bytesPerRow * height
                     sourceSize:region.size
                      toTexture:texture
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:region.origin];
    [blitEncoder endEncoding];
    if (exec == Execution::EncodeAndExecute) {
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        GlobalGPUManager.setCommandBuffer(nil);
    }
}

id<MTLTexture> matrix::ToMTLTexture(Execution exec) {
    id<MTLTexture> resultTexture;
    MTLTextureDescriptor *drawableDesc = [MTLTextureDescriptor
                                          texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB
                                          width:(NSUInteger)shape()[1]
                                          height:(NSUInteger)shape()[0]
                                          mipmapped:NO];
    drawableDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    // Use shared storage so the CPU can read the texture data.
    drawableDesc.storageMode = MTLStorageModeShared;
    
    resultTexture = [GlobalGPUManager.metalDevice newTextureWithDescriptor:drawableDesc];
    
    CopyToTexture(resultTexture, exec);
    return resultTexture;
}

void matrix::save_as_image(std::string path, ImgType img_type) {
    int width = shape()[1];
    int height = shape()[0];
    int channels = shape()[2]; // 3 = RGB, 4 = RGBA
    uint8_t *src = reinterpret_cast<uint8_t *>(buffer);
    
    CFStringRef pathStr = CFStringCreateWithCString(
                                                    kCFAllocatorDefault, path.c_str(), kCFStringEncodingUTF8);
    CFURLRef url = CFURLCreateWithFileSystemPath(kCFAllocatorDefault, pathStr,
                                                 kCFURLPOSIXPathStyle, false);
    CFRelease(pathStr);
    
    CFStringRef uti;
    switch (img_type) {
        case ImgType::PNG:
            uti = kUTTypePNG;
            break;
        case ImgType::JPG:
            uti = kUTTypeJPEG;
            break;
        case ImgType::EXR:
            uti = CFSTR("com.ilm.openexr-image");
            break;
    }
    
    CGColorSpaceRef colorSpace = (channels == 1) ? CGColorSpaceCreateDeviceGray()
    : CGColorSpaceCreateDeviceRGB();
    
    if (!colorSpace) {
        fprintf(stderr, "Failed to create color space!\n");
        CFRelease(url);
        return;
    }
    
    // EXR: upcaste uint8 → float16, write as HDR
    // PNG/JPG: use uint8 directly
    void *bufPtr;
    CGBitmapInfo bitmapInfo;
    size_t bitsPerComponent;
    size_t bytesPerRow;
    std::vector<uint16_t> half_buf; // owns EXR conversion buffer
    
    if (img_type == ImgType::EXR) {
        CGColorSpaceRelease(colorSpace);
        colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceLinearSRGB);
        
        size_t n = (size_t)width * height * channels;
        half_buf.resize(n);
        
        // uint8 [0,255] → float [0,1] → float16
        for (size_t i = 0; i < n; i++) {
            half_buf[i] = (__fp16)((float)src[i] / 255.0f);
            // stored into uint16_t via memcpy to avoid type-punning UB:
            __fp16 h = (__fp16)((float)src[i] / 255.0f);
            memcpy(&half_buf[i], &h, sizeof(uint16_t));
        }
        bufPtr = half_buf.data();
        bitsPerComponent = 16;
        bytesPerRow = (size_t)width * channels * sizeof(uint16_t);
        bitmapInfo =
        kCGBitmapByteOrder16Host | kCGBitmapFloatComponents |
        (channels == 4 ? kCGImageAlphaPremultipliedLast : kCGImageAlphaNone);
    } else {
        bufPtr = src;
        bitsPerComponent = 8;
        bytesPerRow = (size_t)width * channels;
        bitmapInfo =
        (channels == 4 ? kCGImageAlphaPremultipliedLast : kCGImageAlphaNone);
    }
    
    CGContextRef context =
    CGBitmapContextCreate(bufPtr, width, height, bitsPerComponent,
                          bytesPerRow, colorSpace, bitmapInfo);
    if (!context) {
        fprintf(stderr, "Failed to create bitmap context!\n");
        CGColorSpaceRelease(colorSpace);
        CFRelease(url);
        return;
    }
    
    CGImageRef image = CGBitmapContextCreateImage(context);
    CGContextRelease(context);
    CGColorSpaceRelease(colorSpace);
    
    if (!image) {
        fprintf(stderr, "Failed to create CGImage!\n");
        CFRelease(url);
        return;
    }
    
    CGImageDestinationRef dest =
    CGImageDestinationCreateWithURL(url, uti, 1, NULL);
    CFRelease(url);
    
    if (!dest) {
        fprintf(stderr, "Failed to create image destination!\n");
        CGImageRelease(image);
        return;
    }
    
    CGImageDestinationAddImage(dest, image, NULL);
    if (!CGImageDestinationFinalize(dest))
        fprintf(stderr, "Failed to write: %s\n", path.c_str());
    
    CGImageRelease(image);
    CFRelease(dest);
}

// ---------------------------------------------------------------------------
// save_as_npz
//
// An .npz is just a ZIP archive whose entries are .npy files. We only need
// the STORED (uncompressed) ZIP method, so no zlib/deflate dependency is
// required - just three pieces:
//   1. npy_header(matrix)       -> the ASCII ".npy" header for one array
//   2. crc32(data, len)         -> checksum ZIP needs per entry
//   3. the ZIP container itself -> local file headers + central directory + EOCD
//
// No ZIP64: each entry must be < 4 GiB, the whole file < 4 GiB, and there can be at
// most 65535 entries. save_as_npz() checks all three up front and throws std::runtime_error.
// ---------------------------------------------------------------------------

// Maps our dtype enum to a numpy "descr" string, e.g. dtype::Float -> "<f4".
// '<' = little-endian, 'f'/'i'/'u' = float/signed/unsigned, digit = byte width.
// Single-byte types conventionally use '|' (byte order is meaningless for 1 byte).
static std::string npy_descr_for_dtype(dtype type) {
    std::string desc;
    switch (type) {
        case dtype::Float:
            desc = "<f4";
            break;
        case dtype::Float16:
            desc = "<f2";
            break;
        case dtype::Int32:
            desc = "<i4";
            break;
        case dtype::UInt32:
            desc = "<u4";
            break;
        case dtype::Int16:
            desc = "<i2";
            break;
        case dtype::UInt16:
            desc = "<u2";
            break;
        case dtype::UInt8:
            desc = "|u1";
            break;
        case dtype::Bool:
            desc = "|b1";
            break;
        case dtype::Int8:
            desc = "|i1";
            break;
        case dtype::Int64:
            desc = "<i8";
            break;
        case dtype::UInt64:
            desc = "<u8";
            break;
        case dtype::Complex64:
            desc = "<c8";
            break;
        default:   // BFloat16: numpy has no bfloat16 dtype
            throw std::runtime_error("npy_descr_for_dtype: not implemented");
            break;
    }
    return desc;
}

// Builds the Python-tuple shape string numpy expects, e.g. {5} -> "(5,)"  (note
// the trailing comma required for 1-tuples), {3,4} -> "(3, 4)", {} -> "()".
static std::string npy_shape_tuple_string(const size_m* shape, uint32_t dims) {
    std::string output;
    output += "(";
    for (int i = 0; i < dims; i++) {
        output += std::to_string(shape[i]);;
        if (dims == 1 || i + 1 < dims) output += ",";
    }
    output += ")";
    return output;
}

// Builds one full .npy file (header + raw data) for a single, already-contiguous
// matrix. Layout:
//   bytes 0-5   magic "\x93NUMPY"
//   byte  6     major version (1)
//   byte  7     minor version (0)
//   bytes 8-9   uint16 LE: length of the header string that follows
//   header      ASCII dict "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }"
//               padded with spaces + a trailing '\n' so that
//               (10 + header.size()) is a multiple of 64 (npy alignment rule)
//   data        raw bytes, exactly matrix.total_size * dtype_size(matrix.type)
static std::vector<uint8_t> build_npy_blob(const matrix& mat) {
    std::string shape = npy_shape_tuple_string(mat.shape(), mat.dims);
    std::string type_desc = npy_descr_for_dtype(mat.type);
    std::string header = "{'descr': '" + type_desc + "', 'fortran_order': False, 'shape': " + shape + ", }";

    // Pad with spaces + a trailing '\n' so (10 + header.size()) % 64 == 0.
    size_t unpadded_total = 10 + header.size() + 1;
    size_t pad = (64 - (unpadded_total % 64)) % 64;
    header.append(pad, ' ');
    header.push_back('\n');

    std::vector<uint8_t> bytes;
    static const uint8_t magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    append_buf<uint8_t>(magic, 6, bytes);
    append_raw<uint8_t>(1, bytes);  // major version
    append_raw<uint8_t>(0, bytes);  // minor version
    append_raw<uint16_t>((uint16_t)header.size(), bytes);
    append_buf<char>(header.data(), header.size(), bytes);

    // `mat.buffer` is only valid here once the matrix is evaluated AND
    // contiguous - see the caller in save_as_npz for how that's guaranteed.
    size_t data_bytes = (size_t)mat.total_size * dtype_size(mat.type);
    append_buf<uint8_t>(reinterpret_cast<const uint8_t*>(mat.buffer), data_bytes, bytes);
    return bytes;
}

// Standard ZIP CRC-32 (polynomial 0xEDB88320), needed per-entry in both the
// local file header and the central directory record.
static uint32_t crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; bit++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

void matrix::save_as_npz(std::vector<matrix> input, std::string file_path) {
    // 1) Get every matrix into a materialized, contiguous buffer before we can
    //    read raw bytes out of it:
    //      - mat.eval() forces any pending lazy graph (tape) to run so
    //        mat.buffer is actually populated.
    //      - a matrix can still be a *view* after eval (e.g. from slicing or
    //        transpose) with non-default strides - check mat.flags &
    //        NON_CONTIGUOUS_FLAG (Mods/Utils.h) and if set, make a packed copy
    //        with mat.astype(mat.type, /*make_contig=*/true), then eval() the
    //        result too (astype() builds a lazy AsTypePrimitive node, it does
    //        not run immediately - same as any other frontend op).
    //
    // 2) For each prepared matrix, build_npy_blob(mat) and remember it under
    //    the name "arr_<i>.npy" (numpy's default naming from np.savez).
    //
    // 3) Write the ZIP container to file_path:
    //      for each named blob, in order:
    //        - remember the current file offset (needed by its central
    //          directory record)
    //        - write a Local File Header, then the raw blob bytes
    //      after all entries:
    //        - write one Central Directory record per entry
    //        - write a single End Of Central Directory (EOCD) record
    //
    //    ZIP Local File Header (30 bytes + filename):
    //      u32 signature       0x04034b50
    //      u16 version needed  20
    //      u16 flags           0
    //      u16 method          0        (STORED = no compression)
    //      u16 mod time        0
    //      u16 mod date        0
    //      u32 crc32           crc32(blob)
    //      u32 compressed size blob.size()   (== uncompressed, STORED)
    //      u32 uncompressed size blob.size()
    //      u16 filename length
    //      u16 extra length    0
    //      [filename bytes]
    //
    //    ZIP Central Directory record (46 bytes + filename), one per entry:
    //      u32 signature       0x02014b50
    //      u16 version made by 20
    //      u16 version needed  20
    //      u16 flags           0
    //      u16 method          0
    //      u16 mod time        0
    //      u16 mod date        0
    //      u32 crc32
    //      u32 compressed size
    //      u32 uncompressed size
    //      u16 filename length
    //      u16 extra length    0
    //      u16 comment length  0
    //      u16 disk number     0
    //      u16 internal attrs  0
    //      u32 external attrs  0
    //      u32 local header offset   (the offset you recorded in step 3)
    //      [filename bytes]
    //
    //    End Of Central Directory record (22 bytes), written once at the end:
    //      u32 signature           0x06054b50
    //      u16 disk number         0
    //      u16 disk w/ CD start    0
    //      u16 entries on disk     input.size()
    //      u16 total entries       input.size()
    //      u32 central dir size    (bytes written in the central directory step)
    //      u32 central dir offset  (file offset where the central directory started)
    //      u16 comment length      0
    //
    // All multi-byte integers above are little-endian - write them byte-by-byte
    // (or memcpy from a LE host, which arm64/x86_64 both are) rather than
    // relying on struct layout/padding.
    // No ZIP64 support, so every count, size and offset below must fit the plain ZIP
    // fields: entry counts are u16, sizes and offsets are u32. All limits are checked
    // before the file is opened, so an over-limit export throws instead of leaving a
    // truncated or silently corrupt .npz behind.
    constexpr uint64_t kMaxZipEntries = 0xFFFF;
    constexpr uint64_t kMaxZip32      = 0xFFFFFFFFull;

    if (input.size() > kMaxZipEntries) {
        throw std::runtime_error("save_as_npz: " + std::to_string(input.size()) +
                                 " arrays exceeds the ZIP limit of 65535 entries (no ZIP64 support)");
    }

    std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
    entries.reserve(input.size());

    for (size_t i = 0; i < input.size(); i++) {
        matrix& mat = input[i];

        // Reject an oversized array before eval/packing/serializing it, so we never
        // allocate a multi-GiB copy just to throw afterwards.
        uint64_t data_bytes = (uint64_t)mat.total_size * dtype_size(mat.type);
        if (data_bytes > kMaxZip32) {
            throw std::runtime_error("save_as_npz: arr_" + std::to_string(i) + " is " +
                                     std::to_string(data_bytes) +
                                     " bytes, over the 4 GiB per-entry ZIP limit (no ZIP64 support)");
        }

        mat.eval();

        std::string name = "arr_" + std::to_string(i) + ".npy";
        matrix packed = matrix::contiguous(mat);
        packed.eval();
        entries.emplace_back(std::move(name), build_npy_blob(packed));

        // Exact check: the .npy header can push data just under the limit over it.
        if (entries.back().second.size() > kMaxZip32) {
            throw std::runtime_error("save_as_npz: arr_" + std::to_string(i) + " serializes to " +
                                     std::to_string(entries.back().second.size()) +
                                     " bytes, over the 4 GiB per-entry ZIP limit (no ZIP64 support)");
        }
    }

    // Every local header offset, the central directory offset and its size are u32
    // fields, so the whole file has to stay under 4 GiB.
    uint64_t file_bytes = 22;                                   // EOCD record
    for (const auto& e : entries) {
        file_bytes += 30 + e.first.size() + e.second.size();    // local header + data
        file_bytes += 46 + e.first.size();                      // central directory record
    }
    if (file_bytes > kMaxZip32) {
        throw std::runtime_error("save_as_npz: output would be " + std::to_string(file_bytes) +
                                 " bytes, over the 4 GiB ZIP limit (no ZIP64 support)");
    }

    std::ofstream f(file_path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("save_as_npz: failed to open file for writing: " + file_path);
    }

    std::vector<uint32_t> local_offsets(entries.size());
    std::vector<uint32_t> crcs(entries.size());

    for (size_t i = 0; i < entries.size(); i++) {
        const std::string& name = entries[i].first;
        const std::vector<uint8_t>& blob = entries[i].second;

        crcs[i] = crc32(blob.data(), blob.size());
        local_offsets[i] = (uint32_t)f.tellp();

        std::vector<uint8_t> lfh;
        append_raw<uint32_t>(0x04034b50, lfh);
        append_raw<uint16_t>(20, lfh);  // version needed
        append_raw<uint16_t>(0, lfh);   // flags
        append_raw<uint16_t>(0, lfh);   // method (STORED)
        append_raw<uint16_t>(0, lfh);   // mod time
        append_raw<uint16_t>(0, lfh);   // mod date
        append_raw<uint32_t>(crcs[i], lfh);
        append_raw<uint32_t>((uint32_t)blob.size(), lfh);  // compressed size
        append_raw<uint32_t>((uint32_t)blob.size(), lfh);  // uncompressed size
        append_raw<uint16_t>((uint16_t)name.size(), lfh);
        append_raw<uint16_t>(0, lfh);  // extra length
        append_buf<char>(name.data(), name.size(), lfh);

        f.write(reinterpret_cast<const char*>(lfh.data()), (std::streamsize)lfh.size());
        f.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
    }

    uint32_t central_dir_offset = (uint32_t)f.tellp();
    std::vector<uint8_t> central_dir;
    for (size_t i = 0; i < entries.size(); i++) {
        const std::string& name = entries[i].first;
        const std::vector<uint8_t>& blob = entries[i].second;

        append_raw<uint32_t>(0x02014b50, central_dir);
        append_raw<uint16_t>(20, central_dir);  // version made by
        append_raw<uint16_t>(20, central_dir);  // version needed
        append_raw<uint16_t>(0, central_dir);   // flags
        append_raw<uint16_t>(0, central_dir);   // method
        append_raw<uint16_t>(0, central_dir);   // mod time
        append_raw<uint16_t>(0, central_dir);   // mod date
        append_raw<uint32_t>(crcs[i], central_dir);
        append_raw<uint32_t>((uint32_t)blob.size(), central_dir);  // compressed size
        append_raw<uint32_t>((uint32_t)blob.size(), central_dir);  // uncompressed size
        append_raw<uint16_t>((uint16_t)name.size(), central_dir);
        append_raw<uint16_t>(0, central_dir);  // extra length
        append_raw<uint16_t>(0, central_dir);  // comment length
        append_raw<uint16_t>(0, central_dir);  // disk number
        append_raw<uint16_t>(0, central_dir);  // internal attrs
        append_raw<uint32_t>(0, central_dir);  // external attrs
        append_raw<uint32_t>(local_offsets[i], central_dir);
        append_buf<char>(name.data(), name.size(), central_dir);
    }
    f.write(reinterpret_cast<const char*>(central_dir.data()), (std::streamsize)central_dir.size());

    std::vector<uint8_t> eocd;
    append_raw<uint32_t>(0x06054b50, eocd);
    append_raw<uint16_t>(0, eocd);                         // disk number
    append_raw<uint16_t>(0, eocd);                         // disk w/ CD start
    append_raw<uint16_t>((uint16_t)entries.size(), eocd);  // entries on this disk
    append_raw<uint16_t>((uint16_t)entries.size(), eocd);  // total entries
    append_raw<uint32_t>((uint32_t)central_dir.size(), eocd);
    append_raw<uint32_t>(central_dir_offset, eocd);
    append_raw<uint16_t>(0, eocd);  // comment length
    f.write(reinterpret_cast<const char*>(eocd.data()), (std::streamsize)eocd.size());
}

// ---- PLY point-cloud loading (matrix::pointsFromPLY) ----------------------
//
// A PLY body is an array of structs per element, laid out in header order with
// no padding; the struct itself is whatever the header declares. We parse the
// header into a schema, skip every element before "vertex", then walk the
// vertex records and copy only the requested properties straight into their
// group's [N, C] matrix. Bytes are copied as-is (byte-swapped for big endian,
// text-parsed for ascii) - never converted to another type.

// Int64/UInt64 aren't in the PLY spec, but some writers emit them; they're known
// only so their bytes can be skipped (no matching dtype, so requesting one throws).
enum class PlyType : uint8_t { Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64 };

struct PlyProperty {
    std::string name;
    PlyType type = PlyType::UInt8;       // scalar type, or item type for a list
    bool is_list = false;
    PlyType count_type = PlyType::UInt8; // only meaningful for lists
};

struct PlyElement {
    std::string name;
    uint64_t count = 0;
    std::vector<PlyProperty> props;
};

enum class PlyFormat : uint8_t { Ascii, BinaryLE, BinaryBE };

static size_t ply_type_size(PlyType t) {
    switch (t) {
        case PlyType::Int8:    case PlyType::UInt8:   return 1;
        case PlyType::Int16:   case PlyType::UInt16:  return 2;
        case PlyType::Int32:   case PlyType::UInt32:
        case PlyType::Float32:                        return 4;
        case PlyType::Int64:   case PlyType::UInt64:
        case PlyType::Float64:                        return 8;
    }
    return 0;
}

static const char* ply_type_name(PlyType t) {
    switch (t) {
        case PlyType::Int8:    return "char";
        case PlyType::UInt8:   return "uchar";
        case PlyType::Int16:   return "short";
        case PlyType::UInt16:  return "ushort";
        case PlyType::Int32:   return "int";
        case PlyType::UInt32:  return "uint";
        case PlyType::Int64:   return "int64";
        case PlyType::UInt64:  return "uint64";
        case PlyType::Float32: return "float";
        case PlyType::Float64: return "double";
    }
    return "?";
}

static PlyType ply_parse_type(const std::string& s) {
    if (s == "char"   || s == "int8")    return PlyType::Int8;
    if (s == "uchar"  || s == "uint8")   return PlyType::UInt8;
    if (s == "short"  || s == "int16")   return PlyType::Int16;
    if (s == "ushort" || s == "uint16")  return PlyType::UInt16;
    if (s == "int"    || s == "int32")   return PlyType::Int32;
    if (s == "uint"   || s == "uint32")  return PlyType::UInt32;
    if (s == "int64")                    return PlyType::Int64;
    if (s == "uint64")                   return PlyType::UInt64;
    if (s == "float"  || s == "float32") return PlyType::Float32;
    if (s == "double" || s == "float64") return PlyType::Float64;
    throw std::runtime_error("pointsFromPLY: unknown property type '" + s + "'");
}

// The dtype a PLY scalar lands in unchanged; false when the matrix has no
// matching dtype (char, int64, uint64, double) - we refuse rather than narrow/widen.
static bool ply_dtype_for(PlyType t, dtype& out) {
    switch (t) {
        case PlyType::UInt8:   out = dtype::UInt8;  return true;
        case PlyType::Int16:   out = dtype::Int16;  return true;
        case PlyType::UInt16:  out = dtype::UInt16; return true;
        case PlyType::Int32:   out = dtype::Int32;  return true;
        case PlyType::UInt32:  out = dtype::UInt32; return true;
        case PlyType::Float32: out = dtype::Float;  return true;
        case PlyType::Int8:
        case PlyType::Int64:
        case PlyType::UInt64:
        case PlyType::Float64: return false;
    }
    return false;
}

// Read-only mmap of the whole file, so large clouds are never copied into a string.
struct PlyMappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;

    explicit PlyMappedFile(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("pointsFromPLY: cannot open '" + path + "'");
        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            throw std::runtime_error("pointsFromPLY: cannot stat '" + path + "'");
        }
        size = (size_t)st.st_size;
        if (size > 0) {
            void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) {
                close(fd);
                throw std::runtime_error("pointsFromPLY: cannot map '" + path + "'");
            }
            data = static_cast<const uint8_t*>(p);
        }
        close(fd);
    }
    ~PlyMappedFile() {
        if (data) munmap(const_cast<uint8_t*>(data), size);
    }
    PlyMappedFile(const PlyMappedFile&) = delete;
    PlyMappedFile& operator=(const PlyMappedFile&) = delete;
};

// Parses the header; returns the byte offset where the body starts.
static size_t ply_parse_header(const uint8_t* data, size_t size, PlyFormat& format, std::vector<PlyElement>& elements) {
    size_t pos = 0;
    auto next_line = [&](std::string& line) -> bool {
        if (pos >= size) return false;
        size_t start = pos;
        while (pos < size && data[pos] != '\n' && data[pos] != '\r') pos++;
        line.assign(reinterpret_cast<const char*>(data) + start, pos - start);
        // Accept "\n" and "\r\n" endings. Consuming only one '\n' after '\r'
        // matters for binary bodies whose first byte may itself be 0x0A.
        if (pos < size && data[pos] == '\r') pos++;
        if (pos < size && data[pos] == '\n') pos++;
        return true;
    };

    std::string line;
    if (!next_line(line) || line.rfind("ply", 0) != 0 || line.find_first_not_of(" \t", 3) != std::string::npos)
        throw std::runtime_error("pointsFromPLY: not a PLY file (missing 'ply' magic line)");

    bool have_format = false;
    while (next_line(line)) {
        std::istringstream ss(line);
        std::string keyword;
        if (!(ss >> keyword)) continue; // blank line

        if (keyword == "end_header") {
            if (!have_format)
                throw std::runtime_error("pointsFromPLY: header has no 'format' line");
            return pos;
        }
        if (keyword == "comment" || keyword == "obj_info") continue;

        if (keyword == "format") {
            std::string kind;
            ss >> kind;
            if      (kind == "ascii")                format = PlyFormat::Ascii;
            else if (kind == "binary_little_endian") format = PlyFormat::BinaryLE;
            else if (kind == "binary_big_endian")    format = PlyFormat::BinaryBE;
            else throw std::runtime_error("pointsFromPLY: unknown format '" + kind + "'");
            have_format = true;
        } else if (keyword == "element") {
            PlyElement e;
            if (!(ss >> e.name >> e.count))
                throw std::runtime_error("pointsFromPLY: malformed element line '" + line + "'");
            elements.push_back(std::move(e));
        } else if (keyword == "property") {
            if (elements.empty())
                throw std::runtime_error("pointsFromPLY: property declared before any element");
            PlyProperty p;
            std::string first;
            ss >> first;
            if (first == "list") {
                std::string count_t, item_t;
                if (!(ss >> count_t >> item_t >> p.name))
                    throw std::runtime_error("pointsFromPLY: malformed list property '" + line + "'");
                p.is_list = true;
                p.count_type = ply_parse_type(count_t);
                p.type = ply_parse_type(item_t);
                if (p.count_type == PlyType::Float32 || p.count_type == PlyType::Float64)
                    throw std::runtime_error("pointsFromPLY: list '" + p.name + "' has a floating-point count type");
            } else {
                if (!(ss >> p.name))
                    throw std::runtime_error("pointsFromPLY: malformed property '" + line + "'");
                p.type = ply_parse_type(first);
            }
            elements.back().props.push_back(std::move(p));
        } else {
            throw std::runtime_error("pointsFromPLY: unknown header keyword '" + keyword + "'");
        }
    }
    throw std::runtime_error("pointsFromPLY: header has no 'end_header'");
}

static inline void ply_copy_scalar(uint8_t* dst, const uint8_t* src, size_t n, bool swap) {
    if (!swap) {
        switch (n) {
            case 1: dst[0] = src[0]; return;
            case 2: memcpy(dst, src, 2); return;
            case 4: memcpy(dst, src, 4); return;
            default: memcpy(dst, src, n); return;
        }
    }
    for (size_t b = 0; b < n; b++) dst[b] = src[n - 1 - b];
}

// Binary list count -> element count. Counts are small integers of any int type.
static uint64_t ply_read_count(const uint8_t* src, PlyType t, bool swap) {
    uint8_t raw[8] = {};
    ply_copy_scalar(raw, src, ply_type_size(t), swap);
    switch (t) {
        case PlyType::UInt8:  return raw[0];
        case PlyType::Int8:   { int8_t v;   memcpy(&v, raw, 1); if (v < 0) break; return (uint64_t)v; }
        case PlyType::UInt16: { uint16_t v; memcpy(&v, raw, 2); return v; }
        case PlyType::Int16:  { int16_t v;  memcpy(&v, raw, 2); if (v < 0) break; return (uint64_t)v; }
        case PlyType::UInt32: { uint32_t v; memcpy(&v, raw, 4); return v; }
        case PlyType::Int32:  { int32_t v;  memcpy(&v, raw, 4); if (v < 0) break; return (uint64_t)v; }
        case PlyType::UInt64: { uint64_t v; memcpy(&v, raw, 8); return v; }
        case PlyType::Int64:  { int64_t v;  memcpy(&v, raw, 8); if (v < 0) break; return (uint64_t)v; }
        default: break;
    }
    throw std::runtime_error("pointsFromPLY: negative or invalid list count");
}

// Whitespace-separated token stream over an ascii body. Records are just
// consecutive tokens - we don't rely on one record per line.
struct PlyAsciiCursor {
    const char* p;
    const char* end;

    void next(const char*& tok, size_t& len) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
        if (p == end)
            throw std::runtime_error("pointsFromPLY: ascii body ended early (file truncated?)");
        tok = p;
        while (p < end && !(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
        len = (size_t)(p - tok);
    }
    void skip() { const char* t; size_t n; next(t, n); }
};

// The mmap'd body isn't NUL-terminated, so strto* needs a bounded copy.
static void ply_token_to_cstr(const char* tok, size_t len, char (&buf)[64]) {
    if (len >= sizeof(buf))
        throw std::runtime_error("pointsFromPLY: ascii token too long: '" + std::string(tok, 32) + "...'");
    memcpy(buf, tok, len);
    buf[len] = '\0';
}

static uint64_t ply_ascii_count(PlyAsciiCursor& cur) {
    const char* tok; size_t len; char buf[64];
    cur.next(tok, len);
    ply_token_to_cstr(tok, len, buf);
    char* e;
    long long v = strtoll(buf, &e, 10);
    if (e != buf + len || v < 0)
        throw std::runtime_error(std::string("pointsFromPLY: invalid list count '") + buf + "'");
    return (uint64_t)v;
}

// Parses one ascii token as exactly the declared PLY type and stores its bytes.
static void ply_ascii_scalar(PlyAsciiCursor& cur, PlyType t, uint8_t* dst) {
    const char* tok; size_t len; char buf[64];
    cur.next(tok, len);
    ply_token_to_cstr(tok, len, buf);
    char* e = nullptr;
    auto bad = [&]() {
        return std::runtime_error(std::string("pointsFromPLY: '") + buf + "' is not a valid " + ply_type_name(t));
    };
    auto store_int = [&](auto tag) {
        using T = decltype(tag);
        errno = 0;
        if constexpr (std::is_signed_v<T>) {
            long long v = strtoll(buf, &e, 10);
            if (e != buf + len || errno == ERANGE || v < std::numeric_limits<T>::min() || v > std::numeric_limits<T>::max()) throw bad();
            T out = (T)v; memcpy(dst, &out, sizeof(T));
        } else {
            if (buf[0] == '-') throw bad();
            unsigned long long v = strtoull(buf, &e, 10);
            if (e != buf + len || errno == ERANGE || v > std::numeric_limits<T>::max()) throw bad();
            T out = (T)v; memcpy(dst, &out, sizeof(T));
        }
    };
    switch (t) {
        case PlyType::UInt8:  store_int(uint8_t{});  return;
        case PlyType::Int16:  store_int(int16_t{});  return;
        case PlyType::UInt16: store_int(uint16_t{}); return;
        case PlyType::Int32:  store_int(int32_t{});  return;
        case PlyType::UInt32: store_int(uint32_t{}); return;
        case PlyType::Float32: {
            float v = strtof(buf, &e); // accepts nan/inf too
            if (e != buf + len) throw bad();
            memcpy(dst, &v, sizeof(float));
            return;
        }
        default: throw bad(); // unreachable: requested types were validated up front
    }
}

std::vector<matrix> matrix::pointsFromPLY(const std::string& path, const std::vector<std::vector<std::string>>& groups) {
    PlyMappedFile file(path);
    PlyFormat format = PlyFormat::Ascii;
    std::vector<PlyElement> elements;
    const size_t body = ply_parse_header(file.data, file.size, format, elements);

    size_t vertex_idx = elements.size();
    for (size_t i = 0; i < elements.size(); i++) {
        if (elements[i].name == "vertex") { vertex_idx = i; break; }
    }
    if (vertex_idx == elements.size())
        throw std::runtime_error("pointsFromPLY: '" + path + "' has no vertex element");
    const PlyElement& vertex = elements[vertex_idx];
    if (vertex.count > std::numeric_limits<size_m>::max())
        throw std::runtime_error("pointsFromPLY: vertex count " + std::to_string(vertex.count) + " exceeds size_m");
    const size_m N = (size_m)vertex.count;

    // Resolve every requested name to a vertex property and validate the group:
    // it must exist, be a scalar, have a matching dtype, and share one PLY type
    // with the rest of its group. Nothing is cast, so a mixed group is an error.
    struct Dest { uint8_t* base; size_t row_bytes; size_t col_offset; };
    std::vector<std::vector<size_t>> group_props(groups.size());
    std::vector<dtype> group_dtypes(groups.size());
    for (size_t g = 0; g < groups.size(); g++) {
        if (groups[g].empty())
            throw std::runtime_error("pointsFromPLY: group " + std::to_string(g) + " is empty");
        for (size_t c = 0; c < groups[g].size(); c++) {
            const std::string& name = groups[g][c];
            size_t k = 0;
            while (k < vertex.props.size() && vertex.props[k].name != name) k++;
            if (k == vertex.props.size()) {
                std::string available;
                for (const auto& p : vertex.props) available += (available.empty() ? "" : ", ") + p.name;
                throw std::runtime_error("pointsFromPLY: property '" + name + "' not in vertex element (has: " + available + ")");
            }
            const PlyProperty& prop = vertex.props[k];
            if (prop.is_list)
                throw std::runtime_error("pointsFromPLY: property '" + name + "' is a list, not a scalar");
            dtype dt;
            if (!ply_dtype_for(prop.type, dt))
                throw std::runtime_error("pointsFromPLY: property '" + name + "' is " + ply_type_name(prop.type) + ", which has no matrix dtype");
            if (c > 0) {
                const PlyProperty& first = vertex.props[group_props[g][0]];
                if (first.type != prop.type)
                    throw std::runtime_error("pointsFromPLY: group " + std::to_string(g) + " mixes types: '" + first.name + "' is " +
                                             ply_type_name(first.type) + " but '" + name + "' is " + ply_type_name(prop.type));
            }
            group_dtypes[g] = dt;
            group_props[g].push_back(k);
        }
    }

    std::vector<matrix> outputs;
    outputs.reserve(groups.size());
    std::vector<std::vector<Dest>> prop_dests(vertex.props.size());
    for (size_t g = 0; g < groups.size(); g++) {
        const size_m cols = (size_m)groups[g].size();
        outputs.push_back(matrix::withShape({N, cols}, group_dtypes[g]));
        const size_t elem = dtype_size(group_dtypes[g]);
        for (size_t c = 0; c < cols; c++)
            prop_dests[group_props[g][c]].push_back({static_cast<uint8_t*>(outputs[g].buffer), cols * elem, c * elem});
    }

    if (format == PlyFormat::Ascii) {
        PlyAsciiCursor cur{reinterpret_cast<const char*>(file.data) + body, reinterpret_cast<const char*>(file.data) + file.size};
        for (size_t ei = 0; ei < vertex_idx; ei++) {
            for (uint64_t r = 0; r < elements[ei].count; r++) {
                for (const PlyProperty& p : elements[ei].props) {
                    if (!p.is_list) { cur.skip(); continue; }
                    for (uint64_t n = ply_ascii_count(cur); n > 0; n--) cur.skip();
                }
            }
        }
        uint8_t scratch[8];
        for (size_m i = 0; i < N; i++) {
            for (size_t k = 0; k < vertex.props.size(); k++) {
                const PlyProperty& p = vertex.props[k];
                if (p.is_list) {
                    for (uint64_t n = ply_ascii_count(cur); n > 0; n--) cur.skip();
                    continue;
                }
                const auto& dests = prop_dests[k];
                if (dests.empty()) { cur.skip(); continue; }
                ply_ascii_scalar(cur, p.type, scratch);
                const size_t sz = ply_type_size(p.type);
                for (const Dest& d : dests)
                    memcpy(d.base + i * d.row_bytes + d.col_offset, scratch, sz);
            }
        }
        return outputs;
    }

    // Binary.
    const bool swap = (format == PlyFormat::BinaryBE); // Apple silicon is little endian
    const uint8_t* const end = file.data + file.size;
    const uint8_t* p = file.data + body;
    auto truncated = [&]() {
        return std::runtime_error("pointsFromPLY: '" + path + "' is truncated (body shorter than the header declares)");
    };

    // Skip preceding elements: one multiply when records are fixed-size,
    // otherwise walk them because list properties make each record variable.
    for (size_t ei = 0; ei < vertex_idx; ei++) {
        const PlyElement& e = elements[ei];
        bool has_list = false;
        size_t stride = 0;
        for (const PlyProperty& q : e.props) {
            has_list |= q.is_list;
            stride += ply_type_size(q.type);
        }
        if (!has_list) {
            if (stride > 0 && e.count > (uint64_t)(end - p) / stride) throw truncated();
            p += e.count * stride;
            continue;
        }
        for (uint64_t r = 0; r < e.count; r++) {
            for (const PlyProperty& q : e.props) {
                if (!q.is_list) {
                    const size_t sz = ply_type_size(q.type);
                    if ((size_t)(end - p) < sz) throw truncated();
                    p += sz;
                    continue;
                }
                const size_t csz = ply_type_size(q.count_type);
                if ((size_t)(end - p) < csz) throw truncated();
                const uint64_t n = ply_read_count(p, q.count_type, swap);
                p += csz;
                const size_t isz = ply_type_size(q.type);
                if (n > (uint64_t)(end - p) / isz) throw truncated();
                p += n * isz;
            }
        }
    }

    bool vertex_has_list = false;
    for (const PlyProperty& q : vertex.props) vertex_has_list |= q.is_list;

    if (!vertex_has_list) {
        // Fixed record, so each field sits at a constant offset.
        std::vector<size_t> prop_offset(vertex.props.size());
        size_t stride = 0;
        for (size_t k = 0; k < vertex.props.size(); k++) {
            prop_offset[k] = stride;
            stride += ply_type_size(vertex.props[k].type);
        }
        if (stride > 0 && (uint64_t)N > (uint64_t)(end - p) / stride) throw truncated();

        if (!swap) {
            // Byte-view path: types don't matter at the byte level - a float is
            // just 4 bytes - so each group is strided UInt8 copies via
            // copyCPUinplace: source rows are `stride` bytes apart in the mmap'd
            // vertex block, destination rows are the output re-viewed as UInt8.
            // Both sides must be UInt8: copyCPUinplace casts values (not bytes)
            // when dtypes differ. The views are built directly rather than with
            // slice(): slice() puts its input on the compute graph, which must
            // own (refcount) its buffer and wrap it in a Metal buffer - neither
            // is possible for mmap'd memory.
            if (N == 0) return outputs;
            auto byte_view = [N](uint8_t* base, size_t cols, size_t row_stride) {
                matrix v(2, dtype::UInt8);
                v.buffer = base;
                v.shape()[0] = N;
                v.shape()[1] = (size_m)cols;
                v.strides()[0] = (size_m)row_stride;
                v.strides()[1] = 1;
                v.total_size = (size_t)N * cols;
                v.flags |= NON_OWNERSHIP_FLAG;
                if (row_stride != cols) v.flags |= NON_CONTIGUOUS_FLAG;
                return v;
            };
            uint8_t* const vertex_block = const_cast<uint8_t*>(p);

            for (size_t g = 0; g < groups.size(); g++) {
                const std::vector<size_t>& props = group_props[g];
                const size_t sz = ply_type_size(vertex.props[props[0]].type);
                const size_t row_bytes = props.size() * sz;
                uint8_t* const out = static_cast<uint8_t*>(outputs[g].buffer);

                // Group stored adjacently and in request order in the file
                // (xyz, rgba, f_rest_0..44): one copy for the whole group.
                bool adjacent = true;
                for (size_t c = 1; c < props.size() && adjacent; c++)
                    adjacent = prop_offset[props[c]] == prop_offset[props[0]] + c * sz;
                if (adjacent) {
                    matrix src = byte_view(vertex_block + prop_offset[props[0]], row_bytes, stride);
                    matrix dst = byte_view(out, row_bytes, row_bytes);
                    matrix::copyCPUinplace(dst, src, 0);
                    continue;
                }
                // Reordered or scattered: one strided copy per column.
                for (size_t c = 0; c < props.size(); c++) {
                    matrix src = byte_view(vertex_block + prop_offset[props[c]], sz, stride);
                    matrix dst = byte_view(out + c * sz, sz, row_bytes);
                    matrix::copyCPUinplace(dst, src, 0);
                }
            }
            return outputs;
        }

        // Big endian: every value needs its bytes reversed, so gather field by
        // field, visiting only the requested ones.
        struct Field { size_t src_offset; size_t size; Dest dest; };
        std::vector<Field> fields;
        for (size_t k = 0; k < vertex.props.size(); k++) {
            const size_t sz = ply_type_size(vertex.props[k].type);
            for (const Dest& d : prop_dests[k]) fields.push_back({prop_offset[k], sz, d});
        }
        for (size_m i = 0; i < N; i++) {
            const uint8_t* rec = p + (size_t)i * stride;
            for (const Field& f : fields)
                ply_copy_scalar(f.dest.base + i * f.dest.row_bytes + f.dest.col_offset, rec + f.src_offset, f.size, swap);
        }
        return outputs;
    }

    // Vertex records contain lists: walk each record field by field.
    for (size_m i = 0; i < N; i++) {
        for (size_t k = 0; k < vertex.props.size(); k++) {
            const PlyProperty& q = vertex.props[k];
            if (q.is_list) {
                const size_t csz = ply_type_size(q.count_type);
                if ((size_t)(end - p) < csz) throw truncated();
                const uint64_t n = ply_read_count(p, q.count_type, swap);
                p += csz;
                const size_t isz = ply_type_size(q.type);
                if (n > (uint64_t)(end - p) / isz) throw truncated();
                p += n * isz;
                continue;
            }
            const size_t sz = ply_type_size(q.type);
            if ((size_t)(end - p) < sz) throw truncated();
            for (const Dest& d : prop_dests[k])
                ply_copy_scalar(d.base + i * d.row_bytes + d.col_offset, p, sz, swap);
            p += sz;
        }
    }
    return outputs;
}

//    static void copyGPUinplace( matrix& outMat, const matrix& inMat, int
//    offset, Execution exec = Execution::EncodeAndExecute) {
// #ifdef SAFE_MODE
//        if (inMat.total_size > outMat.total_size) {
//            std::cerr << "MatrixH: CopyInplace operation requires both mats to
//            be of same size." << "\n"; throw;
//        }
//        if (inMat.type != outMat.type) {
//            throw std::runtime_error("Type mismatch in copy");
//        }
// #endif
//        if (inMat.type != outMat.type) {
//            copyGPUinplaceTypeCasted(outMat, inMat, offset, exec);
//            return;
//        }
//        size_t elem_size = dtype_size(inMat.type);
//        id<MTLCommandBuffer> commandBuffer =
//        GlobalGPUManager.getCommandBuffer();
////        Blit fast path for the GPU. A compute shader (even a 1D one)
/// requires the GPU's ALU execution units to run the copy loop. A Blit command
/// skips the ALUs entirely and uses the GPU's direct memory access (DMA)
/// engines to blast the bytes across VRAM. It is drastically faster.
//        if (!(inMat.flags & NON_CONTIGUOUS_FLAG) && !(outMat.flags &
//        NON_CONTIGUOUS_FLAG)) {
//            id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer
//            blitCommandEncoder]; [blitEncoder copyFromBuffer:inMat.metalBuffer
//                           sourceOffset:offset * elem_size
//                               toBuffer:outMat.metalBuffer
//                      destinationOffset:offset * elem_size
//                                   size:inMat.total_size * elem_size];
//            [blitEncoder endEncoding];
//            if (exec == Execution::EncodeAndExecute) {
//                [commandBuffer commit];
//                [commandBuffer waitUntilCompleted];
//                GlobalGPUManager.gCommandBuffer = nil;
//            }
//            return;
//        }
//        uint8_t typeCode = static_cast<int>(inMat.type);
//
//        auto res = collapse_dims(inMat.shape(), outMat.strides(),
//        inMat.strides(), inMat.dims, INT32_MAX); uint32_t cdims =
//        res.out_dims;
//
//
//        id<MTLComputeCommandEncoder> commandEncoder =
//        GlobalGPUManager.getCommandEncoder();
//
//        auto _threadsPerThreadgroup = MTLSizeMake(16, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(inMat.total_size, 1, 1);
//        setBufferOrBytes(commandEncoder, outMat, 0);
//        setBufferOrBytes(commandEncoder, inMat, 1);
//        [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m)
//        atIndex:2]; [commandEncoder setBytes:res.stridesB  length:cdims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:&offset
//        length:sizeof(int) atIndex:4]; if (cdims == 1) {
//            if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][0]) {
//                GlobalGPUManager.initCopyInplace(typeCode, typeCode, 0);
//            }
//            [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[typeCode][typeCode][0]];
//        } else if (cdims == 2) {
//            if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][1]) {
//                GlobalGPUManager.initCopyInplace(typeCode, typeCode, 1);
//            }
//            _dispatchExecutionSize =  MTLSizeMake(res.shape[1], res.shape[0],
//            1); [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[typeCode][typeCode][1]];
//        } else if (cdims == 3) {
//            if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][2]) {
//                GlobalGPUManager.initCopyInplace(typeCode, typeCode, 2);
//            }
//            _dispatchExecutionSize =  MTLSizeMake(res.shape[2], res.shape[1],
//            res.shape[0]); [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[typeCode][typeCode][2]];
//
//        } else {
//            if (!GlobalGPUManager.CopyInplace[typeCode][typeCode][3]) {
//                GlobalGPUManager.initCopyInplace(typeCode, typeCode, 3);
//            }
//            size_m acc = 1;
//            for (int i = 0; i < cdims-2; i++) {acc *= res.shape[i]; }
//            _dispatchExecutionSize =  MTLSizeMake(res.shape[cdims-1],
//            res.shape[cdims-2], acc); [commandEncoder setBytes:res.shape
//            length:cdims * sizeof(size_m) atIndex:5]; [commandEncoder
//            setBytes:&cdims length:sizeof(uint32_t) atIndex:6];
//            [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[typeCode][typeCode][3]];
//        }
//
//
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//        if (exec == Execution::EncodeAndExecute) {
//            [commandEncoder endEncoding];
//            [commandBuffer commit];
//            [commandBuffer waitUntilCompleted];
//            GlobalGPUManager.gCommandBuffer = nil;
//            GlobalGPUManager.gCommandEncoder=nil;
//        }
//    }
//
//    static void copyGPUinplaceTypeCasted( matrix& outMat, const matrix& inMat,
//    int offset, Execution exec = Execution::EncodeAndExecute) {
// #ifdef SAFE_MODE
//        if (inMat.total_size > outMat.total_size) {
//            std::cerr << "MatrixH: CopyInplace operation requires both mats to
//            be of same size." << "\n"; throw;
//        }
//        if (inMat.type != outMat.type) {
//            throw std::runtime_error("Type mismatch in copy");
//        }
// #endif
//        uint8_t typeCode = static_cast<int>(inMat.type);
//        uint8_t dstTypeCode = static_cast<int>(outMat.type);
//
//        auto res = collapse_dims(inMat.shape(), outMat.strides(),
//        inMat.strides(), inMat.dims, INT32_MAX); uint32_t cdims =
//        res.out_dims;
//
//        id<MTLCommandBuffer> commandBuffer =
//        GlobalGPUManager.getCommandBuffer(); id<MTLComputeCommandEncoder>
//        commandEncoder = GlobalGPUManager.getCommandEncoder();
//
//        auto _threadsPerThreadgroup = MTLSizeMake(16, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(inMat.total_size, 1, 1);
//        setBufferOrBytes(commandEncoder, outMat, 0);
//        setBufferOrBytes(commandEncoder, inMat, 1);
//        [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m)
//        atIndex:2]; [commandEncoder setBytes:res.stridesB  length:cdims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:&offset
//        length:sizeof(int) atIndex:4]; if (cdims == 1) {
//            if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][0]) {
//                GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 0);
//            }
//            [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[dstTypeCode][typeCode][0]];
//        } else if (cdims == 2) {
//            if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][1]) {
//                GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 1);
//            }
//            _dispatchExecutionSize =  MTLSizeMake(res.shape[1], res.shape[0],
//            1); [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[dstTypeCode][typeCode][1]];
//        } else if (cdims == 3) {
//            if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][2]) {
//                GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 2);
//            }
//            _dispatchExecutionSize =  MTLSizeMake(res.shape[2], res.shape[1],
//            res.shape[0]); [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[dstTypeCode][typeCode][2]];
//
//        } else {
//            if (!GlobalGPUManager.CopyInplace[dstTypeCode][typeCode][3]) {
//                GlobalGPUManager.initCopyInplace(dstTypeCode, typeCode, 3);
//            }
//            size_m acc = 1;
//            for (int i = 0; i < cdims-2; i++) {acc *= res.shape[i]; }
//            _dispatchExecutionSize =  MTLSizeMake(res.shape[cdims-1],
//            res.shape[cdims-2], acc); [commandEncoder setBytes:res.shape
//            length:cdims * sizeof(size_m) atIndex:5]; [commandEncoder
//            setBytes:&cdims length:sizeof(uint32_t) atIndex:6];
//            [commandEncoder
//            setComputePipelineState:GlobalGPUManager.CopyInplace_ComputeState[dstTypeCode][typeCode][3]];
//        }
//
//
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//        if (exec == Execution::EncodeAndExecute) {
//            [commandEncoder endEncoding];
//            [commandBuffer commit];
//            [commandBuffer waitUntilCompleted];
//            GlobalGPUManager.gCommandBuffer = nil;
//            GlobalGPUManager.gCommandEncoder=nil;
//        }
//    }
//
//    static void copyCPUinplace( matrix& outMat, const matrix& inMat, int
//    offset) {
// #ifdef SAFE_MODE
//        if (inMat.total_size > outMat.total_size) {
//            std::cerr << "MatrixH: CopyInplace operation requires both mats to
//            be of same size." << "\n"; throw;
//        }
//        if (inMat.dims != outMat.dims) {
//            throw std::runtime_error("Type mismatch in copy");
//        }
// #endif
//        if (inMat.type != outMat.type) {
//            copyCPUinplaceTypeCasted(outMat, inMat, offset);
//            return;
//        }
//        size_t elem_size = dtype_size(inMat.type);
//        if (!(inMat.flags & NON_CONTIGUOUS_FLAG) && !(outMat.flags &
//        NON_CONTIGUOUS_FLAG)) {
//            size_t bytes = inMat.total_size * elem_size;
//            // // Native CPU fast-paths skipping dynamic memcpy linkage
//            (Critical for nested loops plotting 32-bit floats or 4-channel
//            uint8!) if (bytes == 4) {
//                *reinterpret_cast<uint32_t*>(outMat.buffer) =
//                *reinterpret_cast<const uint32_t*>(inMat.buffer);
//            } else if (bytes == 1) {
//                *reinterpret_cast<uint8_t*>(outMat.buffer)  =
//                *reinterpret_cast<const uint8_t*>(inMat.buffer);
//            } else if (bytes == 8) {
//                *reinterpret_cast<uint64_t*>(outMat.buffer) =
//                *reinterpret_cast<const uint64_t*>(inMat.buffer);
//            } else {
//                memcpy(outMat.buffer, inMat.buffer, bytes);
//            }
//            return;
//        }
//
//        auto res = collapse_dims(inMat.shape(), outMat.strides(),
//        inMat.strides(), inMat.dims, INT32_MAX); auto cdims = res.out_dims;
//        dispatch_type(inMat.type, inMat.buffer, [&](auto* in_data) {
//            using T = std::decay_t<decltype(*in_data)>;
//            T* out_data = static_cast<T*>(outMat.buffer);
//            // us stands for unsafe and fast subscripting so it doesnt suppor
//            negative indices and is super fast. if (cdims == 1) {
//                for (uint32_t i = 0; i < inMat.total_size; i++) {
//                    out_data[i * res.stridesA[0]] = in_data[i *
//                    res.stridesB[0]];
//                }
//            } else if (cdims == 2) {
//                if (res.stridesA[cdims-1] == 1 && res.stridesB[cdims-1] == 1)
//                {
//                    for (uint32_t i = 0; i < res.shape[0]; i++) {
//                    memcpy(out_data + res.stridesA[0] * i, in_data +
//                    res.stridesB[0] * i, res.shape[1] * elem_size); } return;
//                }
//                for (uint32_t i = 0; i < res.shape[0]; i++) {
//                    for (uint32_t j = 0; j < res.shape[1]; j++) {
//                        out_data[i * res.stridesA[0] + j * res.stridesA[1]] =
//                        in_data[i * res.stridesB[0] + j * res.stridesB[1]]; }
//                }
//            } else if (cdims == 3) {
//                if (res.stridesA[cdims-1] == 1 && res.stridesB[cdims-1] == 1)
//                {
//                    for (uint32_t i = 0; i < res.shape[0]; i++) {
//                        for (uint32_t j = 0; j < res.shape[1]; j++) {
//                        memcpy(out_data + res.stridesA[0] * i +
//                        res.stridesA[1] * j, in_data + res.stridesB[0] * i +
//                        res.stridesB[1] * j, res.shape[2] * elem_size); }
//                    }
//                    return;
//                }
//                for (uint32_t i = 0; i < res.shape[0]; i++) {
//                    for (uint32_t j = 0; j < res.shape[1]; j++) {
//                        for (uint32_t k = 0; k < res.shape[2]; k++) {
//                            out_data[i * res.stridesA[0] + j * res.stridesA[1]
//                            + k * res.stridesA[2]] = in_data[i *
//                            res.stridesB[0] + j * res.stridesB[1] + k *
//                            res.stridesB[2]];
//                        }
//                    }
//                }
//
//            } else {
//                uint32_t outer_iterations = 1;
//                for (uint32_t o = 0; o <= cdims - 4; o++) {
//                    outer_iterations *= res.shape[o];
//                }
//                for (uint32_t o = 0; o < outer_iterations; o++) {
//                    uint32_t inMatIndex = 0;
//                    uint32_t outMatIndex = 0;
//                    uint32_t rem = o;
//                    for (int i = cdims-4; i >=0; i--) {
//                        inMatIndex  += (rem % res.shape[i]) * res.stridesB[i];
//                        outMatIndex += (rem % res.shape[i]) * res.stridesA[i];
//                        rem /= res.shape[i];
//                    }
//                    if (res.stridesA[cdims-1] == 1 && res.stridesB[cdims-1] ==
//                    1) {
//                        for (uint32_t i = 0; i < res.shape[0]; i++) {
//                            for (uint32_t j = 0; j < res.shape[1]; j++) {
//                            memcpy(out_data + res.stridesA[cdims-3] * i +
//                            res.stridesA[cdims-2] * j, in_data +
//                            res.stridesB[cdims-3] * i + res.stridesB[cdims-2]
//                            * j, res.shape[cdims-1] * elem_size); }
//                        }
//                        break;
//                    }
//                    for (uint32_t i = 0; i < res.shape[cdims-3]; i++) {
//                        for (uint32_t j = 0; j < res.shape[cdims-2]; j++) {
//                            for (uint32_t k = 0; k < res.shape[cdims-1]; k++)
//                            {
//                                out_data[outMatIndex + i *
//                                res.stridesA[cdims-3] + j *
//                                res.stridesA[cdims-2] + k *
//                                res.stridesA[cdims-1]] = in_data[inMatIndex +
//                                i * res.stridesB[cdims-3] + j *
//                                res.stridesB[cdims-2] + k *
//                                res.stridesB[cdims-1]];
//                            }
//                        }
//                    }
//                }
//            }
//        });
//    }
//
//
//    static void copyCPUinplaceTypeCasted(matrix& outMat, const matrix& inMat,
//    int offset) {
//        auto res = collapse_dims(inMat.shape(), outMat.strides(),
//        inMat.strides(), inMat.dims, INT32_MAX); auto cdims = res.out_dims;
//        dispatch_type(outMat.type, outMat.buffer, [&](auto* out_data) {
//            dispatch_type(inMat.type, inMat.buffer, [&](auto* in_data) {
//                using DstT = std::decay_t<decltype(*out_data)>;
//                // us stands for unsafe and fast subscripting so it doesnt
//                suppor negative indices and is super fast. if (cdims == 1) {
//                    for (uint32_t i = 0; i < inMat.total_size; i++) {
//                        out_data[i * res.stridesA[0]] = static_cast<DstT>(
//                        in_data[i * res.stridesB[0]] );
//                    }
//                } else if (cdims == 2) {
//                    for (uint32_t i = 0; i < res.shape[0]; i++) {
//                        for (uint32_t j = 0; j < res.shape[1]; j++) {
//                            out_data[i * res.stridesA[0] + j *
//                            res.stridesA[1]] = static_cast<DstT>( in_data[i *
//                            res.stridesB[0] + j * res.stridesB[1]] ); }
//                    }
//                } else if (cdims == 3) {
//                    for (uint32_t i = 0; i < res.shape[0]; i++) {
//                        for (uint32_t j = 0; j < res.shape[1]; j++) {
//                            for (uint32_t k = 0; k < res.shape[2]; k++) {
//                                out_data[i * res.stridesA[0] + j *
//                                res.stridesA[1] + k * res.stridesA[2]] =
//                                static_cast<DstT>( in_data[i * res.stridesB[0]
//                                + j * res.stridesB[1] + k * res.stridesB[2]]
//                                );
//                            }
//                        }
//                    }
//
//                } else {
//                    uint32_t outer_iterations = 1;
//                    for (uint32_t o = 0; o <= cdims - 4; o++) {
//                        outer_iterations *= res.shape[o];
//                    }
//                    for (uint32_t o = 0; o < outer_iterations; o++) {
//                        uint32_t inMatIndex = 0;
//                        uint32_t outMatIndex = 0;
//                        uint32_t rem = o;
//                        for (int i = cdims-4; i >=0; i--) {
//                            inMatIndex  += (rem % res.shape[i]) *
//                            res.stridesB[i]; outMatIndex += (rem %
//                            res.shape[i]) * res.stridesA[i]; rem /=
//                            res.shape[i];
//                        }
//                        for (uint32_t i = 0; i < res.shape[cdims-3]; i++) {
//                            for (uint32_t j = 0; j < res.shape[cdims-2]; j++)
//                            {
//                                for (uint32_t k = 0; k < res.shape[cdims-1];
//                                k++) {
//                                    out_data[outMatIndex + i *
//                                    res.stridesA[cdims-3] + j *
//                                    res.stridesA[cdims-2] + k *
//                                    res.stridesA[cdims-1]] =
//                                    static_cast<DstT>( in_data[inMatIndex + i
//                                    * res.stridesB[cdims-3] + j *
//                                    res.stridesB[cdims-2] + k *
//                                    res.stridesB[cdims-1]] );
//                                }
//                            }
//                        }
//                    }
//                }
//            });
//        });
//    }

void matrix::begin_refcount() {
    // A tape matrix's buffer and refCount are its primitive's to allocate, when the graph is
    // evaluated (Primitive::begin_output_refcount()). Here it can only sync to the tape, the
    // source of truth: a stale instance (D = C; D.eval(), then C) takes the cache. Unevaluated,
    // there's nothing to count yet, and creating a counter here would be someone else doing the
    // primitive's job.
    if (tape) {
        if (tape->out_refcount) update_from_trace();
        if (refCount != nullptr) return;
        throw std::logic_error("matrix: begin_refcount => this matrix has a tape but hasn't been evaluated: its primitive allocates its buffer and refCount when it evaluates");
    }
    // Already counted: nothing to create. This includes an evaluated slice whose tape was
    // released: it shares its parent's refCount (+1), so it's a counted user, not an owner.
    if (refCount != nullptr)
        return;
    // A tapeless view really doesn't own its buffer: a new refcount would make its last release
    // delete[] it.
    if (flags & NON_OWNERSHIP_FLAG)
        throw std::runtime_error(
                                 "matrix: cannot begin refcount on non-owning matrix");
    refCount = new BufferCount(1, buffer);
}

matrix matrix::stack(const std::vector<matrix>& mats, int axis) {
    if (axis < 0) axis += mats[0].dims + 1;
#ifdef SAFE_MODE
    if (output.dims != mats[0].dims + 1) {
        throw std::invalid_argument("matrix::stack: output dims must be input dims + 1");
    }
    for (size_t i = 1; i < mats.size(); i++) {
        if (mats[i].dims != mats[0].dims) {
            throw std::invalid_argument("matrix::stack: all input matrices must have same dims");
        }
        if (mats[i].type != mats[0].type) {
            throw std::invalid_argument("matrix::stack: all input matrices must have same type");
        }
        for (uint32_t d = 0; d < mats[0].dims; d++) {
            if (mats[i].shape()[d] != mats[0].shape()[d]) {
                throw std::invalid_argument("matrix::stack: all input matrices must have same shape");
            }
        }
    }
    if (axis < 0 || (uint32_t)axis > mats[0].dims) {
        throw std::invalid_argument("matrix::stack: axis out of range");
    }
#endif
    
    matrix output(mats[0].dims + 1, mats[0].type);
    
    size_m* out_shape = output.shape();
    memcpy(out_shape, mats[0].shape(), axis * sizeof(size_m));
    memcpy(out_shape + (axis + 1), mats[0].shape() + (axis), (mats[0].dims - axis) * sizeof(size_m));
    out_shape[axis] = (size_m)mats.size();
    output.total_size = mats[0].total_size * mats.size();
    output.calcStrides();
    
    output.tape = new StackPrimitive(mats, axis);
    
    return output;
}
void matrix::stack(const std::vector<matrix>& mats, matrix& output, int axis, ExecutionDevice exec_device) {
    if (axis < 0) axis += mats[0].dims;
    
    size_m* out_shape = output.shape();
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = output.total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    output.flags |= NON_CONTIGUOUS_FLAG;
    out_shape[axis] = 1;
    output.total_size = mats[0].total_size;
    
    matrix View(output.dims, output.type);
    memcpy(View.shape(), out_shape, output.dims * sizeof(size_m));
    View.shape()[axis] = 1;
    View.total_size = mats[0].total_size;
    View.flags |= NON_OWNERSHIP_FLAG | NON_CONTIGUOUS_FLAG;

    size_m offset = output.strides()[axis];
    size_m* view_strides = View.strides();
    if (exec_device == ExecutionDevice::METAL) {
        for (int i = 0; i < mats.size(); i++) {
            // Use this input's ACTUAL strides, not a freshly-computed contiguous
            // guess: a stack input can be a non-contiguous view (e.g. a channel
            // slice of an interleaved image), and calcStrides() would silently
            // assume it was packed, reading the wrong bytes.
            const size_m* src_strides = mats[i].strides();
            for (uint32_t d = 0; d < (uint32_t)axis; d++) view_strides[d] = src_strides[d];
            view_strides[axis] = 0;
            for (uint32_t d = axis; d < mats[i].dims; d++) view_strides[d + 1] = src_strides[d];
            View.buffer = mats[i].buffer;
            View.metalBuffer = mats[i].metalBuffer;
            View.type = mats[i].type;
            copyGPUinplace(output, View, i * offset, Execution::Encode);
        }
    } else {
        for (int i = 0; i < mats.size(); i++) {
            const size_m* src_strides = mats[i].strides();
            for (uint32_t d = 0; d < (uint32_t)axis; d++) view_strides[d] = src_strides[d];
            view_strides[axis] = 0;
            for (uint32_t d = axis; d < mats[i].dims; d++) view_strides[d + 1] = src_strides[d];
            View.buffer = mats[i].buffer;
            View.metalBuffer = mats[i].metalBuffer;
            View.type = mats[i].type;
            copyCPUinplace(output, View, i * offset);
        }
    }
    
    output.shape()[axis] = (size_m)mats.size();
    output.total_size = mats[0].total_size * mats.size();
    output.flags &= ~NON_CONTIGUOUS_FLAG;
}

matrix matrix::complex(const matrix& re, const matrix& im) {
    if (is_complex(re.type) || is_complex(im.type)) {
        throw std::invalid_argument("matrix::complex: re and im must be real");
    }
    if (re.dims != im.dims || !std::equal(re.shape(), re.shape() + re.dims, im.shape())) {
        throw std::invalid_argument("matrix::complex: re and im must have the same shape");
    }
    matrix output(re.dims, dtype::Complex64);
    memcpy(output.shape(), re.shape(), re.dims * sizeof(size_m));
    output.total_size = re.total_size;
    output.calcStrides();
    output.tape = new ComplexPrimitive(re, im);
    return output;
}

// Like stack: the Complex64 output, seen as interleaved floats (every stride doubled), takes re at
// float offset 0 and im at offset 1. The copies cast any real dtype to float.
void matrix::complex_backend(matrix& output, ExecutionDevice exec_device) {
    ComplexPrimitive* primit = static_cast<ComplexPrimitive*>(output.tape);
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = output.total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }

    matrix parts(output.dims, dtype::Float);
    memcpy(parts.shape(), output.shape(), output.dims * sizeof(size_m));
    for (uint32_t d = 0; d < output.dims; d++) parts.strides()[d] = 2 * output.strides()[d];
    parts.total_size = output.total_size;
    parts.buffer = output.buffer;
    parts.metalBuffer = output.metalBuffer;
    parts.flags |= NON_OWNERSHIP_FLAG | NON_CONTIGUOUS_FLAG;

    matrix View(output.dims, dtype::Float);
    memcpy(View.shape(), output.shape(), output.dims * sizeof(size_m));
    View.total_size = output.total_size;
    View.flags |= NON_OWNERSHIP_FLAG | NON_CONTIGUOUS_FLAG;

    const matrix* halves[2] = {&primit->re, &primit->im};
    for (int k = 0; k < 2; k++) {
        const matrix& in = *halves[k];
        memcpy(View.strides(), in.strides(), in.dims * sizeof(size_m));
        View.buffer = in.buffer;
        View.metalBuffer = in.metalBuffer;
        View.type = in.type;
        if (exec_device == ExecutionDevice::METAL) {
            copyGPUinplace(parts, View, k, Execution::Encode);
        } else {
            copyCPUinplace(parts, View, k);
        }
    }
}

static matrix complex_part(const matrix& z, size_t part) {
    if (!is_complex(z.type)) {
        throw std::invalid_argument(part == 0 ? "matrix::real: input must be Complex64" : "matrix::imag: input must be Complex64");
    }
    const_cast<matrix&>(z).update_from_trace();
    matrix view(z.dims, dtype::Float);
    memcpy(view.shape(), z.shape(), z.dims * sizeof(size_m));
    for (uint32_t d = 0; d < z.dims; d++) view.strides()[d] = 2 * z.strides()[d];
    view.total_size = z.total_size;
    view.flags |= NON_OWNERSHIP_FLAG;
    view.flags |= NON_CONTIGUOUS_FLAG;
    view.tape = new ComplexPartPrimitive(z, part);
    return view;
}

matrix matrix::real(const matrix& z) { return complex_part(z, 0); }
matrix matrix::imag(const matrix& z) { return complex_part(z, 1); }

matrix matrix::concat(const std::vector<matrix>& mats, int axis) {
    if (axis < 0) axis+= mats[0].dims;
    matrix output(mats[0].dims, mats[0].type);
    memcpy(output.shape(), mats[0].shape(), sizeof(size_m) * output.dims);
    for (int i = 1; i < mats.size(); i++) {
        output.shape()[axis] += mats[i].shape()[axis];
    }
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    output.tape = new ConcatPrimitive(mats, axis);
    return output;
}

void matrix::concat(const std::vector<matrix>& mats, matrix& output, int axis, ExecutionDevice exec_device) {
#ifdef SAFE_MODE
    assert(mats.size() > 0 && "concat: empty input vector");
    assert(axis >= 0 && axis < mats[0].dims && "concat: axis out of bounds");
    
    for (int i = 1; i < mats.size(); i++) {
        assert(mats[i].dims == mats[0].dims && "concat: all inputs must have same ndim");
        assert(mats[i].type == mats[0].type && "concat: all inputs must have same dtype");
        for (int d = 0; d < mats[0].dims; d++) {
            if (d == axis) continue;
            assert(mats[i].shape()[d] == mats[0].shape()[d] && "concat: shape mismatch on non-axis dim");
        }
    }
#endif
    
    
    matrix View(output.dims, output.type);
    View.flags |= NON_OWNERSHIP_FLAG;
    View.flags |= NON_CONTIGUOUS_FLAG;
    View.flags |= NON_CONTIGUOUS_FLAG;
    size_m prev_outaxis_shape = output.shape()[axis];
    size_m prev_out_size = output.total_size;
    size_m offset = 0;
    if (exec_device == ExecutionDevice::METAL) {
        for (int i = 0; i < mats.size(); i++) {
            View.set_array_desc(mats[i].array_desc);
            View.total_size = mats[i].total_size;
            View.buffer = mats[i].buffer;
            View.metalBuffer = mats[i].metalBuffer;
            View.type = mats[i].type;
            output.shape()[axis] = View.shape()[axis];
            output.total_size = View.total_size;
            copyGPUinplace(output, View, offset, Execution::Encode);
            offset += View.accumul(axis, output.dims);
        }
    } else {
        for (int i = 0; i < mats.size(); i++) {
            View.set_array_desc(mats[i].array_desc);
            View.total_size = mats[i].total_size;
            View.buffer = mats[i].buffer;
            View.metalBuffer = mats[i].metalBuffer;
            View.type = mats[i].type;
            output.shape()[axis] = View.shape()[axis];
            output.total_size = View.total_size;
            copyCPUinplace(output, View, offset);
            offset += View.accumul(axis, output.dims);
        }
    }
    
    output.shape()[axis] = prev_outaxis_shape;
    output.total_size = prev_out_size;
    output.flags &= ~NON_CONTIGUOUS_FLAG;
}

void matrix::SumNoRed(matrix& output, int axis, EvalType eval_type) {
    if (dims == 0) {
        if (eval_type == EvalType::EVAL_AUTO) {
            output.total_size = 1;
            // Reusing SumPrimitive is perfect here so the autograd tape still connects
            output.tape = new SumPrimitive(*this, axis, true);
        } else {
            // The mathematical sum of a scalar is just the scalar itself.
            // Copy the single element natively on the GPU without a sum kernel.
            copyGPUinplace(output, *this, 0, Execution::Encode);
        }
        return;
    }
    if (eval_type == EvalType::EVAL_AUTO) {
        if (axis < 0){
            axis += dims;
        }
        if ((dims-1 < axis)) {
            std::cerr << "MatrixH: Axis should not excede Dims of " << dims << "\n";
            throw;
        }
        
        
        if (!GlobalGPUManager.SumInit[(int)type]) {
            GlobalGPUManager.initSum_All((int)type);
        }
        
        memcpy(output.shape(), shape(), dims * sizeof(size_m));
        output.shape()[axis] = 1;
        output.total_size = output.accumul(0, dims);
        output.calcStrides();
        output.tape = new SumPrimitive(*this, axis, true);
        return;
    }
        
    size_m ElStride = accumul(axis+1, dims);

    size_m noOfOpp = shape()[axis];
    
    size_m axisStride;
    if (axis != dims-1) {
        axisStride = 1;
    }
    else {
        axisStride = shape()[axis];
    }
    

//    std::cout << "AxStride: " << axisStride << " ElStride: " << ElStride << " noOfOpp: " << noOfOpp << "\n";
//    printArray(inputStrides, dims-1);
//    printArray(maskedStrides, dims-1);

    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

    auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
    auto _dispatchExecutionSize =  MTLSizeMake(output.total_size, 1, 1);

    size_t outputDims = dims -1;
    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    
    [commandEncoder setBytes:&axisStride length: sizeof(size_m) atIndex:2];
    [commandEncoder setBytes:&ElStride length: sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:4];
    if (dims > 1) {
        size_m inputStrides[dims-1];
        size_t acc = 1;
        for (int i = dims-2; i >= 0; i--) {
            inputStrides[i] = acc;
            acc *= output.shape()[i];
        }

        size_m maskedStrides[dims-1];
        memcpy(maskedStrides, inputStrides, sizeof(size_m) * (dims-1));

        acc = 1;
        for (int i = 0; i < axis; i++) {
            maskedStrides[i] *= shape()[axis];
        }
        [commandEncoder setBytes:&inputStrides length: (dims-1) * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&maskedStrides length: (dims-1)* sizeof(size_m) atIndex:6];
    } else {
        size_m inpandmaskedStrides = 1;
        [commandEncoder setBytes:&inpandmaskedStrides length: sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&inpandmaskedStrides length:sizeof(size_m) atIndex:6];
    }
    [commandEncoder setBytes:&outputDims length:  sizeof(size_m) atIndex:7];
    [commandEncoder setComputePipelineState:GlobalGPUManager.SumComputeState[(int)type]];
    [commandEncoder dispatchThreads:_dispatchExecutionSize
              threadsPerThreadgroup:_threadsPerThreadgroup];

}

void matrix::sum_legacy(matrix& output, int axis, bool keepdims, EvalType eval_type) {
    if (!GlobalGPUManager.SumInit[(int)type]) {
        GlobalGPUManager.initSum_All((int)type);
    }
    
    if (dims == 0) {
        if (eval_type == EvalType::EVAL_AUTO) {
            output.total_size = 1;
            // Reusing SumPrimitive is perfect here so the autograd tape still connects
            output.tape = new SumPrimitive(*this, axis, keepdims);
        } else {
            // The mathematical sum of a scalar is just the scalar itself.
            // Copy the single element natively on the GPU without a sum kernel.
            copyGPUinplace(output, *this, 0, Execution::Encode);
        }
        return;
    }
    
    if (eval_type == EvalType::EVAL_AUTO) {
        if (axis < 0){
            axis += dims;
        }
        if ((dims-1 < axis)) {
            std::cerr << "MatrixH: Axis should not excede Dims of " << dims << "\n";
            throw;
        }
        
        

        if (!keepdims) {
            memcpy(output.shape(), shape(), axis * sizeof(size_m));
            memcpy(output.shape() + axis, shape() + axis + 1, (dims-axis) * sizeof(size_m));
            output.total_size = output.accumul(0, dims-1);
        } else {
            memcpy(output.shape(), shape(), dims * sizeof(size_m));
            output.shape()[axis] = 1;
            output.total_size = output.accumul(0, dims);
        }
        output.calcStrides();
        output.tape = new SumPrimitive(*this, axis, false);
        return;
    }
    
    size_m ElStride = (size_m)accumul(axis+1, dims);

    size_m noOfOpp = shape()[axis];
    size_m axisStride;
    if (axis != dims-1) {
        axisStride = 1;
    }
    else {
        axisStride = shape()[axis];
    }


//    std::cout << "AxStride: " << axisStride << " ElStride: " << ElStride << " noOfOpp: " << noOfOpp << "\n";
//    printArray(inputStrides, dims-1);
//    printArray(maskedStrides, dims-1);

    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

    auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
    auto _dispatchExecutionSize =  MTLSizeMake(output.total_size, 1, 1);

    size_t outputDims = dims - 1;
    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    
    [commandEncoder setBytes:&axisStride length: sizeof(size_m) atIndex:2];
    [commandEncoder setBytes:&ElStride length: sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:4];
    if (dims > 1) {
        size_m inputStrides[dims-1];
        size_t acc = 1;
        for (int i = dims-2; i >= 0; i--) {
            inputStrides[i] = acc;
            acc *= output.shape()[i];
        }

        size_m maskedStrides[dims-1];
        memcpy(maskedStrides, inputStrides, sizeof(size_m) * (dims-1));

        acc = 1;
        for (int i = 0; i < axis; i++) {
            maskedStrides[i] *= shape()[axis];
        }
        [commandEncoder setBytes:&inputStrides length: (dims-1) * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&maskedStrides length: (dims-1)* sizeof(size_m) atIndex:6];
    } else {
        size_m inpandmaskedStrides = 1;
        [commandEncoder setBytes:&inpandmaskedStrides length: sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&inpandmaskedStrides length:sizeof(size_m) atIndex:6];
    }
    [commandEncoder setBytes:&outputDims length:  sizeof(size_m) atIndex:7];
    [commandEncoder setComputePipelineState:GlobalGPUManager.SumComputeState[(int)type]];
    [commandEncoder dispatchThreads:_dispatchExecutionSize
              threadsPerThreadgroup:_threadsPerThreadgroup];

}

matrix matrix::sum_legacy(int axis, bool keepdims) {
    if (dims == 0) {
        matrix output(0, type); // Summing a scalar yields a scalar
        sum_legacy(output, axis, keepdims);
        return output;
    }
    int outputDims = keepdims ? dims : dims-1;
    matrix output(outputDims, type);
    sum_legacy(output, axis, keepdims);
    return output;
}

matrix matrix::unbroadcast_shape(const size_m* target_shape, int target_dims) const {
    matrix result = *this;
    int rank_diff = dims - target_dims;
    
    if (rank_diff > 0) {
        result = result.sum(0, rank_diff - 1, false);
    }
    
    for (int i = 0; i < target_dims; i++) {
        if (target_shape[i] == 1 && result.shape()[i] != 1) {
            matrix summed(result.dims, result.type);
            result.SumNoRed(summed, i);
            result = summed;
        }
    }
    
    return result;
}


// conv1d/2d/3d keep the MLX/JAX-style scalar API and forward to matrix::conv, so the
// output-shape math and the argument checks live in one place. eval still picks the
// 1D/2D/3D kernel from input.dims.
matrix matrix::conv1d(const matrix& input, const matrix& kernel, int stride, int padding, int dilation, int groups, int input_dilation, bool flip) {
    // input shape [batch, X, channels]
    // kernel shape [out_channel, x, in_channel]
    // output shape [batch, X' , out_channel]
    // in_channel = channels/groups
    if (input.dims != 3) {
        throw std::invalid_argument("conv1d: input must be [batch, X, channels], got " + std::to_string(input.dims) + " dims");
    }
    return conv(input, kernel, {stride}, {padding}, {dilation}, {input_dilation}, groups, flip);
}

matrix matrix::conv2d(const matrix& input, const matrix& kernel, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int groups, int input_dilation_h, int input_dilation_w, bool flip) {
    // input shape [batch, H, W, channels]
    // kernel shape [out_channel, h, w, in_channel]
    // output shape [batch, H', W', out_channel]
    // in_channel = channels/groups
    if (input.dims != 4) {
        throw std::invalid_argument("conv2d: input must be [batch, H, W, channels], got " + std::to_string(input.dims) + " dims");
    }
    return conv(input, kernel, {stride_h, stride_w}, {pad_h, pad_w}, {dilation_h, dilation_w}, {input_dilation_h, input_dilation_w}, groups, flip);
}

matrix matrix::conv3d(const matrix& input, const matrix& kernel, int stride_d, int stride_h, int stride_w, int pad_d, int pad_h, int pad_w, int dilation_d, int dilation_h, int dilation_w, int groups, int input_dilation_d, int input_dilation_h, int input_dilation_w, bool flip) {
    // input shape [batch, D, H, W, channels]
    // kernel shape [out_channel, d, h, w, in_channel]
    // output shape [batch, D', H', W', out_channel]
    // in_channel = channels/groups
    if (input.dims != 5) {
        throw std::invalid_argument("conv3d: input must be [batch, D, H, W, channels], got " + std::to_string(input.dims) + " dims");
    }
    return conv(input, kernel, {stride_d, stride_h, stride_w}, {pad_d, pad_h, pad_w}, {dilation_d, dilation_h, dilation_w}, {input_dilation_d, input_dilation_h, input_dilation_w}, groups, flip);
}

void matrix::conv1d_gpu(const matrix& kernel, matrix& output) {
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    int typeCode = (int)type;
    if (!GlobalGPUManager.Conv1dInit[typeCode]) {
        GlobalGPUManager.initConv1d(typeCode);
    }
    [commandEncoder setComputePipelineState:GlobalGPUManager.Conv1dComputeState[typeCode]];
    
    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, kernel, 2);
    
    [commandEncoder setBytes:this->shape() length:this->dims * sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:kernel.shape() length:kernel.dims * sizeof(size_m) atIndex:4];
    [commandEncoder setBytes:output.shape() length:output.dims * sizeof(size_m) atIndex:5];
    
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    [commandEncoder setBytes:prim->padding.data() length:prim->padding.size() * sizeof(int) atIndex:6];
    [commandEncoder setBytes:prim->stride.data() length:prim->stride.size() * sizeof(int) atIndex:7];
    [commandEncoder setBytes:prim->dilation_rhs.data() length:prim->dilation_rhs.size() * sizeof(int) atIndex:8];
    [commandEncoder setBytes:prim->dilation_lhs.data() length:prim->dilation_lhs.size() * sizeof(int) atIndex:15];
    [commandEncoder setBytes:&prim->flip length:sizeof(int) atIndex:16];
    [commandEncoder setBytes:&prim->groups length:sizeof(int) atIndex:9];
    
    [commandEncoder setBytes:this->strides() length:this->dims * sizeof(size_m) atIndex:10];
    [commandEncoder setBytes:kernel.strides() length:kernel.dims * sizeof(size_m) atIndex:11];
    [commandEncoder setBytes:output.strides() length:output.dims * sizeof(size_m) atIndex:12];
    
    auto max_threads = [GlobalGPUManager.Conv1dComputeState[typeCode] maxTotalThreadsPerThreadgroup];
    NSUInteger w = MIN(16, max_threads);
    NSUInteger h = MIN(16, max_threads / w);
    auto _dispatchExecutionSize = MTLSizeMake(output.shape()[2], output.shape()[1], output.shape()[0]);
    auto _threadsPerThreadgroup = MTLSizeMake(w, h, 1);
    
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

void matrix::conv2d_gpu(const matrix& kernel, matrix& output) {
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    int typeCode = (int)type;
    if (!GlobalGPUManager.Conv2dInit[typeCode]) {
        GlobalGPUManager.initConv2d(typeCode);
    }
    [commandEncoder setComputePipelineState:GlobalGPUManager.Conv2dComputeState[typeCode]];
    
    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, kernel, 2);
    
    [commandEncoder setBytes:this->shape() length:this->dims * sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:kernel.shape() length:kernel.dims * sizeof(size_m) atIndex:4];
    [commandEncoder setBytes:output.shape() length:output.dims * sizeof(size_m) atIndex:5];
    
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    [commandEncoder setBytes:prim->padding.data() length:prim->padding.size() * sizeof(int) atIndex:6];
    [commandEncoder setBytes:prim->stride.data() length:prim->stride.size() * sizeof(int) atIndex:7];
    [commandEncoder setBytes:prim->dilation_rhs.data() length:prim->dilation_rhs.size() * sizeof(int) atIndex:8];
    [commandEncoder setBytes:prim->dilation_lhs.data() length:prim->dilation_lhs.size() * sizeof(int) atIndex:15];
    [commandEncoder setBytes:&prim->flip length:sizeof(int) atIndex:16];
    [commandEncoder setBytes:&prim->groups length:sizeof(int) atIndex:9];
    
    [commandEncoder setBytes:this->strides() length:this->dims * sizeof(size_m) atIndex:10];
    [commandEncoder setBytes:kernel.strides() length:kernel.dims * sizeof(size_m) atIndex:11];
    [commandEncoder setBytes:output.strides() length:output.dims * sizeof(size_m) atIndex:12];
    
    auto max_threads = [GlobalGPUManager.Conv2dComputeState[typeCode] maxTotalThreadsPerThreadgroup];
    NSUInteger w = MIN(16, max_threads);
    NSUInteger h = MIN(16, max_threads / w);
    auto _dispatchExecutionSize = MTLSizeMake(output.shape()[3], output.shape()[2], output.shape()[1] * output.shape()[0]);
    auto _threadsPerThreadgroup = MTLSizeMake(w, h, 1);
    
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

void matrix::conv3d_gpu(const matrix& kernel, matrix& output) {
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    int typeCode = (int)type;
    if (!GlobalGPUManager.Conv3dInit[typeCode]) {
        GlobalGPUManager.initConv3d(typeCode);
    }
    [commandEncoder setComputePipelineState:GlobalGPUManager.Conv3dComputeState[typeCode]];
    
    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, kernel, 2);
    
    [commandEncoder setBytes:this->shape() length:this->dims * sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:kernel.shape() length:kernel.dims * sizeof(size_m) atIndex:4];
    [commandEncoder setBytes:output.shape() length:output.dims * sizeof(size_m) atIndex:5];
    
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    // the kernel takes int3, which is 16 bytes (padded to 4 ints), not 3 * sizeof(int)
    simd_int3 pad = {prim->padding[0], prim->padding[1], prim->padding[2]};
    simd_int3 stride = {prim->stride[0], prim->stride[1], prim->stride[2]};
    simd_int3 dilation = {prim->dilation_rhs[0], prim->dilation_rhs[1], prim->dilation_rhs[2]};
    [commandEncoder setBytes:&pad length:sizeof(simd_int3) atIndex:6];
    [commandEncoder setBytes:&stride length:sizeof(simd_int3) atIndex:7];
    [commandEncoder setBytes:&dilation length:sizeof(simd_int3) atIndex:8];
    simd_int3 dilation_lhs = {prim->dilation_lhs[0], prim->dilation_lhs[1], prim->dilation_lhs[2]};
    [commandEncoder setBytes:&dilation_lhs length:sizeof(simd_int3) atIndex:15];
    [commandEncoder setBytes:&prim->flip length:sizeof(int) atIndex:16];
    [commandEncoder setBytes:&prim->groups length:sizeof(int) atIndex:9];
    
    [commandEncoder setBytes:this->strides() length:this->dims * sizeof(size_m) atIndex:10];
    [commandEncoder setBytes:kernel.strides() length:kernel.dims * sizeof(size_m) atIndex:11];
    [commandEncoder setBytes:output.strides() length:output.dims * sizeof(size_m) atIndex:12];
    
    // GID: [Out_C, Out_W, [Batch, Out_D, Out_H]], what the kernel decodes
    auto max_threads = [GlobalGPUManager.Conv3dComputeState[typeCode] maxTotalThreadsPerThreadgroup];
    NSUInteger w = MIN(16, max_threads);
    NSUInteger h = MIN(16, max_threads / w);
    auto _dispatchExecutionSize = MTLSizeMake(output.shape()[4], output.shape()[3], output.shape()[0] * output.shape()[1] * output.shape()[2]);
    auto _threadsPerThreadgroup = MTLSizeMake(w, h, 1);
    
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

// CPU twins of the ConvolutionND.metal kernels: same body, the grid becomes for loops.
void matrix::conv1d_cpu(const matrix& kernel, matrix& output) const {
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    const size_m* in_shape = shape();
    const size_m* kernel_shape = kernel.shape();
    const size_m* out_shape = output.shape();
    const size_m* in_strides = strides();
    const size_m* kernel_strides = kernel.strides();
    const size_m* out_strides = output.strides();
    int groups = prim->groups;

    int batch_size = in_shape[0];
    int dilation_lhs_l = prim->dilation_lhs[0];
    int in_l = (in_shape[1] - 1) * dilation_lhs_l + 1; // dialated input length

    int out_c = out_shape[2];
    int out_l = out_shape[1];

    int k_l = kernel_shape[1];
    int in_c_per_group = kernel_shape[2];

    int pad_l = prim->padding[0];
    int stride_l = prim->stride[0];
    int dilation_l = prim->dilation_rhs[0];
    int flip = prim->flip;

    dispatch_type(output.type, output.buffer, [&](auto* outMat) {
        using T = std::remove_pointer_t<decltype(outMat)>;
        const T* inMat = (const T*)buffer;
        const T* Kernel = (const T*)kernel.buffer;

        // GID: [Batch, X, Out_C]
        for (int b = 0; b < batch_size; b++) {
            for (int out_x = 0; out_x < out_l; out_x++) {
                for (int oc = 0; oc < out_c; oc++) {
                    int in_virtually_paddex_x = (out_x) * stride_l + dilation_l * (k_l/2);
                    int in_x = in_virtually_paddex_x - pad_l;

                    int group_idx = oc / (out_c / groups);
                    int in_c_start = group_idx * in_c_per_group;

                    T sum = 0;

                    for (int i = 0; i < k_l; i++) {
                        int offset = (i - (k_l / 2)) * dilation_l;
                        int in_x_ = (in_x + offset) / dilation_lhs_l; // in non dialated input space
                        if (in_x + offset < 0 || in_x + offset >= in_l || in_x + offset != in_x_ * dilation_lhs_l) continue;

                        int ki = flip ? (k_l - 1 - i) : i; // flip reads the kernel back to front; the sample position stays i
                        for (int j = 0; j < in_c_per_group; j++) {
                            sum += Kernel[oc * kernel_strides[0] + ki * kernel_strides[1] + j * kernel_strides[2]] * inMat[b * in_strides[0] + in_strides[1] * (in_x_) + (in_c_start + j) * in_strides[2]];
                        }
                    }

                    outMat[b * out_strides[0] + out_x * out_strides[1] + oc * out_strides[2]] = sum;
                }
            }
        }
    });
}

void matrix::conv2d_cpu(const matrix& kernel, matrix& output) const {
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    const size_m* in_shape = shape();
    const size_m* kernel_shape = kernel.shape();
    const size_m* out_shape = output.shape();
    const size_m* in_strides = strides();
    const size_m* kernel_strides = kernel.strides();
    const size_m* out_strides = output.strides();
    int groups = prim->groups;

    int dilation_lhs_h = prim->dilation_lhs[0], dilation_lhs_w = prim->dilation_lhs[1];
    int in_h = (in_shape[1] - 1) * dilation_lhs_h + 1; // dialated input height
    int in_w = (in_shape[2] - 1) * dilation_lhs_w + 1; // dialated input width
    int out_c = out_shape[3];
    int out_w = out_shape[2];
    int out_h = out_shape[1];

    int k_h = kernel_shape[1];
    int k_w = kernel_shape[2];
    int in_c_per_group = kernel_shape[3];

    int pad_h = prim->padding[0], pad_w = prim->padding[1];
    int stride_h = prim->stride[0], stride_w = prim->stride[1];
    int dilation_h = prim->dilation_rhs[0], dilation_w = prim->dilation_rhs[1];
    int flip = prim->flip;

    dispatch_type(output.type, output.buffer, [&](auto* outMat) {
        using T = std::remove_pointer_t<decltype(outMat)>;
        const T* inMat = (const T*)buffer;
        const T* Kernel = (const T*)kernel.buffer;

        // GID: [[Batch, Out_H], Out_W, Out_C]
        for (int bh = 0; bh < (int)(out_shape[0] * out_h); bh++) {
            int b = bh / out_h;
            int out_x = bh % out_h;
            for (int out_y = 0; out_y < out_w; out_y++) {
                for (int oc = 0; oc < out_c; oc++) {
                    int group_idx = oc / (out_c / groups);
                    int in_c_start = group_idx * in_c_per_group;

                    int in_x = out_x * stride_h + dilation_h * (k_h / 2) - pad_h;
                    int in_y = out_y * stride_w + dilation_w * (k_w / 2) - pad_w;

                    int in_base_offset = b * in_strides[0] + in_c_start * in_strides[3];
                    int kernel_base_offset = oc * kernel_strides[0];

                    T sum = 0;
                    for (int i = 0; i < k_h; i++) {
                        for (int j = 0; j < k_w; j++) {
                            int sample_x = in_x + (i - k_h / 2) * dilation_h;
                            int sample_y = in_y + (j - k_w / 2) * dilation_w;
                            int sample_x_ = sample_x / dilation_lhs_h; // in non dialated input space
                            int sample_y_ = sample_y / dilation_lhs_w;

                            if (sample_x < 0 || sample_x >= in_h || sample_y < 0 || sample_y >= in_w || sample_x != sample_x_ * dilation_lhs_h || sample_y != sample_y_ * dilation_lhs_w) continue;

                            int ki = flip ? (k_h - 1 - i) : i; // flip reads the kernel back to front; the sample position stays (i, j)
                            int kj = flip ? (k_w - 1 - j) : j;
                            int k_spatial_offset = ki * kernel_strides[1] + kj * kernel_strides[2];
                            int in_spatial_offset = sample_x_ * in_strides[1] + sample_y_ * in_strides[2];

                            for (int c = 0; c < in_c_per_group; c++) {
                                sum += Kernel[kernel_base_offset + k_spatial_offset + c * kernel_strides[3]] * inMat[in_base_offset + in_spatial_offset + c * in_strides[3]];
                            }
                        }
                    }

                    outMat[out_strides[0] * b + out_strides[1] * out_x + out_strides[2] * out_y + out_strides[3] * oc] = sum;
                }
            }
        }
    });
}

void matrix::conv3d_cpu(const matrix& kernel, matrix& output) const {
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    const size_m* in_shape = shape();
    const size_m* kernel_shape = kernel.shape();
    const size_m* out_shape = output.shape();
    const size_m* in_strides = strides();
    const size_m* kernel_strides = kernel.strides();
    const size_m* out_strides = output.strides();
    int groups = prim->groups;

    int batch_size = in_shape[0];
    int dilation_lhs_d = prim->dilation_lhs[0], dilation_lhs_h = prim->dilation_lhs[1], dilation_lhs_w = prim->dilation_lhs[2];
    int in_d = (in_shape[1] - 1) * dilation_lhs_d + 1; // dialated input depth
    int in_h = (in_shape[2] - 1) * dilation_lhs_h + 1; // dialated input height
    int in_w = (in_shape[3] - 1) * dilation_lhs_w + 1; // dialated input width

    int out_c = out_shape[4];
    int out_w = out_shape[3];
    int out_h = out_shape[2];
    int out_d = out_shape[1];

    int k_d = kernel_shape[1];
    int k_h = kernel_shape[2];
    int k_w = kernel_shape[3];
    int in_c_per_group = kernel_shape[4];

    int pad_d = prim->padding[0], pad_h = prim->padding[1], pad_w = prim->padding[2];
    int stride_d = prim->stride[0], stride_h = prim->stride[1], stride_w = prim->stride[2];
    int dilation_d = prim->dilation_rhs[0], dilation_h = prim->dilation_rhs[1], dilation_w = prim->dilation_rhs[2];
    int flip = prim->flip;

    dispatch_type(output.type, output.buffer, [&](auto* outMat) {
        using T = std::remove_pointer_t<decltype(outMat)>;
        const T* inMat = (const T*)buffer;
        const T* Kernel = (const T*)kernel.buffer;

        // GID: [Out_C, Out_W, [Batch, Out_D, Out_H]]
        for (int rem0 = 0; rem0 < batch_size * out_d * out_h; rem0++) {
            int rem = rem0;
            int out_h_idx = rem % out_h;
            rem /= out_h;
            int out_d_idx = rem % out_d;
            int b = rem / out_d;
            for (int out_w_idx = 0; out_w_idx < out_w; out_w_idx++) {
                for (int oc = 0; oc < out_c; oc++) {
                    int group_idx = oc / (out_c / groups);
                    int in_c_start = group_idx * in_c_per_group;

                    int in_x = out_d_idx * stride_d + dilation_d * (k_d / 2) - pad_d;
                    int in_y = out_h_idx * stride_h + dilation_h * (k_h / 2) - pad_h;
                    int in_z = out_w_idx * stride_w + dilation_w * (k_w / 2) - pad_w;

                    int in_base_offset = b * in_strides[0] + in_c_start * in_strides[4];
                    int kernel_base_offset = oc * kernel_strides[0];

                    T sum = 0;

                    for (int i = 0; i < k_d; i++) {
                        for (int j = 0; j < k_h; j++) {
                            for (int k = 0; k < k_w; k++) {
                                int sample_x = in_x + (i - k_d / 2) * dilation_d;
                                int sample_y = in_y + (j - k_h / 2) * dilation_h;
                                int sample_z = in_z + (k - k_w / 2) * dilation_w;
                                int sample_x_ = sample_x / dilation_lhs_d; // in non dialated input space
                                int sample_y_ = sample_y / dilation_lhs_h;
                                int sample_z_ = sample_z / dilation_lhs_w;

                                if (sample_x < 0 || sample_x >= in_d || sample_y < 0 || sample_y >= in_h || sample_z < 0 || sample_z >= in_w || sample_x != sample_x_ * dilation_lhs_d || sample_y != sample_y_ * dilation_lhs_h || sample_z != sample_z_ * dilation_lhs_w) continue;

                                int ki = flip ? (k_d - 1 - i) : i; // flip reads the kernel back to front; the sample position stays (i, j, k)
                                int kj = flip ? (k_h - 1 - j) : j;
                                int kk = flip ? (k_w - 1 - k) : k;
                                int k_spatial_offset = ki * kernel_strides[1] + kj * kernel_strides[2] + kk * kernel_strides[3];
                                int in_spatial_offset = sample_x_ * in_strides[1] + sample_y_ * in_strides[2] + sample_z_ * in_strides[3];

                                for (int c = 0; c < in_c_per_group; c++) {
                                    sum += Kernel[kernel_base_offset + k_spatial_offset + c * kernel_strides[4]] * inMat[in_base_offset + in_spatial_offset + c * in_strides[4]];
                                }
                            }
                        }
                    }

                    outMat[out_strides[0] * b + out_strides[1] * out_d_idx + out_strides[2] * out_h_idx + out_strides[3] * out_w_idx + out_strides[4] * oc] = sum;
                }
            }
        }
    });
}

void matrix::unbrodcast(matrix& output, matrix& target) {
    output = unbroadcast_shape(target.shape(), target.dims);
}

matrix matrix::clamp(double min_val, double max_val) const {
    dtype out_type = this->type;
    matrix output(this->dims, out_type);
    memcpy(output.shape(), this->shape(), this->dims * sizeof(size_m));
    output.total_size = this->total_size;
    output.calcStrides();
    
    auto res = collapse_dims(this->shape(), output.strides(), this->strides(), this->dims, INT32_MAX);
    ClampPrimitive* prim = new ClampPrimitive(*this, min_val, max_val);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::clamp(matrix& output, double min_val, double max_val, ExecutionDevice exec_device) const {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    ClampPrimitive* primit = static_cast<ClampPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.ClampInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initClamp_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.ClampComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            if (type == dtype::Float) {
                float min_val_f = (float)min_val;
                float max_val_f = (float)max_val;
                [commandEncoder setBytes:&min_val_f length:sizeof(float) atIndex:4];
                [commandEncoder setBytes:&max_val_f length:sizeof(float) atIndex:5];
            } else if (type == dtype::Int32) {
                int min_val_i = (int)min_val;
                int max_val_i = (int)max_val;
                [commandEncoder setBytes:&min_val_i length:sizeof(int) atIndex:4];
                [commandEncoder setBytes:&max_val_i length:sizeof(int) atIndex:5];
            }
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.ClampComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.ClampComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.ClampComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.ClampComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }
        
        dispatch_type(this->type, (void*)1, [&](auto* dummy) {
            using T = std::decay_t<decltype(*dummy)>;
            T min_t = static_cast<T>(min_val);
            T max_t = static_cast<T>(max_val);
            [commandEncoder setBytes:&min_t length:sizeof(T) atIndex:6];
            [commandEncoder setBytes:&max_t length:sizeof(T) atIndex:7];
        });

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        dispatch_type(this->type, output.buffer, [&](auto* out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            T* in_data = (T*)this->buffer;
            T min_t = static_cast<T>(min_val);
            T max_t = static_cast<T>(max_val);

            if (cdims == 1) {
                for (size_m i = 0; i < res.shape[0]; ++i) {
                    T val = in_data[i * res.stridesB[0]];
                    out_data[i * res.stridesA[0]] = std::max(min_t, std::min(val, max_t));
                }
            } else if (cdims == 2) {
                for (size_m i = 0; i < res.shape[0]; ++i) {
                    for (size_m j = 0; j < res.shape[1]; ++j) {
                        T val = in_data[i * res.stridesB[0] + j * res.stridesB[1]];
                        out_data[i * res.stridesA[0] + j * res.stridesA[1]] = std::max(min_t, std::min(val, max_t));
                    }
                }
            } else if (cdims == 3) {
                for (size_m i = 0; i < res.shape[0]; ++i) {
                    for (size_m j = 0; j < res.shape[1]; ++j) {
                        for (size_m k = 0; k < res.shape[2]; ++k) {
                            T val = in_data[i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2]];
                            out_data[i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2]] = std::max(min_t, std::min(val, max_t));
                        }
                    }
                }
            } else {
                size_m* coords = new size_m[cdims];
                std::fill(coords, coords + cdims, 0);

                for (size_m i = 0; i < output.total_size; ++i) {
                    size_m in_idx = 0;
                    size_m out_idx = 0;
                    for (int d = 0; d < cdims; ++d) {
                        in_idx += coords[d] * res.stridesB[d];
                        out_idx += coords[d] * res.stridesA[d];
                    }
                    
                    T val = in_data[in_idx];
                    out_data[out_idx] = std::max(min_t, std::min(val, max_t));

                    for (int d = cdims - 1; d >= 0; --d) {
                        coords[d]++;
                        if (coords[d] < res.shape[d]) {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                delete[] coords;
            }
        });
    }
}

matrix matrix::abs(const matrix& input) {
    if (is_unsigned(input.type) || input.type == dtype::Bool) {
        return input;
    }

    dtype out_type = input.type;
    matrix output(input.dims, out_type);
    memcpy(output.shape(), input.shape(), input.dims * sizeof(size_m));
    output.total_size = input.total_size;
    output.calcStrides();
    auto res = collapse_dims(input.shape(), output.strides(), input.strides(), input.dims, INT32_MAX);
    AbsPrimitive* prim = new AbsPrimitive(input);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

matrix matrix::log(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    LogPrimitive* prim = new LogPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::log(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    LogPrimitive* primit = static_cast<LogPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.LogInit[typeCode][kernel_code]) {
            GlobalGPUManager.initLog(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.LogComputeState[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.LogComputeState[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.LogComputeState[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.LogComputeState[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.LogComputeState[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping. Unqualified log: elem::log for Float / Float16 / BFloat16, log(complex64) for Complex64.
        auto log_cpu = [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            using elem::log;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = log(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = log(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = log(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = log(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = log(in_data[src_idx]);
                    }
                }
        };
        if (is_complex(type)) log_cpu(static_cast<complex64*>(output.buffer));
        else dispatch_float_type(type, output.buffer, log_cpu);
    }
}
void matrix::abs(matrix& output, ExecutionDevice exec_device) {
    // only for eval_type = execution
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    AbsPrimitive* primit = static_cast<AbsPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.AbsInit[typeCode][kernel_code]) {
            GlobalGPUManager.initAbs(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.AbsComputeState[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.AbsComputeState[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.AbsComputeState[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.AbsComputeState[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.AbsComputeState[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping
        dispatch_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
                // Not std::abs: it's ambiguous for uint32_t, and dispatch_type instantiates every dtype
                // (matrix::abs returns unsigned inputs as-is, so they never get here).
                auto abs_of = [](T v) -> T {
                    if constexpr (std::is_unsigned_v<T>) return v;
                    else return v < T(0) ? T(-v) : v;
                };
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = abs_of(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = abs_of(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = abs_of(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = abs_of(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = abs_of(in_data[src_idx]);
                    }
                }
        });
    }
}


matrix matrix::sin(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    SinPrimitive* prim = new SinPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::sin(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    SinPrimitive* primit = static_cast<SinPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.SinInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initSin_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.SinComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.SinComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.SinComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.SinComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.SinComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping
        dispatch_float_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = elem::sin(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = elem::sin(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = elem::sin(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = elem::sin(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = elem::sin(in_data[src_idx]);
                    }
                }
        });
    }
}

matrix matrix::cos(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    CosPrimitive* prim = new CosPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::cos(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    CosPrimitive* primit = static_cast<CosPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.CosInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initCos_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.CosComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.CosComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.CosComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.CosComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.CosComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping
        dispatch_float_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = elem::cos(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = elem::cos(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = elem::cos(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = elem::cos(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = elem::cos(in_data[src_idx]);
                    }
                }
        });
    }
}

matrix matrix::tan(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    TanPrimitive* prim = new TanPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::tan(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    TanPrimitive* primit = static_cast<TanPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.TanInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initTan_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.TanComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.TanComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.TanComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.TanComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.TanComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping
        dispatch_float_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = elem::tan(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = elem::tan(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = elem::tan(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = elem::tan(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = elem::tan(in_data[src_idx]);
                    }
                }
        });
    }
}

matrix matrix::tanh(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    TanhPrimitive* prim = new TanhPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::tanh(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    TanhPrimitive* primit = static_cast<TanhPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.TanhInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initTanh_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.TanhComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.TanhComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.TanhComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.TanhComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.TanhComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping
        dispatch_float_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = elem::tanh(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = elem::tanh(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = elem::tanh(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = elem::tanh(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = elem::tanh(in_data[src_idx]);
                    }
                }
        });
    }
}

matrix matrix::sqrt(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    SqrtPrimitive* prim = new SqrtPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::sqrt(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    SqrtPrimitive* primit = static_cast<SqrtPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.SqrtInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initSqrt_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.SqrtComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.SqrtComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.SqrtComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.SqrtComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.SqrtComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping. Unqualified sqrt: elem::sqrt for Float / Float16 / BFloat16, sqrt(complex64) for Complex64.
        auto sqrt_cpu = [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            using elem::sqrt;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = sqrt(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = sqrt(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = sqrt(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = sqrt(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = sqrt(in_data[src_idx]);
                    }
                }
        };
        if (is_complex(type)) sqrt_cpu(static_cast<complex64*>(output.buffer));
        else dispatch_float_type(type, output.buffer, sqrt_cpu);
    }
}

matrix matrix::exp(const matrix& input) {
    dtype out_type = at_least_float(input.type);
    matrix promoted = (input.type != out_type) ? input.astype(out_type, true) : input;
    matrix output(promoted.dims, promoted.type);
    memcpy(output.shape(), promoted.shape(), promoted.dims * sizeof(size_m));
    output.total_size = promoted.total_size;
    output.calcStrides();
    
    auto res = collapse_dims(promoted.shape(), output.strides(), promoted.strides(), promoted.dims, INT32_MAX);
    ExpPrimitive* prim = new ExpPrimitive(promoted);
    prim->collapsed_dims = res;
    output.tape = prim;
    return output;
}

void matrix::exp(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    ExpPrimitive* primit = static_cast<ExpPrimitive*>(output.tape);
    auto res = primit->collapsed_dims;
    uint32_t cdims = res.out_dims;

    if (exec_device == ExecutionDevice::METAL) {
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        int typeCode = (int)type;
        int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

        if (!GlobalGPUManager.ExpInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initExp_nd(typeCode, kernel_code);
        }

        setBufferOrBytes(commandEncoder, output, 0); // Output destination
        setBufferOrBytes(commandEncoder, *this, 1); // Input is the normal contiguous/strided source
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        id<MTLComputePipelineState> pipeline = nil;
        if (cdims == 0) {
            pipeline = GlobalGPUManager.ExpComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            pipeline = GlobalGPUManager.ExpComputeState_nd[typeCode][0];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            pipeline = GlobalGPUManager.ExpComputeState_nd[typeCode][1];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:2 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:2 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            pipeline = GlobalGPUManager.ExpComputeState_nd[typeCode][2];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:3 * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:3 * sizeof(size_m) atIndex:3];
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            pipeline = GlobalGPUManager.ExpComputeState_nd[typeCode][3];
            [commandEncoder setComputePipelineState:pipeline];
            [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:2];
            [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:5];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }

        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        // CPU fallback mapping
        dispatch_float_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
                T* in_data = (T*)buffer;
                if (cdims == 0) {
                    out_data[0] = elem::exp(in_data[0]);
                } else if (cdims == 1) {
                    size_m out_stride = res.stridesA[0];
                    size_m in_stride = res.stridesB[0];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        out_data[i * out_stride] = elem::exp(in_data[i * in_stride]);
                    }
                } else if (cdims == 2) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            out_data[i * out_stride0 + j * out_stride1] = elem::exp(in_data[i * in_stride0 + j * in_stride1]);
                        }
                    }
                } else if (cdims == 3) {
                    size_m out_stride0 = res.stridesA[0];
                    size_m out_stride1 = res.stridesA[1];
                    size_m out_stride2 = res.stridesA[2];
                    size_m in_stride0 = res.stridesB[0];
                    size_m in_stride1 = res.stridesB[1];
                    size_m in_stride2 = res.stridesB[2];
                    for (size_m i = 0; i < res.shape[0]; i++) {
                        for (size_m j = 0; j < res.shape[1]; j++) {
                            for (size_m k = 0; k < res.shape[2]; k++) {
                                out_data[i * out_stride0 + j * out_stride1 + k * out_stride2] = elem::exp(in_data[i * in_stride0 + j * in_stride1 + k * in_stride2]);
                            }
                        }
                    }
                } else {
                    for (size_m gid = 0; gid < total_size; gid++) {
                        size_m src_idx = 0;
                        size_m dst_idx = 0;
                        size_m rem = gid;
                        for (int i = cdims - 1; i >= 0; i--) {
                            size_m idx = rem % res.shape[i];
                            src_idx += idx * res.stridesB[i];
                            dst_idx += idx * res.stridesA[i];
                            rem /= res.shape[i];
                        }
                        out_data[dst_idx] = elem::exp(in_data[src_idx]);
                    }
                }
        });
    }
}


matrix matrix::dot(const matrix& b, bool transposeB, bool use_gemm) {
    assert(this->dims >= 2 && b.dims >= 2 && "matrix::dot requires both matrices to be at least 2D");
    const bool gemm_dtype = type == dtype::Float || type == dtype::Float16 || type == dtype::BFloat16;
    if (use_gemm && dims == 2 && b.dims == 2 && type == b.type && gemm_dtype) {
        matrix b_kn = transposeB ? b.T() : b;   // gemm reads B as [K, N] through its strides
        assert(shape()[1] == b_kn.shape()[0] && "dot: inner dimensions differ");
        matrix result(2, type);
        result.shape()[0] = shape()[0];
        result.shape()[1] = b_kn.shape()[1];
        result.calcStrides();
        result.total_size = result.shape()[0] * result.shape()[1];
        result.tape = new GemmPrimitive(*this, b_kn);
        return result;
    }
    // 1. Graph Level Cache-Locality Optimization
    // The backend wants B transposed so it can read it linearly.
    // If the user didn't transpose B, we add a .transpose() node to the DAG!
    matrix b_optimized(b.dims, b.type);
    if (transposeB) {
        b_optimized = b;
    } else {
        std::vector<size_m> axes(b.dims);
        int stop_idx = b.dims >= 2 ? b.dims - 2 : b.dims;
        for (int i = 0; i < stop_idx; ++i) axes[i] = i;
        if (b.dims >= 2) {
            axes[b.dims - 2] = b.dims - 1;
            axes[b.dims - 1] = b.dims - 2;
        }
        b_optimized = b.transpose(axes);
    }
    b_optimized = matrix::contiguous(b_optimized);
    // The backends index A as A[m * K + k] too, so a non-contiguous A (e.g. a transposed
    // view, which the VJP's grad_out^T @ a produces) must be packed the same way as B.
    matrix a_optimized = matrix::contiguous(*this);
    matrix result(std::max(a_optimized.dims, b_optimized.dims), type);
    auto primit = new DotPrimitive(a_optimized, b_optimized);

    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes_matmul(a_optimized.array_desc, b_optimized.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, a_optimized.dims, b_optimized.dims);
    primit->collapsed_dims_3 = collapse_dims_matmul(
            result.shape(),
            primit->desc_a->strides(result.dims),
            primit->desc_b->strides(result.dims),
            result.strides(), result.dims, INT32_MAX);
    // We pass b_optimized to the Primitive.
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

void matrix::dot_cpu(matrix& b_transposed, matrix& result) {
    if (this->dims > 2 || b_transposed.dims > 2) {
        this->batched_dot_cpu(b_transposed, result);
        return;
    }
    // Both 'this' (A) and 'b_transposed' (B) have their inner dimension K contiguous in memory!
    
    int M = this->shape()[0];
    int K = this->shape()[1];
    int N = b_transposed.shape()[0];
    
    dispatch_type(type, result.buffer, [&](auto *C_ptr) {
        using T = std::decay_t<decltype(*C_ptr)>;
        
        T* A_ptr = (T*)this->buffer;
        T* B_ptr = (T*)b_transposed.buffer;

        
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                T sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    // High cache hit rate!
                    sum += A_ptr[m * K + k] * B_ptr[n * K + k];
                }
                C_ptr[m * N + n] = sum;
            }
        }
    });
}

void matrix::batched_dot_cpu(matrix& b_transposed, matrix& result) {
    DotPrimitive* primit = (DotPrimitive*)result.tape;
    CollapsedDims_3& collapsed_desc = primit->collapsed_dims_3;
    
    int out_dims = collapsed_desc.out_dims;
    size_m* shapeR = collapsed_desc.shape;
    size_m* strideA = collapsed_desc.stridesA;
    size_m* strideB = collapsed_desc.stridesB;
    size_m* strideR = collapsed_desc.stridesC;
    
    size_m K = this->shape()[this->dims - 1];
    size_m M = shapeR[out_dims - 2];
    size_m N = shapeR[out_dims - 1];
    
    size_m matmul_size = M * N;
    size_m total_batches = result.total_size / matmul_size;
    
    dispatch_type(type, result.buffer, [&](auto *C_ptr) {
        using T = std::decay_t<decltype(*C_ptr)>;
        T* A_ptr = (T*)this->buffer;
        T* B_ptr = (T*)b_transposed.buffer;
        
        for (size_m batch_idx = 0; batch_idx < total_batches; batch_idx++) {
            size_m GindexA = 0;
            size_m GindexB = 0;
            size_m GindexR = 0;
            
            if (out_dims == 3) {
                GindexA = batch_idx * strideA[0];
                GindexB = batch_idx * strideB[0];
                GindexR = batch_idx * strideR[0];
            } else {
                size_m rem = batch_idx;
                for (int i = out_dims - 3; i >= 0; i--) {
                    size_m dim_index = rem % shapeR[i];
                    GindexA += dim_index * strideA[i];
                    GindexB += dim_index * strideB[i];
                    GindexR += dim_index * strideR[i];
                    rem /= shapeR[i];
                }
            }
            
            for (size_m m = 0; m < M; m++) {
                for (size_m n = 0; n < N; n++) {
                    size_m idxA = GindexA + m * strideA[out_dims - 2];
                    size_m idxB = GindexB + n * strideB[out_dims - 2];
                    size_m idxR = GindexR + m * strideR[out_dims - 2] + n * strideR[out_dims - 1];
                    
                    T sum = 0.0f;
                    for (size_m k = 0; k < K; k++) {
                        sum += A_ptr[idxA + k] * B_ptr[idxB + k];
                    }
                    C_ptr[idxR] = sum;
                }
            }
        }
    });
}

void matrix::dot_gpu(matrix& b_transposed, matrix& result) {
    if (this->dims > 2 || b_transposed.dims > 2) {
        this->batched_dot_gpu(b_transposed, result);
        return;
    }
    
    uint8_t typeCode = static_cast<uint8_t>(type);
    
    if (!GlobalGPUManager.GEMMAInit[typeCode]) {
        GlobalGPUManager.initGEMMA_All(typeCode);
    }
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1); // Tune this for your tiles later
    auto _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
    
    // Bind Buffers
//    [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//    [commandEncoder setBuffer:this->metalBuffer offset:0 atIndex:1];
//    [commandEncoder setBuffer:b_transposed.metalBuffer offset:0 atIndex:2];
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, b_transposed, 2);
    
    // Bind Shapes
    [commandEncoder setBytes:this->shape() length:this->dims * sizeof(size_m) atIndex:3];
    
    // CRITICAL: The shader expects the *original* shape of B [K, N] in buffer 4,
    // but b_transposed.shape is physically [N, K]. We construct [K, N] to satisfy the shader.
    size_m original_shapeB[2] = { b_transposed.shape()[1], b_transposed.shape()[0] };
    [commandEncoder setBytes:original_shapeB length:2 * sizeof(size_m) atIndex:4];
    
    // Use your string lookup or switch statement for the pipeline state here
    [commandEncoder setComputePipelineState:GlobalGPUManager.GEMMAComputeState[typeCode]];
    
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

void matrix::batched_dot_gpu(matrix& b_transposed, matrix& result) {
    uint8_t typeCode = static_cast<uint8_t>(type);
    
    // We expect result.tape to hold the DotPrimitive which already contains collapsed_dims_3
    DotPrimitive* primit = (DotPrimitive*)result.tape;
    CollapsedDims_3& collapsed_desc = primit->collapsed_dims_3;
    
    // Choose Pipeline: 3D if fully collapsed (batch=1 dim, + M, N), otherwise ND
    int spec_idx = (collapsed_desc.out_dims == 3) ? 0 : 1;
    if (!GlobalGPUManager.BatchedMatMulInit[typeCode][spec_idx]) {
        GlobalGPUManager.initBatchedMatMul(typeCode, spec_idx);
    }
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    [commandEncoder setComputePipelineState:GlobalGPUManager.BatchedMatMulComputeState[typeCode][spec_idx]];

    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, b_transposed, 2);
    
    size_t array_len = sizeof(size_m) * collapsed_desc.out_dims;
    [commandEncoder setBytes:collapsed_desc.stridesA length:array_len atIndex:3];
    [commandEncoder setBytes:collapsed_desc.stridesB length:array_len atIndex:4];
    [commandEncoder setBytes:collapsed_desc.stridesC length:array_len atIndex:5];
    
    // K is the innermost dimension of the dot product itself
    size_m k_val = this->shape()[this->dims - 1];
    
    if (spec_idx == 0) { // 3Dgg
        [commandEncoder setBytes:&k_val length:sizeof(size_m) atIndex:6];
    } else { // NDgg
        [commandEncoder setBytes:collapsed_desc.shape length:array_len atIndex:6];
        [commandEncoder setBytes:&k_val length:sizeof(size_m) atIndex:7];
        
        int ndims_val = collapsed_desc.out_dims;
        [commandEncoder setBytes:&ndims_val length:sizeof(int) atIndex:8];
    }
    
    // Calculate Grid: z -> batch, y -> M (row), x -> N (col)
    size_m N_val = collapsed_desc.shape[collapsed_desc.out_dims - 1];
    size_m M_val = collapsed_desc.shape[collapsed_desc.out_dims - 2];
    
    size_m batch_size = 1;
    for (int i = 0; i < collapsed_desc.out_dims - 2; ++i) {
        batch_size *= collapsed_desc.shape[i];
    }
    
    auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
    auto _dispatchExecutionSize = MTLSizeMake(N_val, M_val, batch_size);

    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

void matrix::gemm(matrix& b, matrix& result, ExecutionDevice exec_device) {
    int N = shape()[0], K = shape()[1], M = b.shape()[1];

    if (exec_device == ExecutionDevice::METAL) {
        assert((type == dtype::Float || type == dtype::Float16 || type == dtype::BFloat16) && "simdgroup_matrix takes float, half, bfloat");
        int typeCode = (int)type;
        const size_m *sa = strides(), *sb = b.strides(), *sc = result.strides();

        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        setBufferOrBytes(commandEncoder, result, 0);
        setBufferOrBytes(commandEncoder, *this, 1);
        setBufferOrBytes(commandEncoder, b, 2);

        // New version (GEMM.metal, Fable V4); the prev version's routing is gemm_prev
        using GemmParams = GPUManager::GemmParams;
        GemmParams gp = {(uint32_t)N, (uint32_t)K, (uint32_t)M, sa[0], sa[1], sb[0], sb[1], sc[0], sc[1], 0};
        const uint64_t n = N, k = K, m = M, es = type == dtype::Float ? 4 : 2;
        const uint64_t tiles32 = ((n + 31) / 32) * ((m + 31) / 32);
        // A transposed view loads 4-wide along N, B along M
        const bool ta = sa[1] != 1 && sa[0] == 1, tb = sb[1] != 1 && sb[0] == 1;
        auto& G = GlobalGPUManager;
        // Binds the parameters and `plain`, or its shape-specialised twin `<base>FCGPU_<suffix>` once the shape is hot.
        // `kernel` tells the twins of one dtype apart.
        auto setState = [&](uint32_t kernel, id<MTLComputePipelineState> plain, NSString* base, NSString* suffix) {
            [commandEncoder setBytes:&gp length:sizeof(gp) atIndex:3];
            [commandEncoder setComputePipelineState:G.gemmShapeState(typeCode * 1000 + kernel, gp, plain, [&] {
                return [NSString stringWithFormat:@"%@FCGPU_%@", base, suffix];
            })];
        };

        // GEMV: at most 4 vectors on one side
        if (std::min(n, m) <= 4 && (k >= 128 || std::max(n, m) >= 16384)) {
            const bool al = n >= m;
            const uint64_t L = std::max(n, m), s = std::min(n, m);
            const uint64_t xo = al ? sa[0] : sb[1], xk = al ? sa[1] : sb[0], vk = al ? sb[0] : sa[1];
            NSString* suffix = [NSString stringWithFormat:@"%i", typeCode];
            auto& states = G.GemmGemvComputeState[typeCode];
            if (s == 1 && xk == 1 && vk == 1) {
                // fable_gemv1: one contiguous vector, matrix contiguous along K. lpr lanes share a row pair's K:
                // every lane gets a chunk (hi), about 8192 threads in all (tl), at most four chunks per lane (lo)
                auto pow2ceil = [](uint64_t x) { uint64_t p = 1; while (p < x) p <<= 1; return p; };
                const uint64_t w = 32 / es;
                const uint64_t hi = pow2ceil((k + w - 1) / w), lo = pow2ceil((k + 4 * w - 1) / (4 * w));
                const uint64_t tl = std::max<uint64_t>(8192 / pow2ceil((L + 1) / 2), 1);
                const uint64_t lpr = std::min<uint64_t>(std::max(std::min(hi, tl), lo), 32);
                const uint64_t groups = ((L + 1) / 2 * lpr + 31) / 32;
                // few rows and a long K: the simdgroups of a threadgroup split K
                const uint64_t cap = lpr == 32 ? std::clamp<uint64_t>(k / (128 * w), 1, 32) : 1;
                const uint64_t sg = std::clamp<uint64_t>((512 + groups - 1) / groups, 1, cap);
                if (sg > 1) {
                    [commandEncoder setBytes:&gp length:sizeof(gp) atIndex:3];
                    [commandEncoder setComputePipelineState:G.gemmState(states[2], [@"GemmGemv1SplitGPU_" stringByAppendingString:suffix])];
                } else setState(100, G.gemmState(states[1], [@"GemmGemv1GPU_" stringByAppendingString:suffix]), @"GemmGemv1", suffix);
                [commandEncoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg, 1, 1)];
                return;
            }
            if (s == 1 && xo == 1 && L >= 64) {
                // fable_gemv_axpy: one vector, matrix contiguous along the output. lr lanes share a row read
                setState(101, G.gemmState(states[3], [@"GemmGemvAxpyGPU_" stringByAppendingString:suffix]), @"GemmGemvAxpy", suffix);
                const uint64_t lr = es == 2 ? (L >= 4096 ? 4 : L >= 1024 ? 2 : 1) : (L >= 4096 && k >= 2048 ? 4 : L >= 2048 ? 2 : 1);
                const uint64_t groups = (L + 16 * lr - 1) / (16 * lr);
                const uint64_t want = std::clamp<uint64_t>(((16384 / es) * lr + 2 * L - 1) / (2 * L), 1,
                                                           std::min<uint64_t>(std::max<uint64_t>(k * lr / 512, 1), 16));
                uint64_t sg = 1;
                while (sg * 2 <= want) sg *= 2;
                [commandEncoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg, 1, 1)];
                return;
            }
            // fable_gemv: several vectors or strided operands
            [commandEncoder setBytes:&gp length:sizeof(gp) atIndex:3];
            [commandEncoder setComputePipelineState:G.gemmState(states[0], [@"GemmGemvGPU_" stringByAppendingString:suffix])];
            const bool dot = xk == 1 || xo != 1;   // matrix contiguous along K, else along the output
            uint64_t lpr = 1;                      // dot: lanes sharing one output's K
            while (lpr < (k + 31) / 32 && lpr < 32) lpr <<= 1;
            const uint64_t groups = dot ? (L * lpr + 31) / 32 : (L + 15) / 16;
            const uint64_t target = dot ? 2048 / es : (1024 / es) * std::min<uint64_t>(s, 2);
            const uint64_t cap = std::min<uint64_t>(dot ? (lpr == 32 ? 32 : 1) : 8, (k + 127) / 128);
            const uint64_t sg = std::clamp<uint64_t>((target + groups - 1) / groups, 1, std::max<uint64_t>(cap, 1));
            [commandEncoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg, 1, 1)];
            return;
        }

        // Split-K (fable_splitk + reduce): a small C with a long K can't fill the GPU with tiles, so K is split
        // into S chunks of KC whose float partials are summed in split order (deterministic)
        if (std::min(n, m) > 4 && tiles32 <= 256 && k >= std::max<uint64_t>(512, 8 * tiles32)) {
            const uint64_t s0 = std::clamp<uint64_t>((512 + tiles32 - 1) / tiles32, 1, k / std::clamp<uint64_t>(k / 16, 64, 256));
            gp.kc = (uint32_t)(((k + s0 - 1) / s0 + 15) / 16 * 16);
            const uint64_t splits = (k + gp.kc - 1) / gp.kc;
            [commandEncoder setBuffer:G.gemmPartials(splits * n * m * sizeof(float)) offset:0 atIndex:9];
            NSString* suffix = [NSString stringWithFormat:@"%i_%i%i", typeCode, ta, tb];
            setState(200 + ta * 2 + tb, G.gemmState(G.GemmSplitKComputeState[typeCode][ta * 2 + tb], [@"GemmSplitKGPU_" stringByAppendingString:suffix]),
                     @"GemmSplitK", suffix);
            [commandEncoder dispatchThreadgroups:MTLSizeMake((m + 31) / 32, (n + 31) / 32, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            // Same serial encoder: Metal's hazard tracking orders the reduce after pass 1
            suffix = [NSString stringWithFormat:@"%i", typeCode];
            setState(204, G.gemmState(G.GemmSplitKReduceComputeState[typeCode], [@"GemmSplitKReduceGPU_" stringByAppendingString:suffix]),
                     @"GemmSplitKReduce", suffix);
            [commandEncoder dispatchThreadgroups:MTLSizeMake((n * m + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }

        // Dispatch table (GEMM.metal fable_v2_gemm): every config is a 32x32 tile.
        //   0: 1 simdgroup, TK 8    1: 4 simdgroups, TK 16 / 32    2: 2 simdgroups, TK 16 / 32   (float / 2-byte types)
        struct GemmConfig { uint64_t threads, tk4, tk2; };
        static constexpr GemmConfig kGemmConfigs[] = {{32, 8, 8}, {128, 16, 32}, {64, 16, 32}};
        // The 4-simdgroup tile fills an under-filled GPU best (to 640x640 float, 768x768 2-byte), then the
        // 2-simdgroup tile; float past 1536x1536 with K >= 256 goes back to the 1-simdgroup tile (measured, M4 Max)
        const int cfg = tiles32 <= (es == 2 ? 576 : 400) ? 1 : (es == 2 || tiles32 <= 2304 || k < 256) ? 2 : 0;
        const GemmConfig& g = kGemmConfigs[cfg];
        const uint64_t tk = es == 4 ? g.tk4 : g.tk2;
        // Aligned kernels move an untransposed 2-byte operand as raw 16-byte words, so its chunks must be 4-byte
        // aligned: even row stride and a buffer offset that is a multiple of 4
        const NSUInteger offA = metalBuffer ? (uint8_t*)buffer - (uint8_t*)[metalBuffer contents] : 0;
        const NSUInteger offB = b.metalBuffer ? (uint8_t*)b.buffer - (uint8_t*)[b.metalBuffer contents] : 0;
        const bool raw = es == 4 || ((ta || (sa[0] % 2 == 0 && offA % 4 == 0)) && (tb || (sb[0] % 2 == 0 && offB % 4 == 0)));
        // aligned drops every bounds check
        const bool aligned = N % 32 == 0 && M % 32 == 0 && K % tk == 0 && sc[1] == 1 &&
                             (ta || sa[1] == 1) && (tb || sb[1] == 1) && raw;
        const int variant = cfg * 8 + ta * 4 + tb * 2 + aligned;
        NSString* suffix = [NSString stringWithFormat:@"%i_%i%i%i%i", typeCode, cfg, ta, tb, aligned];
        setState(variant, G.gemmState(G.GemmComputeState[typeCode][variant], [@"GemmGPU_" stringByAppendingString:suffix]), @"Gemm", suffix);
        // One threadgroup per tile; 8-row-tile swizzle once there are 8 row tiles
        const uint64_t tilesM = (m + 31) / 32, tilesN = (n + 31) / 32;
        const uint64_t swz = tilesN >= 8 ? 3 : 0;
        [commandEncoder dispatchThreadgroups:MTLSizeMake(tilesM << swz, (tilesN + (1 << swz) - 1) >> swz, 1)
                       threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
        return;
    }

    const size_m* sa = strides();
    const size_m* sb = b.strides();
    const size_m* sc = result.strides();
    // Row of C at a time, walking B's rows (contiguous for a row-major B); float sums for half / bfloat, like the GPU
    dispatch_type(type, result.buffer, [&](auto* C) {
        using T = std::decay_t<decltype(*C)>;
        using Acc = std::conditional_t<std::is_integral_v<T>, T, float>;
        const T* A = (const T*)buffer;
        const T* B = (const T*)b.buffer;
        std::unique_ptr<Acc[]> row(new Acc[M]);   // not std::vector: vector<bool> has no element references
        for (int n = 0; n < N; n++) {
            std::fill(row.get(), row.get() + M, Acc(0));
            for (int k = 0; k < K; k++) {
                const Acc a = Acc(A[n * sa[0] + k * sa[1]]);
                const T* Bk = B + k * sb[0];
                for (int m = 0; m < M; m++) row[m] += a * Acc(Bk[m * sb[1]]);
            }
            for (int m = 0; m < M; m++) C[n * sc[0] + m * sc[1]] = T(row[m]);
        }
    });
}

// Prev version of gemm's Metal branch (GEMM_prev.metal, Fable V2 routing), kept to compare against the new version.
void matrix::gemm_prev(matrix& b, matrix& result) {
    int N = shape()[0], K = shape()[1], M = b.shape()[1];
    assert((type == dtype::Float || type == dtype::Float16 || type == dtype::BFloat16) && "simdgroup_matrix takes float, half, bfloat");
    int typeCode = (int)type;
    const size_m *sa = strides(), *sb = b.strides(), *sc = result.strides();

    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, b, 2);
    [commandEncoder setBytes:&N length:sizeof(int) atIndex:3];
    [commandEncoder setBytes:&K length:sizeof(int) atIndex:4];
    [commandEncoder setBytes:&M length:sizeof(int) atIndex:5];
    [commandEncoder setBytes:sa length:2 * sizeof(size_m) atIndex:6];
    [commandEncoder setBytes:sb length:2 * sizeof(size_m) atIndex:7];
    [commandEncoder setBytes:sc length:2 * sizeof(size_m) atIndex:8];

    const uint64_t n = N, k = K, m = M, es = type == dtype::Float ? 4 : 2;
    const uint64_t tiles32 = ((n + 31) / 32) * ((m + 31) / 32);
    // A transposed view loads 4-wide along N, B along M
    const bool ta = sa[1] != 1 && sa[0] == 1, tb = sb[1] != 1 && sb[0] == 1;

    // GEMV (fable_gemv): at most 4 vectors on one side; bandwidth-bound, so the simdgroups split K
    if (std::min(n, m) <= 4 && (k >= 128 || std::max(n, m) >= 16384)) {
        if (!GlobalGPUManager.GemmPrevGemvInit[typeCode]) GlobalGPUManager.initGemmPrevGemv(typeCode);
        [commandEncoder setComputePipelineState:GlobalGPUManager.GemmPrevGemvComputeState[typeCode]];
        const bool al = n >= m;
        const uint64_t L = std::max(n, m), s = std::min(n, m);
        const uint64_t xo = al ? sa[0] : sb[1], xk = al ? sa[1] : sb[0];
        const bool dot = xk == 1 || xo != 1;   // matrix contiguous along K, else along the output
        uint64_t lpr = 1;                      // dot: lanes sharing one output's K
        while (lpr < (k + 31) / 32 && lpr < 32) lpr <<= 1;
        const uint64_t groups = dot ? (L * lpr + 31) / 32 : (L + 15) / 16;
        const uint64_t target = dot ? 2048 / es : (1024 / es) * std::min<uint64_t>(s, 2);
        const uint64_t cap = std::min<uint64_t>(dot ? (lpr == 32 ? 32 : 1) : 8, (k + 127) / 128);
        const uint64_t sg = std::clamp<uint64_t>((target + groups - 1) / groups, 1, std::max<uint64_t>(cap, 1));
        [commandEncoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sg, 1, 1)];
        return;
    }

    // Split-K (fable_splitk + reduce): a small C with a long K can't fill the GPU with tiles, so K is split
    // into S chunks of KC whose float partials are summed in split order (deterministic)
    if (std::min(n, m) > 4 && tiles32 <= 256 && k >= std::max<uint64_t>(512, 8 * tiles32)) {
        if (!GlobalGPUManager.GemmPrevSplitKInit[typeCode]) GlobalGPUManager.initGemmPrevSplitK(typeCode);
        const uint64_t s0 = std::clamp<uint64_t>((512 + tiles32 - 1) / tiles32, 1, k / std::clamp<uint64_t>(k / 16, 64, 256));
        const uint32_t kc = (uint32_t)(((k + s0 - 1) / s0 + 15) / 16 * 16);
        const uint64_t splits = (k + kc - 1) / kc;
        id<MTLBuffer> partials = [GlobalGPUManager.metalDevice newBufferWithLength:splits * n * m * sizeof(float)
                                                                           options:MTLResourceStorageModePrivate];
        [commandEncoder setBuffer:partials offset:0 atIndex:9];
        [commandEncoder setBytes:&kc length:sizeof(uint32_t) atIndex:10];
        [commandEncoder setComputePipelineState:GlobalGPUManager.GemmPrevSplitKComputeState[typeCode][ta * 2 + tb]];
        [commandEncoder dispatchThreadgroups:MTLSizeMake((m + 31) / 32, (n + 31) / 32, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        // Same serial encoder: Metal's hazard tracking orders the reduce after pass 1
        [commandEncoder setComputePipelineState:GlobalGPUManager.GemmPrevSplitKReduceComputeState[typeCode]];
        [commandEncoder dispatchThreadgroups:MTLSizeMake((n * m + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Dispatch table (GEMM_prev.metal fable_v2_gemm): tile, threads per threadgroup and K-tile of each config
    struct GemmConfig { uint64_t tile, threads, tk; };
    static constexpr GemmConfig kGemmConfigs[] = {{32, 32, 8}, {32, 128, 16}, {64, 128, 16}};
    // Under 256 32x32 tiles the GPU is under-filled and 128-thread tiles win; above it the 1-simdgroup
    // tile wins or ties cfg 2 (measured M4 Max sweep, any K; cfg 2 stays in the table, unpicked)
    const int cfg = tiles32 < 256 ? 1 : 0;
    const GemmConfig& g = kGemmConfigs[cfg];
    // aligned drops every bounds check
    const bool aligned = N % g.tile == 0 && M % g.tile == 0 && K % g.tk == 0 && sc[1] == 1 &&
                         (ta || sa[1] == 1) && (tb || sb[1] == 1);
    const int variant = cfg * 8 + ta * 4 + tb * 2 + aligned;
    if (!GlobalGPUManager.GemmPrevInit[typeCode][variant]) GlobalGPUManager.initGemmPrev(typeCode, variant);
    [commandEncoder setComputePipelineState:GlobalGPUManager.GemmPrevComputeState[typeCode][variant]];

    // col_tiled_matmul: one 256-thread threadgroup per 64x64 tile of C
    // [commandEncoder dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1)
    //                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // One threadgroup per tile; 8-row-tile swizzle once there are 8 row tiles
    const uint64_t tilesM = (M + g.tile - 1) / g.tile, tilesN = (N + g.tile - 1) / g.tile;
    const uint64_t swz = tilesN >= 8 ? 3 : 0;
    [commandEncoder dispatchThreadgroups:MTLSizeMake(tilesM << swz, (tilesN + (1 << swz) - 1) >> swz, 1)
                   threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
}



// for adding same on cpu
void matrix::add( matrix &other, matrix &result, EvalType evalType) {
    //    result.tape = new AdditionPrimitive(*this, other);
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        auto primit = new AdditionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }

    // FOR PATH BUILD_TRACE AND EVAL_CPU
    // for situations where c = a+b; d= c+c
    // c is an unmaterialised temp so it has no buffer thus both c's where treated differently or for that matter reusing temp nodes recalcuated and allocated everything cause we didnt know they were the same thing but same nodes shared same primitive so we stored some of the properties in the primitive so we can identify if somwhere else memory for c has been allocated then we use the same
//    if (result.tape->out_buffer && !result.buffer) {
//        result.buffer = result.tape->out_buffer;
//        result.metalBuffer = result.tape->out_metal_buffer;
//        result.refCount = result.tape->out_refcount;
//        result.refCount->fetch_add(1);
//        if (evalType == EvalType::COMPILE_TRACE) { return; }
//    } else {
//        result.buffer = new uint8_t[result.effectiveBufferSize() * dtype_size(type)];
//        result.begin_refcount();
//        result.buildMetalBuffer();
//
//        result.tape->out_buffer = (uint8_t*)result.buffer;
//        result.tape->out_metal_buffer = result.metalBuffer;
//        result.tape->out_refcount = result.refCount;
//    }

    // addition logic

    update_from_trace();
    other.update_from_trace();

    // EXECUTION PATH : FOR EVAL_CPU AND EXEC_TRACE_CPU
    if (result.dims != fmax(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }

    size_m *strideA = ((AdditionPrimitive *)result.tape)->desc_a->strides(result.dims);
    size_m *strideB = ((AdditionPrimitive *)result.tape)->desc_b->strides(result.dims);

    dispatch_type(type, result.buffer, [&](auto *out_data) {
        using T = std::decay_t<decltype(*out_data)>;
        for (int gid = 0; gid < result.total_size; gid++) {
            // globalIndex for A and B
            size_t GindexA = 0;
            size_t GindexB = 0;

            // axis Index for Result like temp storage for i, j, k, l ... along each
            // axis for result
            size_t indexR = 0;

            int rem = gid;
            for (int i = 0; i < result.dims; i++) {
                indexR = rem / result.strides()[i];
                GindexA += indexR * strideA[i];
                GindexB += indexR * strideB[i];
                rem %= result.strides()[i];
            }

            out_data[gid] = static_cast<T *>(buffer)[GindexA] +
            static_cast<T *>(other.buffer)[GindexB];
        }
    });
}

void matrix::multiply(const matrix &other, matrix &result,
                      EvalType evalType) const {
    //    result.tape = new MultiplicationPrimitive(*this, other);
    if (evalType == EvalType::EVAL_AUTO) {
        auto primit = new AdditionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        result.tape = primit;
        result.total_size = result.accumul(0, result.dims);
    }
}

void matrix::subtract(const matrix &other, matrix &result,
                      EvalType evalType) const {
    //    result.tape = new SubtractionPrimitive(*this, other);
    if (evalType == EvalType::EVAL_AUTO) {
        auto primit = new AdditionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        result.tape = primit;
        result.total_size = result.accumul(0, result.dims);
    }
}

void matrix::divide(const matrix &other, matrix &result,
                    EvalType evalType) const {
    //    result.tape = new DivisionPrimitive(*this, other);
    if (evalType == EvalType::EVAL_AUTO) {
        auto primit = new AdditionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        result.tape = primit;
        result.total_size = result.accumul(0, result.dims);
    }
}

void matrix::add_cpu_brodcasted(matrix& other, matrix &result, EvalType evalType)  {
    
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        auto primit = new AdditionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    // FOR PATH BUILD_TRACE AND EVAL_CPU
    // for situations where c = a+b; d= c+c
    // c is an unmaterialised temp so it has no buffer thus both c's where treated differently or for that matter reusing temp nodes recalcuated and allocated everything cause we didnt know they were the same thing but same nodes shared same primitive so we stored some of the properties in the primitive so we can identify if somwhere else memory for c has been allocated then we use the same
//    if (result.tape->out_buffer && !result.buffer) {
//        result.buffer = result.tape->out_buffer;
//        result.metalBuffer = result.tape->out_metal_buffer;
//        result.refCount = result.tape->out_refcount;
//        result.refCount->fetch_add(1);
//        if (evalType == EvalType::BUILD_TRACE) { return; }
//    } else {
//        result.buffer = new uint8_t[result.effectiveBufferSize() * dtype_size(type)];
//        result.begin_refcount();
//        result.buildMetalBuffer();
//        
//        result.tape->out_buffer = (uint8_t*)result.buffer;
//        result.tape->out_metal_buffer = result.metalBuffer;
//        result.tape->out_refcount = result.refCount;
//    }
    
    // addition logic
    
    update_from_trace();
    other.update_from_trace();
    
    
    // EXECUTION PATH : FOR EVAL_CPU AND EXEC_TRACE_CPU
    if (result.dims != fmax(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }

    dispatch_any_type(type, result.buffer, [&](auto *out_data) {
        const CollapsedDims_3 res = static_cast<AdditionPrimitive*>(result.tape)->collapsed_dims_3;   // a copy: writes to out_data can't alias it. stridesA = this, B = other, C = result
        const uint32_t cdims = res.out_dims;
        using T = std::decay_t<decltype(*out_data)>;
        const T* a_data = static_cast<const T*>(buffer);
        const T* b_data = static_cast<const T*>(other.buffer);
        if (cdims == 0) {
            out_data[0] = a_data[0] + b_data[0];
        } else if (cdims == 1) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                out_data[i * res.stridesC[0]] = a_data[i * res.stridesA[0]] + b_data[i * res.stridesB[0]];
            }
        } else if (cdims == 2) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    out_data[i * res.stridesC[0] + j * res.stridesC[1]] = a_data[i * res.stridesA[0] + j * res.stridesA[1]] + b_data[i * res.stridesB[0] + j * res.stridesB[1]];
                }
            }
        } else if (cdims == 3) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    for (size_t k = 0; k < res.shape[2]; k++) {
                        out_data[i * res.stridesC[0] + j * res.stridesC[1] + k * res.stridesC[2]] = a_data[i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2]] + b_data[i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2]];
                    }
                }
            }
        } else {
            // The last three dims are plain loops; the dims outside them are unravelled once per block.
            const uint32_t d0 = cdims - 3, d1 = cdims - 2, d2 = cdims - 1;
            const size_t blocks = accumul(res.shape, 0, d0);
            for (size_t block = 0; block < blocks; block++) {
                size_t rem = block, a_block = 0, b_block = 0, out_block = 0;
                for (int d = (int)d0 - 1; d >= 0; d--) {
                    const size_t idx = rem % res.shape[d];
                    rem /= res.shape[d];
                    a_block += idx * res.stridesA[d];
                    b_block += idx * res.stridesB[d];
                    out_block += idx * res.stridesC[d];
                }
                for (size_t i = 0; i < res.shape[d0]; i++) {
                    for (size_t j = 0; j < res.shape[d1]; j++) {
                        const T* a_row = a_data + a_block + i * res.stridesA[d0] + j * res.stridesA[d1];
                        const T* b_row = b_data + b_block + i * res.stridesB[d0] + j * res.stridesB[d1];
                        T* out_row = out_data + out_block + i * res.stridesC[d0] + j * res.stridesC[d1];
                        for (size_t k = 0; k < res.shape[d2]; k++) {
                            out_row[k * res.stridesC[d2]] = a_row[k * res.stridesA[d2]] + b_row[k * res.stridesB[d2]];
                        }
                    }
                }
            }
        }
    });
}


void matrix::multiply_cpu_brodcasted(matrix &other, matrix &result, EvalType evalType) {
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        auto primit = new MultiplicationPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    // multiplicatiion logic
    
    update_from_trace();
    other.update_from_trace();
    
    // EXECUTION PATH : FOR EVAL_CPU AND EXEC_TRACE_CPU
    if (result.dims != fmax(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }

    dispatch_any_type(type, result.buffer, [&](auto *out_data) {
        const CollapsedDims_3 res = static_cast<MultiplicationPrimitive*>(result.tape)->collapsed_dims_3;   // a copy: writes to out_data can't alias it. stridesA = this, B = other, C = result
        const uint32_t cdims = res.out_dims;
        using T = std::decay_t<decltype(*out_data)>;
        const T* a_data = static_cast<const T*>(buffer);
        const T* b_data = static_cast<const T*>(other.buffer);
        if (cdims == 0) {
            out_data[0] = a_data[0] * b_data[0];
        } else if (cdims == 1) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                out_data[i * res.stridesC[0]] = a_data[i * res.stridesA[0]] * b_data[i * res.stridesB[0]];
            }
        } else if (cdims == 2) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    out_data[i * res.stridesC[0] + j * res.stridesC[1]] = a_data[i * res.stridesA[0] + j * res.stridesA[1]] * b_data[i * res.stridesB[0] + j * res.stridesB[1]];
                }
            }
        } else if (cdims == 3) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    for (size_t k = 0; k < res.shape[2]; k++) {
                        out_data[i * res.stridesC[0] + j * res.stridesC[1] + k * res.stridesC[2]] = a_data[i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2]] * b_data[i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2]];
                    }
                }
            }
        } else {
            // The last three dims are plain loops; the dims outside them are unravelled once per block.
            const uint32_t d0 = cdims - 3, d1 = cdims - 2, d2 = cdims - 1;
            const size_t blocks = accumul(res.shape, 0, d0);
            for (size_t block = 0; block < blocks; block++) {
                size_t rem = block, a_block = 0, b_block = 0, out_block = 0;
                for (int d = (int)d0 - 1; d >= 0; d--) {
                    const size_t idx = rem % res.shape[d];
                    rem /= res.shape[d];
                    a_block += idx * res.stridesA[d];
                    b_block += idx * res.stridesB[d];
                    out_block += idx * res.stridesC[d];
                }
                for (size_t i = 0; i < res.shape[d0]; i++) {
                    for (size_t j = 0; j < res.shape[d1]; j++) {
                        const T* a_row = a_data + a_block + i * res.stridesA[d0] + j * res.stridesA[d1];
                        const T* b_row = b_data + b_block + i * res.stridesB[d0] + j * res.stridesB[d1];
                        T* out_row = out_data + out_block + i * res.stridesC[d0] + j * res.stridesC[d1];
                        for (size_t k = 0; k < res.shape[d2]; k++) {
                            out_row[k * res.stridesC[d2]] = a_row[k * res.stridesA[d2]] * b_row[k * res.stridesB[d2]];
                        }
                    }
                }
            }
        }
    });
}
void matrix::subtract_cpu_brodcasted( matrix &other, matrix &result, EvalType evalType)  {
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        auto primit = new SubtractionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(),result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    update_from_trace();
    other.update_from_trace();
    
    // EXECUTION PATH : FOR EVAL_CPU AND EXEC_TRACE_CPU
    if (result.dims != fmax(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }

    dispatch_any_type(type, result.buffer, [&](auto *out_data) {
        const CollapsedDims_3 res = static_cast<SubtractionPrimitive*>(result.tape)->collapsed_dims_3;   // a copy: writes to out_data can't alias it. stridesA = this, B = other, C = result
        const uint32_t cdims = res.out_dims;
        using T = std::decay_t<decltype(*out_data)>;
        const T* a_data = static_cast<const T*>(buffer);
        const T* b_data = static_cast<const T*>(other.buffer);
        if (cdims == 0) {
            out_data[0] = a_data[0] - b_data[0];
        } else if (cdims == 1) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                out_data[i * res.stridesC[0]] = a_data[i * res.stridesA[0]] - b_data[i * res.stridesB[0]];
            }
        } else if (cdims == 2) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    out_data[i * res.stridesC[0] + j * res.stridesC[1]] = a_data[i * res.stridesA[0] + j * res.stridesA[1]] - b_data[i * res.stridesB[0] + j * res.stridesB[1]];
                }
            }
        } else if (cdims == 3) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    for (size_t k = 0; k < res.shape[2]; k++) {
                        out_data[i * res.stridesC[0] + j * res.stridesC[1] + k * res.stridesC[2]] = a_data[i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2]] - b_data[i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2]];
                    }
                }
            }
        } else {
            // The last three dims are plain loops; the dims outside them are unravelled once per block.
            const uint32_t d0 = cdims - 3, d1 = cdims - 2, d2 = cdims - 1;
            const size_t blocks = accumul(res.shape, 0, d0);
            for (size_t block = 0; block < blocks; block++) {
                size_t rem = block, a_block = 0, b_block = 0, out_block = 0;
                for (int d = (int)d0 - 1; d >= 0; d--) {
                    const size_t idx = rem % res.shape[d];
                    rem /= res.shape[d];
                    a_block += idx * res.stridesA[d];
                    b_block += idx * res.stridesB[d];
                    out_block += idx * res.stridesC[d];
                }
                for (size_t i = 0; i < res.shape[d0]; i++) {
                    for (size_t j = 0; j < res.shape[d1]; j++) {
                        const T* a_row = a_data + a_block + i * res.stridesA[d0] + j * res.stridesA[d1];
                        const T* b_row = b_data + b_block + i * res.stridesB[d0] + j * res.stridesB[d1];
                        T* out_row = out_data + out_block + i * res.stridesC[d0] + j * res.stridesC[d1];
                        for (size_t k = 0; k < res.shape[d2]; k++) {
                            out_row[k * res.stridesC[d2]] = a_row[k * res.stridesA[d2]] - b_row[k * res.stridesB[d2]];
                        }
                    }
                }
            }
        }
    });
}
void matrix::divide_cpu_brodcasted( matrix &other, matrix &result, EvalType evalType)  {
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        auto primit = new DivisionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    // division logic
    
    update_from_trace();
    other.update_from_trace();
    
    // EXECUTION PATH : FOR EVAL_CPU AND EXEC_TRACE_CPU
    if (result.dims != fmax(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }
    

    dispatch_any_type(type, result.buffer, [&](auto *out_data) {
        const CollapsedDims_3 res = static_cast<DivisionPrimitive*>(result.tape)->collapsed_dims_3;   // a copy: writes to out_data can't alias it. stridesA = this, B = other, C = result
        const uint32_t cdims = res.out_dims;
        using T = std::decay_t<decltype(*out_data)>;
        const T* a_data = static_cast<const T*>(buffer);
        const T* b_data = static_cast<const T*>(other.buffer);
        if (cdims == 0) {
            out_data[0] = a_data[0] / b_data[0];
        } else if (cdims == 1) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                out_data[i * res.stridesC[0]] = a_data[i * res.stridesA[0]] / b_data[i * res.stridesB[0]];
            }
        } else if (cdims == 2) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    out_data[i * res.stridesC[0] + j * res.stridesC[1]] = a_data[i * res.stridesA[0] + j * res.stridesA[1]] / b_data[i * res.stridesB[0] + j * res.stridesB[1]];
                }
            }
        } else if (cdims == 3) {
            for (size_t i = 0; i < res.shape[0]; i++) {
                for (size_t j = 0; j < res.shape[1]; j++) {
                    for (size_t k = 0; k < res.shape[2]; k++) {
                        out_data[i * res.stridesC[0] + j * res.stridesC[1] + k * res.stridesC[2]] = a_data[i * res.stridesA[0] + j * res.stridesA[1] + k * res.stridesA[2]] / b_data[i * res.stridesB[0] + j * res.stridesB[1] + k * res.stridesB[2]];
                    }
                }
            }
        } else {
            // The last three dims are plain loops; the dims outside them are unravelled once per block.
            const uint32_t d0 = cdims - 3, d1 = cdims - 2, d2 = cdims - 1;
            const size_t blocks = accumul(res.shape, 0, d0);
            for (size_t block = 0; block < blocks; block++) {
                size_t rem = block, a_block = 0, b_block = 0, out_block = 0;
                for (int d = (int)d0 - 1; d >= 0; d--) {
                    const size_t idx = rem % res.shape[d];
                    rem /= res.shape[d];
                    a_block += idx * res.stridesA[d];
                    b_block += idx * res.stridesB[d];
                    out_block += idx * res.stridesC[d];
                }
                for (size_t i = 0; i < res.shape[d0]; i++) {
                    for (size_t j = 0; j < res.shape[d1]; j++) {
                        const T* a_row = a_data + a_block + i * res.stridesA[d0] + j * res.stridesA[d1];
                        const T* b_row = b_data + b_block + i * res.stridesB[d0] + j * res.stridesB[d1];
                        T* out_row = out_data + out_block + i * res.stridesC[d0] + j * res.stridesC[d1];
                        for (size_t k = 0; k < res.shape[d2]; k++) {
                            out_row[k * res.stridesC[d2]] = a_row[k * res.stridesA[d2]] / b_row[k * res.stridesB[d2]];
                        }
                    }
                }
            }
        }
    });
}

void matrix::add_gpu_brodcasted(matrix &other, matrix &result, EvalType evalType)  {
    
//    if (evalType == EvalType::EXEC_TRACE) {
//        return;
//    }
    
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        if (result.dims != fmax(dims, other.dims)) {
            throw std::invalid_argument("Incompatible dims of the result mat");
        }
        auto primit = new AdditionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }



//    if (result.total_size != result.accumul(0, result.dims)) {
//        // as during execution of compiled graph
//        // we trust everything that memory has
//        // been allocated shapes are precomputed
//        result.total_size = result.accumul(0, result.dims);
//        result.releaseBuffer();
//        result.buffer = new uint8_t[result.effectiveBufferSize() * dtype_size(type)];
//        result.begin_refcount();
//        if (result.total_size > 10) {
//            result.buildMetalBuffer();
//        }
//    }
    // for situations where c = a+b; d= c+c
    // c is an unmaterialised temp so it has no buffer thus both c's where treated differently or for that matter reusing temp nodes recalcuated and allocated everything cause we didnt know they were the same thing but same nodes shared same primitive so we stored some of the properties in the primitive so we can identify if somwhere else memory for c has been allocated then we use the same
//    if (result.tape->out_buffer && !result.buffer) {
//        result.buffer = result.tape->out_buffer;
//        result.metalBuffer = result.tape->out_metal_buffer;
//        result.refCount = result.tape->out_refcount;
//        result.refCount->fetch_add(1);
//        return;
//    } else {
//        result.buffer = new uint8_t[result.effectiveBufferSize() * dtype_size(type)];
//        result.begin_refcount();
//        result.buildMetalBuffer();
//        
//        result.tape->out_buffer = (uint8_t*)result.buffer;
//        result.tape->out_metal_buffer = result.metalBuffer;
//        result.tape->out_refcount = result.refCount;
//    }
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
//    if (evalType == EvalType::BUILD_TRACE && !result.tape->out_buffer) {
//        // as during execution of compiled graph
//        // we trust everything that memory has
//        // been allocated shapes are precomputed
//        result.releaseBuffer();
//        result.buffer = new uint8_t[result.effectiveBufferSize() * dtype_size(type)];
//        result.begin_refcount();
//        result.buildMetalBuffer();
//    }
//    result[0, 0] = {0, 0, 0};
    update_from_trace();
    other.update_from_trace();
    
    
    size_m* strideA = ((AdditionPrimitive *)result.tape)->collapsed_dims_3.stridesA;
    size_m* strideB = ((AdditionPrimitive *)result.tape)->collapsed_dims_3.stridesB;
    size_m* strideR = ((AdditionPrimitive *)result.tape)->collapsed_dims_3.stridesC;
    
    size_m* result_shape = ((AdditionPrimitive *)result.tape)->collapsed_dims_3.shape;
    
    int cdims = ((AdditionPrimitive *)result.tape)->collapsed_dims_3.out_dims;
    
    

    auto _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
    
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, other, 2);
    
    int typeCode = (int)type;
    NSUInteger max_threads;
    if (cdims == 0) {
        if (!GlobalGPUManager.BrodcastedAddInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedAddInit(typeCode, 0);
        }
        size_m one = 1;
        [commandEncoder setBytes:&one length: sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedAddComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedAddComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
    } else if (cdims == 1) {
        // 1D specialisation
        if (!GlobalGPUManager.BrodcastedAddInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedAddInit(typeCode, 0);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedAddComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedAddComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
        
    } else if (cdims == 2) {
        // 2D specialisation
        if (!GlobalGPUManager.BrodcastedAddInit[typeCode][1]) {
            GlobalGPUManager.initBrodcastedAddInit(typeCode, 1);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedAddComputeState[typeCode][1]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[1], result_shape[0], 1);
        max_threads = [GlobalGPUManager.BrodcastedAddComputeState[typeCode][1] maxTotalThreadsPerThreadgroup];

    } else if (cdims == 3) {
        // 3D specialisation
        if (!GlobalGPUManager.BrodcastedAddInit[typeCode][2]) {
            GlobalGPUManager.initBrodcastedAddInit(typeCode, 2);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedAddComputeState[typeCode][2]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[2], result_shape[1], result_shape[0]);
        max_threads = [GlobalGPUManager.BrodcastedAddComputeState[typeCode][2] maxTotalThreadsPerThreadgroup];

    } else {
        // ND specialisation
        if (!GlobalGPUManager.BrodcastedAddInit[typeCode][3]) {
            GlobalGPUManager.initBrodcastedAddInit(typeCode, 3);
        }
        size_t bulk = 1;
        for (int i = 0; i < cdims-2; i++) { bulk *= result_shape[i]; }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:result_shape length:cdims * sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&cdims length:sizeof(int) atIndex:7];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedAddComputeState[typeCode][3]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[cdims - 1],
                                             result_shape[cdims - 2],
                                             bulk);
        max_threads = [GlobalGPUManager.BrodcastedAddComputeState[typeCode][3] maxTotalThreadsPerThreadgroup];
    }
    
    auto _threadsPerThreadgroup = threadgroup_for_grid(_dispatchExecutionSize, max_threads);
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
    
//    [commandEncoder endEncoding];
//    [commandBuffer commit];
//    [commandBuffer waitUntilCompleted];
//    if (evalType == EvalType::BUILD_TRACE) {
//        // compiles the graph in compile i mean finalises
//        // the shape and size and allocates memory so
//        // great for tasks where called repeatedly
//        return;
//    }

    // addition logic
    //    if (evalType == EvalType::EVAL_GPU) { // non-compiled path: just evaluates the matrix
    //    }
}


void matrix::multiply_gpu_brodcasted( matrix &other, matrix &result, EvalType evalType) {
//    if (evalType == EvalType::EXEC_TRACE) {
//        return;
//    }
    
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        if (result.dims != fmax(dims, other.dims)) {
            throw std::invalid_argument("Incompatible dims of the result mat");
        }
        auto primit = new MultiplicationPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    update_from_trace();
    other.update_from_trace();
    
    int result_dims = result.dims;
    size_m* strideA = ((MultiplicationPrimitive *)result.tape)->collapsed_dims_3.stridesA;
    size_m* strideB = ((MultiplicationPrimitive *)result.tape)->collapsed_dims_3.stridesB;
    size_m* strideR = ((MultiplicationPrimitive *)result.tape)->collapsed_dims_3.stridesC;
    
    size_m* result_shape = ((MultiplicationPrimitive *)result.tape)->collapsed_dims_3.shape;
    int cdims = ((MultiplicationPrimitive *)result.tape)->collapsed_dims_3.out_dims;
    
    
    auto _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
    
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, other, 2);
    
    int typeCode = (int)type;
    NSUInteger max_threads;
    
    if (cdims == 0) {
        if (!GlobalGPUManager.BrodcastedMulInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedMulInit(typeCode, 0);
        }
        size_m one = 1;
        [commandEncoder setBytes:&one length: sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedMulComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedMulComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
    } else if (cdims == 1) {
        // 1D specialisation
        if (!GlobalGPUManager.BrodcastedMulInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedMulInit(typeCode, 0);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedMulComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedMulComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];

        
    } else if (cdims == 2) {
        // 2D specialisation
        if (!GlobalGPUManager.BrodcastedMulInit[typeCode][1]) {
            GlobalGPUManager.initBrodcastedMulInit(typeCode, 1);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedMulComputeState[typeCode][1]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[1], result_shape[0], 1);
        max_threads = [GlobalGPUManager.BrodcastedMulComputeState[typeCode][1] maxTotalThreadsPerThreadgroup];

        
    } else if (cdims == 3) {
        // 3D specialisation
        if (!GlobalGPUManager.BrodcastedMulInit[typeCode][2]) {
            GlobalGPUManager.initBrodcastedMulInit(typeCode, 2);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedMulComputeState[typeCode][2]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[2], result_shape[1], result_shape[0]);
        max_threads = [GlobalGPUManager.BrodcastedMulComputeState[typeCode][2] maxTotalThreadsPerThreadgroup];

        
    } else {
        // ND specialisation
        if (!GlobalGPUManager.BrodcastedMulInit[typeCode][3]) {
            GlobalGPUManager.initBrodcastedMulInit(typeCode, 3);
        }
        size_t bulk = 1;
        for (int i = 0; i < cdims-2; i++) { bulk *= result_shape[i]; }
        [commandEncoder setBytes:result.strides() length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:result_shape length:cdims * sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&cdims length:sizeof(int) atIndex:7];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedMulComputeState[typeCode][3]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[cdims - 1],
                                             result_shape[cdims - 2],
                                             bulk);
        max_threads = [GlobalGPUManager.BrodcastedMulComputeState[typeCode][3] maxTotalThreadsPerThreadgroup];

    }
    auto _threadsPerThreadgroup = threadgroup_for_grid(_dispatchExecutionSize, max_threads);
    
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
    
}
void matrix::subtract_gpu_brodcasted( matrix &other, matrix &result, EvalType evalType) {
//    if (evalType == EvalType::EXEC_TRACE) {
//        return;
//    }
    
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        if (result.dims != fmax(dims, other.dims)) {
            throw std::invalid_argument("Incompatible dims of the result mat");
        }
        auto primit = new SubtractionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    update_from_trace();
    other.update_from_trace();
    
    
    size_m* strideA = ((SubtractionPrimitive *)result.tape)->collapsed_dims_3.stridesA;
    size_m* strideB = ((SubtractionPrimitive *)result.tape)->collapsed_dims_3.stridesB;
    size_m* strideR = ((SubtractionPrimitive *)result.tape)->collapsed_dims_3.stridesC;
    
    size_m* result_shape = ((SubtractionPrimitive *)result.tape)->collapsed_dims_3.shape;
    int cdims = ((SubtractionPrimitive *)result.tape)->collapsed_dims_3.out_dims;
    auto _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
    
    
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, other, 2);
    
    int typeCode = (int)type;
    NSUInteger max_threads;
    
    if (cdims == 0) {
        if (!GlobalGPUManager.BrodcastedSubInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedSubInit(typeCode, 0);
        }
        size_m one = 1;
        [commandEncoder setBytes:&one length: sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedSubComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedSubComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
    } else if (cdims == 1) {
        // 1D specialisation
        if (!GlobalGPUManager.BrodcastedSubInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedSubInit(typeCode, 0);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedSubComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedSubComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
        
    } else if (cdims == 2) {
        // 2D specialisation
        if (!GlobalGPUManager.BrodcastedSubInit[typeCode][1]) {
            GlobalGPUManager.initBrodcastedSubInit(typeCode, 1);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedSubComputeState[typeCode][1]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[1], result_shape[0], 1);
        max_threads = [GlobalGPUManager.BrodcastedSubComputeState[typeCode][1] maxTotalThreadsPerThreadgroup];
        
    } else if (cdims == 3) {
        // 3D specialisation
        if (!GlobalGPUManager.BrodcastedSubInit[typeCode][2]) {
            GlobalGPUManager.initBrodcastedSubInit(typeCode, 2);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedSubComputeState[typeCode][2]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[2], result_shape[1], result_shape[0]);
        max_threads = [GlobalGPUManager.BrodcastedSubComputeState[typeCode][2] maxTotalThreadsPerThreadgroup];
        
    } else {
        // ND specialisation
        if (!GlobalGPUManager.BrodcastedSubInit[typeCode][3]) {
            GlobalGPUManager.initBrodcastedSubInit(typeCode, 3);
        }
        size_t bulk = 1;
        for (int i = 0; i < cdims-2; i++) { bulk *= result_shape[i]; }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:result_shape length:cdims * sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&cdims length:sizeof(int) atIndex:7];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedSubComputeState[typeCode][3]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[cdims - 1],
                                             result_shape[cdims - 2],
                                             bulk);
        max_threads = [GlobalGPUManager.BrodcastedSubComputeState[typeCode][3] maxTotalThreadsPerThreadgroup];
    }
    auto _threadsPerThreadgroup = threadgroup_for_grid(_dispatchExecutionSize, max_threads);
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

void matrix::divide_gpu_brodcasted( matrix &other, matrix &result, EvalType evalType) {
//    if (evalType == EvalType::EXEC_TRACE) {
//        return;
//    }
    
    if (evalType == EvalType::EVAL_AUTO) {
        // lazy evaluation so auto is the default one so
        // when u type a+b it gets called with auto so it
        // just calculates the shape strides and stores
        // them in the primitive
        if (result.dims != fmax(dims, other.dims)) {
            throw std::invalid_argument("Incompatible dims of the result mat");
        }
        auto primit = new DivisionPrimitive(*this, other);
        primit->desc_a = BroadcastDescriptor::create(result.dims);
        primit->desc_b = BroadcastDescriptor::create(result.dims);
        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
                         primit->desc_a, primit->desc_b, dims, other.dims);
        primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
        primit->dims_collapsed = true;
        result.total_size = result.accumul(0, result.dims);
        result.tape = primit;
        return;
    }
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    update_from_trace();
    other.update_from_trace();
    
    
    size_m* strideA = ((DivisionPrimitive *)result.tape)->collapsed_dims_3.stridesA;
    size_m* strideB = ((DivisionPrimitive *)result.tape)->collapsed_dims_3.stridesB;
    size_m* strideR = ((DivisionPrimitive *)result.tape)->collapsed_dims_3.stridesC;
    
    size_m* result_shape = ((DivisionPrimitive *)result.tape)->collapsed_dims_3.shape;
    int cdims = ((DivisionPrimitive *)result.tape)->collapsed_dims_3.out_dims;
    
    auto _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
    
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, other, 2);
    
    int typeCode = (int)type;
    NSUInteger max_threads;
    
    if (cdims == 0) {
        if (!GlobalGPUManager.BrodcastedDivInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedDivInit(typeCode, 0);
        }
        size_m one = 1;
        [commandEncoder setBytes:&one length: sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedDivComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedDivComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
    } else if (cdims == 1) {
        // 1D specialisation
        if (!GlobalGPUManager.BrodcastedDivInit[typeCode][0]) {
            GlobalGPUManager.initBrodcastedDivInit(typeCode, 0);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedDivComputeState[typeCode][0]];
        _dispatchExecutionSize = MTLSizeMake(result.total_size, 1, 1);
        max_threads = [GlobalGPUManager.BrodcastedDivComputeState[typeCode][0] maxTotalThreadsPerThreadgroup];
        
    } else if (cdims == 2) {
        // 2D specialisation
        if (!GlobalGPUManager.BrodcastedDivInit[typeCode][1]) {
            GlobalGPUManager.initBrodcastedDivInit(typeCode, 1);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedDivComputeState[typeCode][1]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[1], result_shape[0], 1);
        max_threads = [GlobalGPUManager.BrodcastedDivComputeState[typeCode][1] maxTotalThreadsPerThreadgroup];
        
    } else if (cdims == 3) {
        // 3D specialisation
        if (!GlobalGPUManager.BrodcastedDivInit[typeCode][2]) {
            GlobalGPUManager.initBrodcastedDivInit(typeCode, 2);
        }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedDivComputeState[typeCode][2]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[2], result_shape[1], result_shape[0]);
        max_threads = [GlobalGPUManager.BrodcastedDivComputeState[typeCode][2] maxTotalThreadsPerThreadgroup];
        
    } else {
        // ND specialisation
        if (!GlobalGPUManager.BrodcastedDivInit[typeCode][3]) {
            GlobalGPUManager.initBrodcastedDivInit(typeCode, 3);
        }
        size_t bulk = 1;
        for (int i = 0; i < cdims-2; i++) { bulk *= result_shape[i]; }
        [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:result_shape length:cdims * sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&cdims length:sizeof(int) atIndex:7];
        [commandEncoder setComputePipelineState:GlobalGPUManager.BrodcastedDivComputeState[typeCode][3]];
        _dispatchExecutionSize = MTLSizeMake(result_shape[cdims - 1],
                                             result_shape[cdims - 2],
                                             bulk);
        max_threads = [GlobalGPUManager.BrodcastedDivComputeState[typeCode][3] maxTotalThreadsPerThreadgroup];
    }
    auto _threadsPerThreadgroup = threadgroup_for_grid(_dispatchExecutionSize, max_threads);
    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
}

void matrix::add_cpu( matrix &other, matrix &result, EvalType evalType) {
//    if (evalType == EvalType::EVAL_AUTO) {
//        // lazy evaluation so auto is the default one so
//        // when u type a+b it gets called with auto so it
//        // just calculates the shape strides and stores
//        // them in the primitive
//        auto primit = new AdditionPrimitive(*this, other);
//        primit->desc_a = BroadcastDescriptor::create(result.dims);
//        primit->desc_b = BroadcastDescriptor::create(result.dims);
//        broadcast_shapes(array_desc, other.array_desc, result.array_desc,
//                         primit->desc_a, primit->desc_b, dims, other.dims);
//        result.total_size = result.accumul(0, result.dims);
//        result.tape = primit;
//        return;
//    }
    
    // FOR PATH BUILD_TRACE AND EVAL_CPU
    // for situations where c = a+b; d= c+c
    // c is an unmaterialised temp so it has no buffer thus both c's where treated differently or for that matter reusing temp nodes recalcuated and allocated everything cause we didnt know they were the same thing but same nodes shared same primitive so we stored some of the properties in the primitive so we can identify if somwhere else memory for c has been allocated then we use the same
//    if (result.tape->out_buffer && !result.buffer) {
//        result.buffer = result.tape->out_buffer;
//        result.metalBuffer = result.tape->out_metal_buffer;
//        result.refCount = result.tape->out_refcount;
//        result.refCount->fetch_add(1);
//        if (evalType == EvalType::BUILD_TRACE) { return; }
//    } else {
//        result.buffer = new uint8_t[result.effectiveBufferSize() * dtype_size(type)];
//        result.begin_refcount();
//        result.buildMetalBuffer();
//        
//        result.tape->out_buffer = (uint8_t*)result.buffer;
//        result.tape->out_metal_buffer = result.metalBuffer;
//        result.tape->out_refcount = result.refCount;
//    }
    
    // addition logic
    
    update_from_trace();
    other.update_from_trace();
    
    // EXECUTION PATH : FOR EVAL_CPU AND EXEC_TRACE_CPU
    if (result.dims != fmax(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }
    
    size_m *strideA = ((AdditionPrimitive *)result.tape)->desc_a->strides(result.dims);
    size_m *strideB = ((AdditionPrimitive *)result.tape)->desc_b->strides(result.dims);
    
    dispatch_type(type, result.buffer, [&](auto *out_data) {
        using T = std::decay_t<decltype(*out_data)>;
        for (int gid = 0; gid < result.total_size; gid++) {
            
            out_data[gid] = static_cast<T *>(buffer)[gid] + static_cast<T *>(other.buffer)[gid];
        }
    });
}
void matrix::multiply_cpu( matrix &other, matrix &result,
                          EvalType evalType)  {}
void matrix::subtract_cpu( matrix &other, matrix &result,
                          EvalType evalType)  {}
void matrix::divide_cpu( matrix &other, matrix &result,
                        EvalType evalType)  {}

void matrix::add_gpu( matrix &other, matrix &result,
                     EvalType evalType)  {}
void matrix::multiply_gpu( matrix &other, matrix &result,
                          EvalType evalType)  {}
void matrix::subtract_gpu( matrix &other, matrix &result,
                          EvalType evalType)  {}
void matrix::divide_gpu( matrix &other, matrix &result,
                        EvalType evalType)  {}

matrix operator+(const matrix& a, const matrix& b) {
    dtype common = promote_types(a.type, b.type);
    const matrix& lhs = (a.type == common) ? a : a.astype(common);
    const matrix& rhs = (b.type == common) ? b : b.astype(common);
    matrix result(std::max(lhs.dims, rhs.dims), common);
    auto primit = new AdditionPrimitive(lhs, rhs);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, lhs.dims, rhs.dims);
    primit->collapsed_dims_3 = collapse_dims(
        primit->desc_a->shape(),
        primit->desc_a->strides(result.dims),
        primit->desc_b->strides(result.dims),
        result.strides(), result.dims, INT32_MAX);
    primit->dims_collapsed = true;
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

matrix operator-(const matrix& a, const matrix& b) {
    dtype common = promote_types(a.type, b.type);
    const matrix& lhs = (a.type == common) ? a : a.astype(common);
    const matrix& rhs = (b.type == common) ? b : b.astype(common);
    matrix result(std::max(lhs.dims, rhs.dims), common);
    auto primit = new SubtractionPrimitive(lhs, rhs);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, lhs.dims, rhs.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->dims_collapsed = true;
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

matrix operator*(const matrix& a, const matrix& b) {
    dtype common = promote_types(a.type, b.type);
    const matrix& lhs = (a.type == common) ? a : a.astype(common);
    const matrix& rhs = (b.type == common) ? b : b.astype(common);
    matrix result(std::max(lhs.dims, rhs.dims), common);
    auto primit = new MultiplicationPrimitive(lhs, rhs);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, lhs.dims, rhs.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->dims_collapsed = true;
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

matrix operator/(const matrix& a, const matrix& b) {
    dtype common = promote_types(a.type, b.type);
    const matrix& lhs = (a.type == common) ? a : a.astype(common);
    const matrix& rhs = (b.type == common) ? b : b.astype(common);
    matrix result(std::max(lhs.dims, rhs.dims), common);
    auto primit = new DivisionPrimitive(lhs, rhs);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, lhs.dims, rhs.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->dims_collapsed = true;
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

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

void matrix::ensure_evaluated() const {
    if (tape) {
        const_cast<matrix*>(this)->eval();
    }
}

void matrix::eval() {
    if (tape) {
        if (total_size > GPU_EXECUTION_THRESHOLD) {
            eval_metal();
        } else {
            eval_cpu();
        }
    }
}

void matrix::eval_cpu() {
    if (tape) tape->eval_cpu(*this, EvalType::EVAL_INSTANTLY);
    update_from_trace();

}
void matrix::eval_metal() {
    if (!tape) return;
    if (tape->evaluated) {
        update_from_trace();
        return;
    }
    tape->eval_metal(*this, EvalType::EVAL_INSTANTLY);
    update_from_trace();

    // The result must be in memory when eval returns, so commit whatever command buffer is open,
    // even one this eval didn't open (e.g. read_gpu's blit). Committing only a buffer this call
    // opened left an already-open one uncommitted: eval returned before the GPU had run, and
    // callers read unfinished results and freed temporaries the GPU wrote into later.
    if (GlobalGPUManager._thread_gCommandBuffer) {
        GlobalGPUManager.endCommandEncoding();
        GlobalGPUManager.commitCommandBuffer();
    }
}
void matrix::encode_metal(matrix& m) {
    if (!m.tape) return;
    if (!m.tape->evaluated) m.tape->eval_metal(m, EvalType::EVAL_INSTANTLY);
    m.update_from_trace();
}
void matrix::commit_metal() {
    if (GlobalGPUManager._thread_gCommandBuffer) {
        GlobalGPUManager.endCommandEncoding();
        GlobalGPUManager.commitCommandBuffer();
    }
}
void matrix::compile_cpu() {
    if (!tape) return;
    uint64_t outer = compile_pass;   // restored on return, for a compile nested in another
    compile_pass = ++global_epoch;
    tape->eval_cpu(*this, EvalType::COMPILE_TRACE);
    compile_pass = outer;
}
void matrix::compile_metal() {
    if (!tape) return;
    uint64_t outer = compile_pass;
    compile_pass = ++global_epoch;
    tape->eval_metal(*this, EvalType::COMPILE_TRACE);
    compile_pass = outer;
}
void matrix::execute_cpu() {
    if (tape) tape->eval_cpu(*this, EvalType::EXEC_TRACE);
}
void matrix::execute_metal() {
    if (!tape) return;
    tape->eval_metal(*this, EvalType::EXEC_TRACE);
    
    // Same as eval_metal: finished on return, whoever opened the command buffer.
    if (GlobalGPUManager._thread_gCommandBuffer) {
        GlobalGPUManager.endCommandEncoding();
        GlobalGPUManager.commitCommandBuffer();
    }
}
void matrix::clear_trace_checks() {
    if (tape) {
        tape->clear_trace_checks();
    }
}

matrix matrix::linespace(const matrix& a, const matrix& b, size_t no_of_points) {
    matrix t = matrix::linespace(0.0f, 1.0f, no_of_points, a.type);
    if (a.dims > 0) {
        uint32_t axes[a.dims];
        for (uint32_t i = 0; i < a.dims; i++) {
            axes[i] = i + 1;
        }
        t = t.unsqueeze(axes, a.dims);
    }
    return (b - a) * t + a;
}

matrix matrix::insert_break(std::function<void(matrix&)> lambda, ExecutionDevice exec_device) const {
    matrix output(dims, type);
    memcpy(output.shape(), shape(), dims * sizeof(size_m));
    output.calcStrides();
    output.total_size = total_size;
    
    ExecutionBoundaryPrimitive* prim = new ExecutionBoundaryPrimitive(*const_cast<matrix*>(this), lambda, exec_device);
    output.tape = prim;
    
    return output;
}

void matrix::releaseBuffer() {
    if (refCount && buffer) {
        release_hold(refCount);
    } else if (flags & NON_OWNERSHIP_FLAG) {
        return;
    } else if (buffer) {
        // MUST CAST void* to uint8_t* before deleting!
        delete[] static_cast<uint8_t *>(buffer);
    }
    refCount = nullptr;
    buffer = nullptr;
    metalBuffer = nullptr;
}

void matrix::releaseTape() {
    if (tape) {
        if (tape->primitive_refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete tape;
        }
        tape = nullptr;
    }
}

void matrix::detach() {
    if (!tape) return;
    eval();   // a no-op when evaluated; a buffer alone can be stale after clear_trace_checks()
    releaseTape();
}

void matrix::destroyInstance() {
    // 1. Clean up Metadata (Descriptor)
    if (dims > SBO_MAX_DIMS && array_desc.shared_arr_desc) {
        array_desc.shared_arr_desc->release();
    }
    
    if (refCount) {
        release_hold(refCount);
    } else if (flags & NON_OWNERSHIP_FLAG) {
        releaseTape();
        return;
    } else if (buffer) {
        // MUST CAST void* to uint8_t* before deleting!
        delete[] static_cast<uint8_t *>(buffer);
    }
    
    // 3. Reset State
    buffer = nullptr;
    refCount = nullptr;
    dims = 0;
    releaseTape();
}

template <typename Type, typename>
matrix &matrix::operator=(Type value) {
    if (flags & NON_CONTIGUOUS_FLAG) {
        matrix value_mat_view(dims, 1, type);
        memcpy(value_mat_view.shape(), shape(), dims * sizeof(size_m));
        memset(value_mat_view.strides(), 0, (dims) * sizeof(size_m));
        dispatch_type(type, value_mat_view.buffer, [&](auto *typed_buffer) {
            // typed_buffer points to the single element in value_mat_view
            using BufT = std::decay_t<decltype(*typed_buffer)>;
            *typed_buffer = dtype_cast<BufT>(value);
        });
        value_mat_view.total_size = total_size;
        value_mat_view.flags |= NON_CONTIGUOUS_FLAG;
        if (metalBuffer) {
            copyGPUinplace(*this, value_mat_view, 0);
        } else {
            copyCPUinplace(*this, value_mat_view, 0);
        }
    } else {
        dispatch_type(type, buffer, [&](auto *typed_buffer) {
            // Determine the exact C++ type we are working with
            using BufT = std::decay_t<decltype(*typed_buffer)>;
            
            // Cast the user's value to the buffer's exact type
            BufT casted_val = dtype_cast<BufT>(value);
            
            TypedPatternFill(typed_buffer, casted_val, (size_m)total_size);
        });
    }
    return *this;
}

matrix::matrix(const matrix &other) {
#ifdef CopyLog
    std::cout << "Copied" << "\n";
#endif
    dims = other.dims;
    type = other.type;
    total_size = other.total_size;
    flags = other.flags;
    tape = other.tape;
    if (tape) tape->primitive_refCount.fetch_add(1, std::memory_order_relaxed);
    
    if (other.refCount || (flags & NON_OWNERSHIP_FLAG) || other.tape) {
        // =======================================================
        // PATH A: SHALLOW COPY (View Sharing)
        // We share the data, so we MUST share the exact metadata!
        // =======================================================
        buffer = other.buffer;
        metalBuffer = other.metalBuffer;
        
        if (other.refCount) {
            refCount = other.refCount;
            refCount->fetch_add(1, std::memory_order_relaxed);
        }
        
        if (dims <= SBO_MAX_DIMS) {
            // Stack copy exact shape & strides
            memcpy(shape(), other.shape(), dims * sizeof(size_m));
            memcpy(strides(), other.strides(), dims * sizeof(size_m));
        } else {
            // Share the heap descriptor exact shape & strides
            array_desc.shared_arr_desc = other.array_desc.shared_arr_desc;
            array_desc.shared_arr_desc->refCount.fetch_add(1,
                                                           std::memory_order_relaxed);
        }
        // A copy of a view is a plain handle on the same data: assigning to it rebinds instead of writing
        // into the source. A tapeless, uncounted view keeps the flag: there it also means "don't delete[]".
        if (other.tape || other.refCount) flags &= ~NON_OWNERSHIP_FLAG;
        
    } else {
        // =======================================================
        // PATH B: DEEP COPY (Exclusive Ownership)
        // We allocate fresh data, so we MUST pack it contiguously!
        // =======================================================

        
        flags &= ~NON_OWNERSHIP_FLAG;
        flags &= ~NON_CONTIGUOUS_FLAG; // We are officially packing this tightly
        
        if (dims <= SBO_MAX_DIMS) {
            memcpy(shape(), other.shape(), dims * sizeof(size_m));
        } else {
            // Safely create fresh descriptor (NO fetch_sub needed)
            array_desc.shared_arr_desc = SharedArrayDescriptor::create(dims);
            memcpy(shape(), other.shape(), dims * sizeof(size_m)); // MUST copy shape!
        }
        
        // Calculate fresh, perfectly contiguous strides for our new buffer
        calcStrides();
        tape = other.tape;
        if (tape) tape->primitive_refCount.fetch_add(1, std::memory_order_relaxed);
        
        if (!other.buffer) {return;}
        buffer = new uint8_t[total_size * dtype_size(type)];
        buildMetalBuffer();
        refCount = nullptr;
        
        // Blast the data over
        if (total_size > 10) {
            copyGPUinplace(*this, other, 0);
        } else {
            copyCPUinplace(*this, other, 0);
        }
    }
}

matrix::matrix(matrix &&other) noexcept {
#ifdef MoveLog
    std::cout << "Moved" << "\n";
#endif
    buffer = other.buffer;
    metalBuffer = other.metalBuffer;
    refCount = other.refCount;
    dims = other.dims;
    type = other.type;
    flags = other.flags;
    
    total_size = other.total_size;
    tape = other.tape;
    
    if (dims <= SBO_MAX_DIMS) {
        // Fast path: stack copy (must physically copy the bits for SBO)
        memcpy(shape(), other.shape(), dims * sizeof(size_m));
        memcpy(strides(), other.strides(), dims * sizeof(size_m));
    } else {
        // Fast path: STEAL the descriptor. DO NOT increment the ref count!
        array_desc.shared_arr_desc = other.array_desc.shared_arr_desc;
        // Nullify other's pointer so its destructor doesn't release our memory
        other.array_desc.shared_arr_desc = nullptr;
    }
    
    other.buffer = nullptr;
    other.refCount = nil;
    other.tape = nullptr;
    other.metalBuffer = nil;
}

matrix &matrix::operator=(matrix &&other) & {
    if (&other == this) {
        return *this;
    }
    if (flags & NON_OWNERSHIP_FLAG) {
#ifdef CopyLog
        std::cout << "DONT OWN THE DATA COPYInG INSTEAD \n";
#endif
        *this = (const matrix &)other;
        return *this;
    }
#ifdef MoveLog
    std::cout << "Move Assignment" << "\n";
#endif
    
    destroyInstance();
    
    buffer = other.buffer;
    metalBuffer = other.metalBuffer;
    flags = other.flags;
    refCount = other.refCount;
    total_size = other.total_size;
    tape = other.tape;
    dims = other.dims;
    type = other.type;
    
    if (dims <= SBO_MAX_DIMS) {
        // Fast path: stack copy (must physically copy the bits for SBO)
        memcpy(shape(), other.shape(), dims * sizeof(size_m));
        memcpy(strides(), other.strides(), dims * sizeof(size_m));
    } else {
        // Fast path: STEAL the descriptor. DO NOT increment the ref count!
        array_desc.shared_arr_desc = other.array_desc.shared_arr_desc;
        // Nullify other's pointer so its destructor doesn't release our memory
        other.array_desc.shared_arr_desc = nullptr;
    }
    
    other.refCount = nil;
    other.buffer = nullptr;
    other.tape = nil;
    other.metalBuffer = nil;
    return *this;
}

// copy assignment
matrix &matrix::operator=(const matrix &other) & {

    if (this == &other) {
        return *this;
    }
    const_cast<matrix&>(other).update_from_trace();
    // for coping ito views
    // Copy Assignment if coping data into a view for eg doing Video[1] = frame;
    // Video[1] is a view in which frame is being copied into
    if (flags & NON_OWNERSHIP_FLAG) {
        if (total_size == other.total_size && dims == other.dims) {
            if (total_size > 10) {
//                eval_metal();
//                const_cast<matrix&>(other).eval_metal();
                copyGPUinplace(*this, other, 0);
            } else {
//                eval_cpu();
//                const_cast<matrix&>(other).eval_cpu();
                copyCPUinplace(*this, other, 0);
            }
            return *this;
        } else {
            matrix Brodcasted_other;
            try {
                Brodcasted_other = other.broadcast_toV2(shape(), dims);
            } catch (const std::invalid_argument& e) {
                auto shape_str = [](const size_m* s, uint32_t n) {
                    std::string out = "[";
                    for (uint32_t i = 0; i < n; i++) out += (i ? ", " : "") + std::to_string(s[i]);
                    return out + "]";
                };
                throw std::invalid_argument(std::string(e.what()) + "\n" +
                    std::format("matrix: cannot assign to a view: a {} matrix can't be broadcast into the view's shape {}",
                                shape_str(other.shape(), other.dims), shape_str(shape(), dims)));
            }
            if (total_size > 10) {
//                eval_metal();
//                Brodcasted_other.eval_metal();
                copyGPUinplace(*this, Brodcasted_other, 0);
            } else {
//                eval_cpu();
//                Brodcasted_other.eval_cpu();
                copyCPUinplace(*this, Brodcasted_other, 0);
            }
            return *this;
        }
    }

    //copy shape and strides
    if (dims > SBO_MAX_DIMS) {
        array_desc.shared_arr_desc->release();
    }

    dims = other.dims;
    if (other.dims <= SBO_MAX_DIMS) {
        memcpy(shape(), other.shape(), dims * sizeof(size_m));
        memcpy(strides(), other.strides(), dims * sizeof(size_m));
    } else {
        array_desc.shared_arr_desc = other.array_desc.shared_arr_desc;
        array_desc.shared_arr_desc->refCount.fetch_add(1, std::memory_order_relaxed);
    }
    total_size = other.total_size;
    type = other.type;
    this->releaseBuffer();
    releaseTape();
    tape = other.tape;
    if (tape) tape->primitive_refCount.fetch_add(1, std::memory_order_relaxed);
    
    // part of graph
    // if a mat has tape then if it is realised (meaning graph has been compiled or exectuted then it must be refcounted)
    if (other.tape) {
        if (other.buffer) {
            refCount = other.refCount;
            refCount->fetch_add(1);
        }
        buffer = other.buffer;
        metalBuffer = other.metalBuffer;
        flags = other.flags & ~NON_OWNERSHIP_FLAG;   // a copy of a view is a handle, not a view (see the copy constructor)
        return *this;
    }

    // for the times when mat isnt part of a graph and is ref counted
    if (other.refCount) {
        buffer = other.buffer;
        metalBuffer = other.metalBuffer;
        refCount = other.refCount;
        refCount->fetch_add(1);
        flags = other.flags & ~NON_OWNERSHIP_FLAG;   // carry NON_CONTIGUOUS_FLAG with the strides; a handle, not a view
        return *this;
    }

    // DEEP COPY
    buffer = new uint8_t[total_size * dtype_size(other.type)];
    calcStrides();
    flags = other.flags;
    flags &= ~NON_OWNERSHIP_FLAG;
    flags &= ~NON_CONTIGUOUS_FLAG;
    if (total_size > 10) {
        buildMetalBuffer();
        copyGPUinplace(*this, other, 0);
    }
    copyCPUinplace(*this, other, 0);

    return *this;
}

//matrix &matrix::operator=(const matrix &other) {
//#ifdef CopyLog
//    std::cout << "Copy Assignment\n";
//#endif
//    // 1. SELF-ASSIGNMENT CHECK (Critical!)
//    // If someone does `A = A;`, we must do nothing. If we didn't check this,
//    // we would destroy A's data, and then try to copy from the destroyed A!
//    if (this == &other) {
//        return *this;
//    }
//    
//    if (flags & NON_OWNERSHIP_FLAG) {
//        // Copy Assignment if coping data into a view for eg doing Video[1] = frame;
//        // Video[1] is a view in which frame is being copied into
//        if (buffer == other.buffer) {
//#ifdef CopyLog
//            std::cout << "Ignored redundant self-assignment of views.\n";
//#endif
//            return *this;
//        }
//        
//        // --- THE BROADCAST UPGRADE ---
//        if (total_size == other.total_size || dims == other.dims) {
//            // Exact match fast-path
//            if (metalBuffer) {
//                copyGPUinplace(*this, other, 0);
//            } else {
//                // Inline fast-path: Dodge function jump to `copyCPUinplace` entirely
//                // for contiguous pixel buffers!
//                if (total_size == other.total_size && type == other.type &&
//                    !(flags & NON_CONTIGUOUS_FLAG) &&
//                    !(other.flags & NON_CONTIGUOUS_FLAG)) {
//                    size_t bytes = total_size * dtype_size(type);
//                    if (bytes == 4)
//                        *reinterpret_cast<uint32_t *>(buffer) =
//                        *reinterpret_cast<const uint32_t *>(other.buffer);
//                    else if (bytes == 1)
//                        *reinterpret_cast<uint8_t *>(buffer) =
//                        *reinterpret_cast<const uint8_t *>(other.buffer);
//                    else if (bytes == 8)
//                        *reinterpret_cast<uint64_t *>(buffer) =
//                        *reinterpret_cast<const uint64_t *>(other.buffer);
//                    else
//                        memcpy(buffer, other.buffer, bytes);
//                } else {
//                    copyCPUinplace(*this, other, 0);
//                }
//            }
//            
//        } else {
//            // Create a temporary broadcasted view of 'other' to match 'this'
//            matrix broadcasted_other = other.broadcast_to(shape(), dims);
//            
//            if (metalBuffer)
//                copyGPUinplace(*this, broadcasted_other, 0);
//            else
//                copyCPUinplace(*this, broadcasted_other, 0);
//        }
//        tape = other.tape;
//        return *this;
//    }
//    
//    if (other.refCount) {
//        // =======================================================
//        // PATH A: SHALLOW COPY (View Sharing)
//        // =======================================================
//        destroyInstance();
//        
//        buffer = other.buffer;
//        metalBuffer = other.metalBuffer;
//        
//        // 3. COPY LOGIC (Exact mirror of your perfect Copy Constructor)
//        dims = other.dims;
//        type = other.type;
//        total_size = other.total_size;
//        flags = other.flags;
//        tape = other.tape;
//        
//        if (other.refCount) {
//            refCount = other.refCount;
//            refCount->fetch_add(1, std::memory_order_relaxed);
//        }
//        
//        if (dims <= SBO_MAX_DIMS) {
//            memcpy(shape(), other.shape(), dims * sizeof(size_m));
//            memcpy(strides(), other.strides(), dims * sizeof(size_m));
//        } else {
//            array_desc.shared_arr_desc = other.array_desc.shared_arr_desc;
//            array_desc.shared_arr_desc->refCount.fetch_add(1,
//                                                           std::memory_order_relaxed);
//        }
//        
//    } else {
//        // =======================================================
//        // PATH B: DEEP COPY (Exclusive Ownership)
//        // =======================================================
//        if (buffer == other.buffer &&
//            effectiveBufferSize() == other.effectiveBufferSize()) {
//#ifdef CopyLog
//            std::cout << "Ignored redundant self-assignment of views.\n";
//#endif
//            return *this;
//        }
//        
//        size_t new_byte_size = other.total_size * dtype_size(other.type);
//        size_t old_byte_size = total_size * dtype_size(type);
//        bool can_reuse_memory =
//        (buffer != nullptr && refCount == nullptr &&
//         !(flags & NON_OWNERSHIP_FLAG) && old_byte_size == new_byte_size);
//        // see if i am not sharing this data with anyone else and recieving from
//        // another sorce off same size why allocate again just copy
//        if (can_reuse_memory) {
//            // Rebuild the shape descriptor
//            if (dims <= SBO_MAX_DIMS) {
//                memcpy(shape(), other.shape(), dims * sizeof(size_m));
//            } else {
//                // If we already had a heap descriptor, we can just reuse it too!
//                if (!array_desc.shared_arr_desc) {
//                    array_desc.shared_arr_desc = SharedArrayDescriptor::create(dims);
//                }
//                memcpy(shape(), other.shape(), dims * sizeof(size_m));
//            }
//            
//            // DEEP COPY PATH: Standard fallback
//            if (metalBuffer) {
//                copyGPUinplace(*this, other, 0);
//            } else {
//                copyCPUinplace(*this, other, 0);
//            }
//            tape = other.tape;
//            return *this;
//        }
//        destroyInstance();
//        // 3. COPY LOGIC (Exact mirror of your perfect Copy Constructor)
//        dims = other.dims;
//        type = other.type;
//        total_size = other.total_size;
//        flags = other.flags;
//        tape = other.tape;
//        // 2. CLEANUP EXISTING STATE
//        // We safely release our current buffer and shared descriptors so we don't
//        // leak memory.
//        buffer = new uint8_t[new_byte_size];
//        buildMetalBuffer();
//        refCount = nullptr;
//        
//        flags &= ~NON_OWNERSHIP_FLAG;
//        flags &= ~NON_CONTIGUOUS_FLAG;
//        
//        if (dims <= SBO_MAX_DIMS) {
//            memcpy(shape(), other.shape(), dims * sizeof(size_m));
//        } else {
//            array_desc.shared_arr_desc = SharedArrayDescriptor::create(dims);
//            memcpy(shape(), other.shape(), dims * sizeof(size_m));
//        }
//        
//        calcStrides();
//        copyCPUinplace(*this, other, 0);
//    }
//    return *this;
//}

matrix::~matrix() {
    if (dims > SBO_MAX_DIMS && array_desc.shared_arr_desc) {
        array_desc.shared_arr_desc->release();
    }
    
    if (!refCount && buffer) {
        if (!(flags & NON_OWNERSHIP_FLAG)) {
            delete[] static_cast<uint8_t *>(buffer);
            buffer = nullptr;
#ifdef DestructionLog
            std::cout << "deleted" << "\n";
#endif
        }
    } else {
        if (refCount && release_hold(refCount)) {
#ifdef DestructionLog
            std::cout << "deleted" << "\n";
#endif
        }
    }
    releaseTape();
}
//};

bool compare_shapes(const matrix &a, const matrix &b) {
    if (a.dims != b.dims)
        return false;
    const size_m *sa = (a.dims > SBO_MAX_DIMS)
    ? a.array_desc.shared_arr_desc->shape()
    : a.array_desc.inline_buffer;
    const size_m *sb = (b.dims > SBO_MAX_DIMS)
    ? b.array_desc.shared_arr_desc->shape()
    : b.array_desc.inline_buffer;
    
    return memcmp(sa, sb, a.dims * sizeof(size_m)) == 0;
}

// template <typename Type>
// class matrix {
// public:
//     Type* buffer;
//     Size_m dims;
//     size_m* shape;
//     size_m* strides;
//     size_t total_size;
//     id<MTLBuffer> metalBuffer = nil;
//     uint8_t flags = 0;
//
//     std::vector<std::shared_ptr<matrix<dims, Type>>> parentNodes;
//     std::function<matrix<dims, Type>(matrix<dims, Type>&)> gradFunc =
//     nullptr; std::conditional_t<
//         !std::is_same<Type, Point3D>::value,
//         Type,
//         std::nullptr_t
//     > grad;
//
//
//     using initializer_type = typename nested_initializer_list<Type,
//     dims>::type; matrix(initializer_type nestedList) {
//         total_size = 1;
//         computeShape(nestedList, 0);
//         buffer = new Type[total_size];
//         int k = 0;
//         writeInBuffer(nestedList, k);
//         metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:buffer length:total_size * sizeof(Type)
//         options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//         pointer, NSUInteger length) {
//         }];
//         calcStrides();
//     }
//
//     matrix()
//       : buffer(nullptr), total_size(0), metalBuffer(nullptr), dims(0) {
//           std::cout << "Created" << "\n";
//       }
//
//     template <typename T>
//     struct is_initializer_list : std::false_type {};
//
//     template <typename T>
//     struct is_initializer_list<std::initializer_list<T>> : std::true_type {};
//
//     template <typename T>
//     void computeShape(const T& nestedList, int d) {
//         if constexpr (is_initializer_list<T>::value) {
//             if (d == dims - 1) {
//                 shape[d] = nestedList.size();
//                 total_size *= nestedList.size();
//             } else {
//                 shape[d] = nestedList.size();
//                 total_size *= nestedList.size();
//                 computeShape(*nestedList.begin(), d+1);
//             }
//         }
//     }
//
//     template <typename T>
//     void writeInBuffer(const T& nestedList, int& currentIndex) {
//         if constexpr (std::is_same<T, std::initializer_list<Type>>::value) {
//             memcpy(buffer + currentIndex, nestedList.begin(),
//             nestedList.size() * sizeof(Type)); currentIndex +=
//             nestedList.size();
//         } else {
//             for (auto i: nestedList) {
//                 writeInBuffer(i, currentIndex);
//             }
//         }
//
//     };
//
//     matrix(Type value) requires (dims == 0) {
//         buffer = new Type[1];
//         *buffer = value;
//         total_size = 1;
//         metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:buffer length:total_size * sizeof(Type)
//         options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//         pointer, NSUInteger length) {
//         }];
//     }
//
//     matrix(size_t reserveCapacity) requires (dims != 0) {
//         buffer = new Type[reserveCapacity];
//         shape[0] = reserveCapacity;
//         total_size = reserveCapacity;
//         metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:buffer length:total_size * sizeof(Type)
//         options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//         pointer, NSUInteger length) {
//         }];
//     }
//
//
//
//     static matrix<dims, Type> solid() {
//         matrix<dims, Type> outputM;
//     }
//
//     matrix<dims, Type> copy() {
//         matrix<dims, Type> result;
//         result.buffer = new Type[total_size];
//         memcpy(buffer, result.buffer, sizeof(Type) * result.total_size);
//         result.total_size = total_size;
//         memcpy(result.shape, shape, sizeof(size_m) * dims);
//         result.metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:result.buffer length:result.total_size *
//         sizeof(Type) options:MTLResourceStorageModeShared deallocator:^(void
//         * _Nonnull pointer, NSUInteger length) {
//         }];
//         return result;
//     }
//
//     void buildMetalBuffer() {
//         metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:buffer length:total_size * sizeof(Type)
//         options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//         pointer, NSUInteger length) {
//         }];
//     }
//     void copyFrom(matrix<dims, Type>& input) {
//         if (!buffer) {
//             buffer = new Type[input.total_size];
//             total_size = input.total_size;
//         }
//
//         memcpy(buffer, input.buffer, sizeof(Type) * input.total_size);
//         memcpy(shape,input.shape, sizeof(size_m) * dims);
//         metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:buffer length:total_size * sizeof(Type)
//         options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//         pointer, NSUInteger length) {
//         }];
//     }
//
//     static size_t accumul(const std::vector<size_t>& shape) {
//         size_t acc = 1;
//         for (int i = 0; i < shape.size(); i ++) {
//             acc *= shape[i];
//         }
//         return acc;
//     }
//
//     size_t accumul(int start, int end) const {
//         size_t acc = 1;
//         for (int i = start; i < end; i ++) {
//             acc *= shape[i];
//         }
//         return acc;
//     }
//
//     void calcStrides() {
//         size_t acc = 1;
//         for (int i = dims-1; i >= 0; i--) {
//             strides[i] = acc;
//             acc *= shape[i];
//         }
//     }
//
//     bool compareShapes(size_m* Othershape) {
//         bool res = true;
//         for (int i = 0; i < dims; i ++) {
//             if (shape[i] != Othershape[i]) {
//                 res = false;
//             }
//         }
//         return res;
//     }
//
//     bool compareShapes(size_m* Othershape, int end) {
//         if (end < 0) {
//             end = dims - end;
//         }
//         bool res = true;
//         for (int i = 0; i < end; i ++) {
//             if (shape[i] != Othershape[i]) {
//                 res = false;
//             }
//         }
//         return res;
//     }
//
//     static matrix<dims, Type> constant(const std::vector<size_t>& shapeI
//     ,Type value) {
//         matrix<dims, Type> result;
//         for (int i = 0; i< dims; i++) {
//             result.shape[i] = shapeI[i];
//         }
//         result.total_size = accumul(shapeI);
//         result.buffer = new Type[result.total_size];
//         std::fill(result.buffer, result.buffer + result.total_size, value);
//         result.metalBuffer = [GlobalGPUManager.metalDevice
//         newBufferWithBytesNoCopy:result.buffer length:result.total_size *
//         sizeof(Type) options:MTLResourceStorageModeShared deallocator:^(void
//         * _Nonnull pointer, NSUInteger length) {
//         }];
//         return result;
//     }
//
//     template <int dimsI>
//     static matrix<dims, Type> repeating(const std::vector<size_t>& shapeI,
//     const matrix<dimsI, Type>& pattern) {
//         matrix<dims, Type> result;
//         if (shapeI.size() + dimsI != dims) {
//             std::cerr << "Dimensions Dont Add up, Pattern: " << dimsI << " +
//             Repeat:" << shapeI.size() << " != Total Dim" << dims << "\n";
//             throw ;
//         }
//
//         for (int i = 0; i < shapeI.size(); i++) {
//             result.shape[i] = shapeI[i];
//         }
//         for (int i = 0; i < dimsI; i++) {
//             result.shape[shapeI.size() + i] = pattern.shape[i];
//         }
//
//         result.total_size = result.accumul(0, dims);
//         result.buffer = new Type[result.total_size];
//
////        for (int i = 0; i < result.accumul(0, shapeI.size()); ++i) {
////            memcpy(result.buffer + i * pattern.total_size, pattern.buffer,
/// pattern.total_size * sizeof(Type)); /        }
//        PatternFill(result.buffer, pattern.buffer, pattern.total_size *
//        sizeof(Type), result.accumul(0, shapeI.size())); result.metalBuffer =
//        [GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:result.buffer
//        length:result.total_size * sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//        return result;
//    }
//
//    static matrix<dims, Type> Range(Type start, std::initializer_list<size_m>
//    shapeI) {
//        if (shapeI.size() != dims) {std::cerr << "matrix: Shape should not
//        excede dim of matrix"; throw;} matrix<dims, Type> result;
//        std::copy(shapeI.begin(), shapeI.end(), result.shape);
//        result.total_size = result.accumul(0, dims);
//        result.buffer = new Type[result.total_size];
//
//        for (int i = 0; i < result.total_size; i++) {
//            result.buffer[i] = i+start;
//        }
//        result.buildMetalBuffer();
//        result.calcStrides();
//        return result;
//    }
//
//    void printShape() const {
//        std::cout << "Shape is { ";
//        for (int i=0; i<dims; i++) {
//            std::cout << shape[i] << ", ";
//        }
//        std::cout << "}\n";
//    }
//
//    void printShape(bool verbose) const {
//        if (verbose == true) { std::cout << "Shape is { "; }
//
//        for (int i=0; i<dims; i++) {
//            std::cout << shape[i] << ", ";
//        }
//        if (verbose == true) { std::cout << "}\n"; }
//
//    }
//
//    CGColorRef createCGColor(float r, float g, float b, float a) {
//        CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
//        CGFloat components[] = {r, g, b, a};
//        CGColorRef color = CGColorCreate(colorSpace, components);
//        CGColorSpaceRelease(colorSpace);
//        return color;  // Remember to CFRelease when done using it
//    }
//
//    CGColorRef createCGColorFrommatrix(const matrix<1, int> &colorMat) {
//        CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
//        CGFloat components[] = {colorMat.buffer[0] / 255.0, colorMat.buffer[1]
//        / 255.0, colorMat.buffer[2] / 255.0, colorMat.buffer[3] / 255.0};
//        CGColorRef color = CGColorCreate(colorSpace, components);
//        CGColorSpaceRelease(colorSpace);
//        return color;  // Remember to CFRelease when done using it
//    }
//
//
//    void drawText(char* text, matrix<1, int> point, const matrix<1, int>&
//    colorMat, float fontSize) {
//        if (colorMat.total_size != 4) {
//            std::cerr << "Error: 4 arguments are required for colour" << "\n";
//            return;
//        }
//
//        if (point.total_size != 2) {
//            std::cerr << "Error: 2 arguments are required for position" <<
//            "\n"; return;
//        }
//        CGColorRef color = createCGColorFrommatrix(colorMat);
//
//        CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
//        size_t widthsize = total_size / shape[0];
//        CGContextRef context = CGBitmapContextCreate(
//                                                     buffer, shape[1],
//                                                     shape[0], 8 *
//                                                     sizeof(Type),
//                                                     sizeof(Type) * widthsize,
//                                                     colorSpace,
//                                                     kCGImageAlphaPremultipliedLast
//        );
//
//        if (!context) {
//            fprintf(stderr, "Failed to create bitmap context!\n");
//            CGColorSpaceRelease(colorSpace);
//        }
//
//        CFStringRef stringRef = CFStringCreateWithCString(NULL, text,
//        kCFStringEncodingUTF8); CTFontRef font =
//        CTFontCreateWithName(CFSTR("Helvetica"), fontSize, NULL);
//
//        NSDictionary *attributes = @{ (__bridge id)kCTFontAttributeName:
//        (__bridge id)font, (__bridge id)kCTForegroundColorAttributeName:
//        (__bridge id)color }; NSAttributedString *attributedString =
//        [[NSAttributedString alloc] initWithString:(__bridge NSString
//        *)stringRef attributes:attributes];
//
//
//        CTLineRef line = CTLineCreateWithAttributedString((__bridge
//        CFAttributedStringRef)attributedString);
//
//        CGContextSetTextPosition(context, point.buffer[0], point.buffer[1]);
//        CGContextSetTextDrawingMode(context, kCGTextFillClip);
//
//        // Draw text
//        CTLineDraw(line, context);
//    }
//
//
//    static matrix<dims, Type> blend(matrix<dims, Type>& mat1, matrix<dims,
//    Type>& mat2) {
//        matrix<dims, Type> output;
//        for (int i = 0; i < dims; i++) {
//            if (mat1.shape[i] != mat2.shape[i]) {
//                std::cerr << "shape error \n";
//                return output;
//            }
//            output.shape[i] = mat1.shape[i];
//        }
//        output.total_size = mat1.total_size;
//        output.buffer = new Type[output.total_size];
//        output.metalBuffer = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:output.buffer length:output.total_size *
//        sizeof(Type) options:MTLResourceStorageModeShared deallocator:^(void *
//        _Nonnull pointer, NSUInteger length) {
//        }];
//        if (!GlobalGPUManager.blendInit) {
//            GlobalGPUManager.initBlend();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(mat1.shape[0] *
//        mat1.shape[1],1, 1);
//
//
//        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:mat1.buffer
//        length:mat1.total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//        id<MTLBuffer> buffer2 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:mat2.buffer
//        length:mat2.total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//
//        id<MTLBuffer> buffer3 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:output.buffer
//        length:output.total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//
//        [commandEncoder setBuffer:buffer1 offset:0 atIndex:0];
//        [commandEncoder setBuffer:buffer2 offset:0 atIndex:1];
//        [commandEncoder setBuffer:buffer3 offset:0 atIndex:2];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.blendCompute];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//        return output;
//    }
//
//    void invertImg(bool evenAlpha) {
//
//
//        if (!GlobalGPUManager.invertInitImg) {
//            GlobalGPUManager.initInvert();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(shape[0] * shape[1],1, 1);
//
//
//        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:buffer length:total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//
//
//        [commandEncoder setBuffer:buffer1 offset:0 atIndex:0];
//        [commandEncoder setBytes:&evenAlpha length:sizeof(bool) atIndex:1];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.invertImgCompute];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    void chromaKeyImg(simd_packed_char3 key) {
//
//
//        if (!GlobalGPUManager.chromaKeyInit) {
//            GlobalGPUManager.initchromaKey();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(shape[0] * shape[1],1, 1);
//
//
//        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:this->buffer length:total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//
//
//        [commandEncoder setBuffer:buffer1 offset:0 atIndex:0];
//        [commandEncoder setBytes:&key length:sizeof(simd_packed_char3)
//        atIndex:1]; [commandEncoder
//        setComputePipelineState:GlobalGPUManager.chromaKeyCompute];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    matrix<dims, Type> addImg(matrix<dims, Type> &other, bool evenAlpha) {
//        matrix<dims, Type> result;
//        result.buffer = new Type[total_size];
//        result.total_size = total_size;
//        memcpy(result.shape, shape, sizeof(size_m) * dims);
//
//        if (!GlobalGPUManager.AddImgInit) {
//            GlobalGPUManager.initAddImg();
//        }
//
//        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:buffer length:total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//        id<MTLBuffer> buffer2 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:other.buffer
//        newBufferWithByteopertsNoCopy:other.buffer
//        length:other.total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//        id<MTLBuffer> buffer3 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:result.buffer length:total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(shape[0] * shape[1], 1, 1);
//
//        [commandEncoder setBuffer:buffer1 offset:0 atIndex:0];
//        [commandEncoder setBuffer:buffer2 offset:0 atIndex:1];
//        [commandEncoder setBuffer:buffer3 offset:0 atIndex:2];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.AddImgCompute];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//        return result;
//    }
//
//    template <int i>
//    matrix<dims+i, Type> unsqueeze() {
//        matrix<dims+i, Type> output(total_size);
//        std::fill(output.shape, output.shape+i, 1);
//        memcpy(output.shape+i, shape, dims * sizeof(size_m));
//        memcpy(output.buffer, buffer, total_size * sizeof(Type));
//        return output;
//    }
//
//    matrix<dims, Type> MulConst(Type constant) {
//        matrix<dims, Type> result;
//        result.buffer = new Type[total_size];
//        result.total_size = total_size;
//        memcpy(result.shape, shape, sizeof(size_m) * dims);
//
//        result.parentNodes.push_back(std::make_shared<matrix<dims,
//        Type>>(*this)); result.gradFunc = [constant](matrix<dims, Type>&
//        selfs) {
//            auto p1 = selfs.parentNodes[0]->gradFunc ?
//            selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
//            selfs.parentNodes[0]->ones(); return p1 * constant;
//        };
//
//        if (!GlobalGPUManager.MulAllInit) {
//            GlobalGPUManager.initMulAll();
//        }
//
//        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:buffer length:total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//        id<MTLBuffer> buffer2 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:&constant length:sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//        id<MTLBuffer> buffer3 = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:result.buffer length:total_size*sizeof(Type)
//        options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//        pointer, NSUInteger length) {
//        }];
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size, 1, 1);
//
//        [commandEncoder setBuffer:buffer1 offset:0 atIndex:0];
//        [commandEncoder setBuffer:buffer2 offset:0 atIndex:1];
//        [commandEncoder setBuffer:buffer3 offset:0 atIndex:2];
//
//        int type = 0;
//        size_t stride = 1;
//
//        if constexpr (std::is_integral<Type>::value) {
//            type = 0;
//        } else if constexpr (std::is_floating_point<Type>::value) {
//            type = 1;
//        } else {
//            type = 2;
//        }
//
//        [commandEncoder setBytes:&type length:sizeof(int) atIndex:3];
//        [commandEncoder setBytes:&stride length:sizeof(size_m) atIndex:4];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.MulAllCompute];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//        return result;
//    }
//
//    template <int dims2>
//    matrix<dims, Type> MulMat(const matrix<dims2, Type>& other) {
//
//
//
//        size_t stride = 1;
//        size_t strideI = 1;
//        for (int i = 0; i < dims; i++) {
//            for (int j = 0; j < dims2; j++) {
//                if (shape[i] == other.shape[j]) {
//                    stride = shape[i];
//                    strideI = accumul(i+1, dims);
//                }
//            }
//        }
//        matrix<dims, Type> result;
//        result.buffer = new Type[total_size];
//        result.total_size = total_size;
//        memcpy(result.shape, shape, sizeof(size_m) * dims);
//        memcpy(result.strides, strides, sizeof(size_m) * dims);
//        result.buildMetalBuffer();
//
//
//        result.parentNodes.push_back(std::make_shared<matrix<dims,
//        Type>>(*this));
//        result.parentNodes.push_back(std::make_shared<matrix<dims,
//        Type>>(other)); result.gradFunc = [](matrix<dims, Type>& selfs) {
//            auto p1 = selfs.parentNodes[0]->gradFunc ?
//            selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
//            selfs.parentNodes[0]->ones(); auto p2 =
//            selfs.parentNodes[1]->gradFunc ?
//            selfs.parentNodes[1]->gradFunc(*selfs.parentNodes[1]) :
//            selfs.parentNodes[1]->ones(); return (p1) *
//            *(selfs.parentNodes[1])+
//                       p2 * *(selfs.parentNodes[0]);
//        };
//
//        if (!GlobalGPUManager.MulAllInit) {
//            GlobalGPUManager.initMulAll();
//        }
//
////        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:buffer length:total_size*sizeof(Type)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }]; /        id<MTLBuffer> buffer2 =
///[GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:other.buffer
/// length:other.total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }]; /
/// id<MTLBuffer> buffer3 = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:result.buffer length:total_size*sizeof(Type)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }];
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size, 1, 1);
//
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:2];
//
//        int type = 0;
//
//
//        if constexpr (std::is_integral<Type>::value) {
//            if (std::is_unsigned<Type>::value) {
//                type = 2;
//            } else {
//                type = 0;
//            }
//
//        } else if constexpr (std::is_floating_point<Type>::value) {
//            type = 1;
//        } else {
//            type = 3;
//        }
//
//        [commandEncoder setBytes:&type length:sizeof(int) atIndex:3];
//        [commandEncoder setBytes:&stride length:sizeof(size_t) atIndex:4];
//        [commandEncoder setBytes:&strideI length:sizeof(size_t) atIndex:5];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.MulAllCompute];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//        return result;
//    }
//
//
//    static matrix<dims, Type> concat(matrix<dims, Type>& Mat1, matrix<dims,
//    Type>& Mat2, int axis) {
//        matrix<dims, Type> output;
//        for (int i = 0; i < dims; i++) {
//            if (i == axis) {
//                output.shape[i] = Mat1.shape[i] + Mat2.shape[i];
//            } else {
//                output.shape[i] = Mat1.shape[i];
//            }
//        }
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//        size_t noOfOpp = output.accumul(0, axis);
//        size_t stride = output.accumul(axis, dims);
//
//        size_t strideMat1 = Mat1.accumul(axis, dims);
//
//        size_t strideMat2 = Mat2.accumul(axis, dims);
//
//        for (int i = 0; i < noOfOpp; i++) {
//            memcpy(output.buffer + i * stride, Mat1.buffer + i * strideMat1,
//            strideMat1 * sizeof(Type)); memcpy(output.buffer + strideMat1 + i
//            * stride, Mat2.buffer + i * strideMat2, strideMat2 *
//            sizeof(Type));
//        }
//
//        return output;
//    }
//
//    static void concat(matrix<dims, Type>& Mat1, matrix<dims, Type>& Mat2,
//    matrix<dims, Type>& output, int axis) {
//        for (int i = 0; i < dims; i++) {
//            if (i == axis) {
//                output.shape[i] = Mat1.shape[i] + Mat2.shape[i];
//            } else {
//                output.shape[i] = Mat1.shape[i];
//            }
//        }
//        output.calcStrides();
//        if (output.total_size != output.accumul(0, dims)) {
//            delete [] output.buffer;
//            output.total_size = output.accumul(0, dims);
//            output.buffer = new Type[output.total_size];
//            output.buildMetalBuffer();
//        }
//
//        size_t noOfOpp = output.accumul(0, axis);
//        size_t stride = output.accumul(axis, dims);
//
//        size_t strideMat1 = Mat1.accumul(axis, dims);
//
//        size_t strideMat2 = Mat2.accumul(axis, dims);
//
//        for (int i = 0; i < noOfOpp; i++) {
//            memcpy(output.buffer + i * stride, Mat1.buffer + i * strideMat1,
//            strideMat1 * sizeof(Type)); memcpy(output.buffer + strideMat1 + i
//            * stride, Mat2.buffer + i * strideMat2, strideMat2 *
//            sizeof(Type));
//        }
//    }
//
//    static void concatID(matrix<dims, Type>& Mat1, matrix<dims, Type>& Mat2,
//    matrix<dims+1, Type>& output) {
//        int axis = dims+1;
//        for (int i = 0; i < dims; i++) {
//            if (i == axis) {
//                output.shape[i] = Mat1.shape[i] + Mat2.shape[i];
//            } else {
//                output.shape[i] = Mat1.shape[i];
//            }
//        }
//        output.calcStrides();
//        if (output.total_size != output.accumul(0, dims)) {
//            delete [] output.buffer;
//            output.total_size = output.accumul(0, dims);
//            output.buffer = new Type[output.total_size];
//            output.buildMetalBuffer();
//        }
//
//        size_t noOfOpp = output.accumul(0, axis);
//        size_t stride = output.accumul(axis, dims);
//
//        size_t strideMat1 = Mat1.accumul(axis, dims);
//
//        size_t strideMat2 = Mat2.accumul(axis, dims);
//
//        for (int i = 0; i < noOfOpp; i++) {
//            memcpy(output.buffer + i * stride, Mat1.buffer + i * strideMat1,
//            strideMat1 * sizeof(Type)); memcpy(output.buffer + strideMat1 + i
//            * stride, Mat2.buffer + i * strideMat2, strideMat2 *
//            sizeof(Type));
//        }
//
//        return output;
//    }
//
//    static matrix<dims+1, Type> concatID(matrix<dims, Type>& Mat1,
//    matrix<dims, Type>& Mat2) {
//        matrix<dims+1, Type> output;
//        int axis = dims+1;
//        for (int i = 0; i < dims; i++) {
//            if (i == axis) {
//                output.shape[i] = Mat1.shape[i] + Mat2.shape[i];
//            } else {
//                output.shape[i] = Mat1.shape[i];
//            }
//        }
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//
//        size_t noOfOpp = output.accumul(0, axis);
//        size_t stride = output.accumul(axis, dims);
//
//        size_t strideMat1 = Mat1.accumul(axis, dims);
//
//        size_t strideMat2 = Mat2.accumul(axis, dims);
//
//        for (int i = 0; i < noOfOpp; i++) {
//            memcpy(output.buffer + i * stride, Mat1.buffer + i * strideMat1,
//            strideMat1 * sizeof(Type)); memcpy(output.buffer + strideMat1 + i
//            * stride, Mat2.buffer + i * strideMat2, strideMat2 *
//            sizeof(Type));
//        }
//
//        return output;
//    }
//
//    static matrix<dims, Type> zeros(std::initializer_list<size_m> shapeI) {
//        if (shapeI.size() != dims) {std::cerr << "matrix: dimensions in
//        provided shape must match the dims of " << dims << "\n"; throw;}
//        matrix<dims, Type> output;
//        memcpy(output.shape, shapeI.begin(), dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//        memset(output.buffer, 0, output.total_size * sizeof(Type));
//        return output;
//    }
//
//    static matrix<dims, Type> ones(std::initializer_list<size_m> shapeI) {
//        if (shapeI.size() != dims) {std::cerr << "matrix: dimensions in
//        provided shape must match the dims of " << dims << "\n"; throw;}
//        matrix<dims, Type> output;
//        memcpy(output.shape, shapeI.begin(), dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//        std::fill(output.buffer, output.buffer + output.total_size, 1);
//        return output;
//    }
//
//    matrix<dims, Type> ones() {
//        matrix<dims, Type> output;
//        memcpy(output.shape, shape, dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//        std::fill(output.buffer, output.buffer + output.total_size, 1);
//        return output;
//    }
//
//    matrix<dims, Type> zeros() {
//        matrix<dims, Type> output;
//        memcpy(output.shape, shape, dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//        memset(output.buffer, 0, output.total_size * sizeof(Type));
//        return output;
//    }
//
//    static matrix<dims, Type> withShape(std::initializer_list<size_m> shapeI)
//    {
//        if (shapeI.size() != dims) {std::cerr << "matrix: dimensions in
//        provided shape must match the dims of " << dims << "\n"; throw;}
//        matrix<dims, Type> output;
//        memcpy(output.shape, shapeI.begin(), dims * sizeof(size_m));
//        output.calcStrides();
//        output.total_size = output.accumul(0, dims);
//        output.buffer = new Type[output.total_size];
//        output.buildMetalBuffer();
//        return output;
//    }
//
////    template <typename = std::enable_if_t<(dims == 2)>>
//    static matrix<2, Type> eye(uint m, uint n, int k) {
//        matrix<2, Type> output = matrix<2, Type>::zeros({m, n});
//        uint iteration = MIN(m, n-abs(k));
//        if (0 <= k) {
//            for (int i = 0; i < iteration; i++) {
//                // [i, j+k]
//                output.buffer[i * output.shape[1] + i + k] = 1;
//            }
//
//        } else {
//            for (int i = 0; i < iteration; i++) {
//                // [i, i-abs(k)] => same as shifting it down => [i+abs(k), i]
//                // Since k is -ve => [i-k, i]
//                // Moving the Diagnol Left is Same as moving it above as y =
//                (x + k) ==> (y - k) = x output.buffer[(i - k) *
//                output.shape[1] + i] = 1;
//            }
//        }
//        return output;
//    }
//
//    static matrix<2, Type> eye(uint m) {
//        return eye(m, m, 0);
//    }
//
//    void drawRect(simd_int4 rect, matrix<dims-2, Type> element) {
//        int X = rect[0];
//        int Y = rect[1];
//        int width = rect[2];
//        int height = rect[3];
//        for (int i = 0; i < dims - 2; i++) {
//            if (shape[i+2] != element.shape[i]) {
//                std::cerr << "Error Dimensions not equal at index " << i <<
//                "as " << shape[i+2] << " != " << element.shape[i] << "\n";
//                std::cerr << shape << " != " << element.shape << "\n";
//                return;
//            }
//        }
//
//
//        if (X + width > shape[1] || Y + height > shape[0]) {
//            std::cerr << "Error Dimensions excedeError Dimensions excede \n";
//            return;
//        }
//
//
//        size_t widthsize = total_size / shape[0];
//        size_t elementSize = total_size / (shape[0] * shape[1]);
//
//        Type* rowBuffer = new Type[width * element.total_size];
//
//        for (size_t i = 0; i < width; i++) {
//            memcpy(buffer + Y * widthsize + (X + i) * elementSize,
//            element.buffer, element.total_size * sizeof(Type));
//        }
//
//        for (int j = Y+1; j < Y + height; j++) {
//            memcpy(buffer + j * widthsize + X * elementSize , buffer + Y *
//            widthsize + X * elementSize, element.total_size * width *
//            sizeof(Type));
//        }
//    }
//
//    simd_float2 NormaliseShapeToScreen(simd_int2 deviceCoord) {
//        simd_float2 size = simd_make_float2(shape[1], shape[0]);
//
//        return simd_make_float2((float)deviceCoord.x, (float)deviceCoord.y) /
//        size;
//    }
//
//    void drawRect(simd_int2 p1, simd_int2 p2, matrix<dims, Type> element) {
//        for (int i = 0; i < shape.size() - 2; i++) {
//            if (shape[i+2] != element.shape[i]) {
//                std::cerr << "Error Dimensions not equal at index " << i <<
//                "as " << shape[i+2] << " != " << element.shape[i] << "\n";
//                std::cerr << shape << " != " << element.shape << "\n";
//                return;
//            }
//        }
//
//        auto xDiff = p1.x-p2.x;
//        auto yDiff = p1.y-p2.y;
//
//        int width = abs(xDiff);
//        int height = abs(yDiff);
//
//        int X;
//        int Y;
//
//        if (xDiff > 0) {
//            X = p2.x;
//        } else {
//            X = p1.x;
//        }
//
//        if (yDiff > 0) {
//            Y = p2.y;
//        } else {
//            Y = p1.y;
//        }
//
//        if (X + width > shape[1] || Y + height > shape[0]) {
//            std::cerr << "Error Dimensions excede \n";
//            return;
//        }
//
//
//        size_t widthsize = total_size / shape[0];
//        size_t elementSize = total_size / (shape[0] * shape[1]);
//
//        Type* rowBuffer = new Type[width * element.total_size];
//
//        for (size_t i = 0; i < width; i++) {
//            memcpy(buffer + Y * widthsize + (X + i) * elementSize,
//            element.buffer, element.total_size * sizeof(Type));
//        }
//
//        for (int j = Y+1; j < Y + height; j++) {
//            memcpy(buffer + j * widthsize + X * elementSize , buffer + Y *
//            widthsize + X * elementSize, element.total_size * width *
//            sizeof(Type));
//        }
//    }
//    void drawElipse(const simd_int4& rect, const matrix<dims-2, Type>&
//    element) {
//        int X = rect[0];
//        int Y = rect[1];
//        int width = rect[2];
//        int height = rect[3];
//        for (int i = 0; i < dims - 2; i++) {
//            if (shape[i+2] != element.shape[i]) {
//                std::cerr << "Elipse: Error Dimensions not equal at index " <<
//                i << "as " << shape[i+2] << " != " << element.shape[i] <<
//                "\n"; std::cerr << shape << " != " << element.shape << "\n";
//                return;
//            }
//        }
//        if (X + width > shape[1] || Y + height > shape[0]) {
//            std::cerr << "Error Dimensions excede \n";
//            return;
//        }
//
//
//        size_t widthsize = total_size / shape[0];
//        size_t elementSize = total_size / (shape[0] * shape[1]);
//        auto centre = simd_make_float2(X + (width / 2.0), Y + (height / 2.0));
//        auto rad = simd_make_float2(width, height) / 2;
//
//        for (int i = X; i < X + width; i ++) {
//            for (int j = Y; j < Y + height; j ++) {
//                auto coord = simd_make_float2(i, j);
//                float S1 = simd_dot(((coord - centre) / rad), ((coord -
//                centre) / rad)) - 1.0;
//
//                if (S1 < 0.0) {
//                    memcpy(buffer + j * widthsize + i * elementSize ,
//                    element.buffer, element.total_size * sizeof(Type));
//                }
//            }
//        }
//    }
//
//    simd_float4 toSimdFloat4() {
//        return simd_make_float4(buffer[0], buffer[1], buffer[2], buffer[3]);
//    }
//    simd_float3 toSimdFloat3() {
//        return simd_make_float3(buffer[0], buffer[1], buffer[2]);
//    }
//
//    simd_float4 toSimdFloat4(size_t i, size_t j) {
//        size_t offset = i * (shape[1] * 4) + j * (4);
//        return simd_make_float4(buffer[offset + 0], buffer[offset + 1],
//        buffer[offset + 2], buffer[offset + 3]);
//    }
//    CVPixelBufferRef createPixelBufferFromMat() const {
//
//        size_t width = shape[1];
//        size_t height = shape[0];
//        size_t channels = shape[2];
//        NSDictionary *pixelAttributes =
//        @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
//
//        CVPixelBufferRef pixelBuffer;
//        CVPixelBufferCreate(kCFAllocatorDefault, width, height,
//        kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)pixelAttributes,
//        &pixelBuffer);
//
//        CVPixelBufferLockBaseAddress(pixelBuffer, 0);
//        void *bufferAddress = CVPixelBufferGetBaseAddress(pixelBuffer);
//
//        size_t bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer);
//
//         // Assuming channels is the number of bytes per pixel (should be 4
//         for BGRA) size_t copyBytesPerRow = width * channels;
//
//         // Copy row by row to respect the pixel buffer's stride.
//         for (size_t row = 0; row < height; row++) {
//             memcpy((uint8_t *)bufferAddress + row * bytesPerRow,
//                    buffer + row * copyBytesPerRow,
//                    copyBytesPerRow);
//         }
//        CVPixelBufferUnlockBaseAddress(pixelBuffer, 0);
//        return pixelBuffer;
//    }
//
//    static matrix<3, uint8_t> fromImage(bool includeDepth) {
//        #if !TARGET_OS_IPHONE
//        CFStringRef path = CFStringCreateWithCString(NULL,
//        "/Users/adityadude/Documents/IMG_1278.JPG", kCFStringEncodingUTF8);
//        CFURLRef url = CFURLCreateWithFileSystemPath(NULL, path,
//        kCFURLPOSIXPathStyle, false); CGImageSourceRef source =
//        CGImageSourceCreateWithURL(url, NULL); CGImageRef cgImage =
//        CGImageSourceCreateImageAtIndex(source, 0, NULL); CFRelease(url);
//        CFRelease(path);
//        #endif
//
//        #if TARGET_OS_IPHONE
//        UIImage *image = [UIImage imageNamed:@"IMG_1278"];
//        CGImageRef cgImage = image.CGImage;
//        #endif
//
//        if (!cgImage) {
//            std::cerr << "Failed to create CGImage" << std::endl;
////            return;
//        }
//        size_t Imgwidth = CGImageGetWidth(cgImage);
//        size_t Imgheight = CGImageGetHeight(cgImage);
//        std::cout << "Img of Width: " <<Imgwidth<<"and Height: " << Imgheight
//        << "Loaded \n"; size_t bytesPerRow = 4 * Imgwidth; void *data =
//        malloc(bytesPerRow * Imgheight); CGContextRef context =
//        CGBitmapContextCreate(data, Imgwidth, Imgheight, 8, bytesPerRow,
//                                                     CGImageGetColorSpace(cgImage),
//                                                     kCGImageAlphaPremultipliedLast
//                                                     |
//                                                     kCGBitmapByteOrder32Big);
//        CGContextDrawImage(context, CGRectMake(0, 0, Imgwidth, Imgheight),
//        cgImage); CGContextRelease(context); CGImageRelease(cgImage);
//
//        uint8_t* pixelData = static_cast<uint8_t*>(data);
//
//        matrix<3, uint8_t> result;
//        result.buffer = pixelData;
//        result.shape[0] = Imgheight;
//        result.shape[1] = Imgwidth;
//        result.shape[2] = 4;
//        result.calcStrides();
//        result.total_size = Imgwidth * Imgheight * 4;
//        result.buildMetalBuffer();
//        return result;
//    }
//
//    static matrix<4, uint8_t> fromVideo(const char* vidPath) {
//    //    const char* vidPath = "/Users/adityadude/Downloads/WhatsApp Video
//    2025-01-01 at 14.49.11.mp4";
//        NSString *filePath = [NSString stringWithUTF8String:vidPath];
//
//        NSURL* url = [NSURL fileURLWithPath:filePath];
//        AVURLAsset* asset = [[AVURLAsset alloc] initWithURL:url options:nil];
//        NSLog(@"%@", asset);
//        if (!asset) {
//
//            std::cerr << "Asset Invalid \n";
//        }
//        __block AVAssetTrack* videoTrack;
//
//        [asset loadTracksWithMediaType:AVMediaTypeVideo
//        completionHandler:^(NSArray<AVAssetTrack *> * videoArray, NSError *
//        _Nullable) {
//            videoTrack = videoArray.firstObject;
//        }];
//        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset
//        error:nil]; NSDictionary* outputSettings = @{
//                (NSString*)kCVPixelBufferPixelFormatTypeKey:
//                @(kCVPixelFormatType_32BGRA)  // 4-channel (BGRA)
//        };
//        for (AVAssetTrack *track in asset.tracks) {
//            NSLog(@"Track media type: %@", track.mediaType);
//        }
//        @try {
//            AVAssetReaderTrackOutput* trackOutput = [[AVAssetReaderTrackOutput
//            alloc] initWithTrack:videoTrack outputSettings:outputSettings];
//            // Proceed with using trackOutput
//        }
//        @catch (NSException *exception) {
//            NSLog(@"Exception occurred: %@, %@", exception.name,
//            exception.reason);
//            // Handle the exception appropriately
//        }
//        AVAssetReaderTrackOutput* trackOutput = [[AVAssetReaderTrackOutput
//        alloc] initWithTrack:videoTrack outputSettings:outputSettings];
//        [reader addOutput:trackOutput];
//
//        if ([NSThread isMainThread]) {
//            NSLog(@"Running on the main thread");
//        } else {
//            NSLog(@"Not running on the main thread");
//        }
//
//        // Blocking the Thread till we load the duration async
//        dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
//
//        __block CMTime duration;
//
//        [asset loadValuesAsynchronouslyForKeys:@[@"duration"]
//        completionHandler:^{
//            NSError *error = nil;
//            AVKeyValueStatus status = [asset statusOfValueForKey:@"duration"
//            error:&error]; if (status == AVKeyValueStatusLoaded) {
//                duration = asset.duration;
//            } else {
//                // Handle error
//            }
//            dispatch_semaphore_signal(semaphore);
//        }];
//
//        dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
//
//        [reader startReading];
//
//        size_t frameCount = (size_t)(CMTimeGetSeconds(duration) *
//        videoTrack.nominalFrameRate); size_t width =
//        (size_t)videoTrack.naturalSize.width; size_t height =
//        (size_t)videoTrack.naturalSize.height; size_t channels = 4; // BGRA
//        format has 4 channels std::cout << "data " << frameCount <<" "<<
//        height <<" " <<width<< " "<<channels; uint8_t* values = new
//        uint8_t[width*height*frameCount*channels]; NSLog(@"CMTime %f",
//        CMTimeGetSeconds(duration));
//
//        size_t frameIndex = 0;
//        while ([reader status] == AVAssetReaderStatusReading) {
//            CMSampleBufferRef sampleBuffer = [trackOutput
//            copyNextSampleBuffer]; if (!sampleBuffer) {std::cout << "error ";
//            break; } CVImageBufferRef imageBuffer =
//            CMSampleBufferGetImageBuffer(sampleBuffer);
//            CVPixelBufferLockBaseAddress(imageBuffer,
//            kCVPixelBufferLock_ReadOnly); uint8_t* baseAddress =
//            (uint8_t*)CVPixelBufferGetBaseAddress(imageBuffer); size_t
//            bytesPerRow = CVPixelBufferGetBytesPerRow(imageBuffer); for
//            (size_t y = 0; y < height; y++) {
//                memcpy(values + (frameIndex * height * width * channels) + (y
//                * width * channels),
//                       baseAddress + (y * bytesPerRow),
//                       width * channels * sizeof(Type));
//            }
//            frameIndex++;
//            CVPixelBufferUnlockBaseAddress(imageBuffer,
//            kCVPixelBufferLock_ReadOnly);
//        }
//
//        matrix<4, uint8_t> result = matrix();
//        result.shape[0] = frameCount;
//        result.shape[1] = height;
//        result.shape[2] = width;
//        result.shape[3] = channels;
//        result.total_size = width*height*frameCount*channels;
//        result.buffer = values;
//        result.calcStrides();
//        result.buildMetalBuffer();
//        result.flags |= (1u << 2);
//        return result;
//    }
//
//    void CopyToTexture(id<MTLTexture> texture) {
//        MTLRegion region = MTLRegionMake2D(0, 0, (NSUInteger)shape[1],
//        (NSUInteger)shape[0]); NSUInteger bytesPerRow = shape[1] * 4;  // 4
//        bytes per pixel for BGRA8
//
////        id<MTLBuffer> Metalbuffer = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:buffer length:total_size*sizeof(Type)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }];
//
//        id<MTLCommandBuffer> commandBuffer = [GlobalGPUManager.gCommandQueue
//        commandBuffer]; id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer
//        blitCommandEncoder];
//
//        [blitEncoder copyFromBuffer:metalBuffer
//                       sourceOffset:0
//                  sourceBytesPerRow:bytesPerRow
//                sourceBytesPerImage:bytesPerRow * shape[0]
//                         sourceSize:region.size
//                          toTexture:texture
//                   destinationSlice:0
//                   destinationLevel:0
//                  destinationOrigin:region.origin];
//
//        [blitEncoder endEncoding];
//        [commandBuffer commit];
//    }
//
//    id<MTLTexture> ToMTLTexture() {
//        id<MTLTexture> resultTexture;
//        MTLTextureDescriptor* drawableDesc = [MTLTextureDescriptor
//        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB
//                                                                                                width:(NSUInteger)shape[1]
//                                                                                               height:(NSUInteger)shape[0]
//                                                                                            mipmapped:NO];
//        drawableDesc.usage = MTLTextureUsageRenderTarget |
//        MTLTextureUsageShaderRead;
//        // Use shared storage so the CPU can read the texture data.
//        drawableDesc.storageMode = MTLStorageModeShared;
//
//
//        resultTexture = [GlobalGPUManager.metalDevice
//        newTextureWithDescriptor:drawableDesc];
//
//        CopyToTexture(resultTexture);
//
//        return resultTexture;
//    }
//
//    void printNonCont() const {
//        if (!buffer) {return; }
//        else if (dims == 2) {
//            std::cout << "{ \n";
//            for (size_t i = 0; i < shape[0]; i++) {
//                std::cout << "{ ";
//                for (size_t j = 0; j < shape[1]; j++) {
//                    std::cout << buffer[strides[0] * i + j] << " ";
//                }
//                std::cout << "} \n";
//            }
//            std::cout << "} \n";
//        } else if (dims == 3) {
//            std::cout << "{ ";
//            for (size_t i = 0; i < shape[0]; i++) {
//                std::cout << "{ ";
//                for (size_t j = 0; j < shape[1]; j++) {
//                    std::cout << " { ";
//                    for (size_t k = 0; k < shape[2]; k++) {
//                        std::cout << buffer[strides[0] * i + strides[1] * j +
//                        k] << ", ";
//                    }
//                    std::cout << "}, ";
//                }
//                std::cout << "}, \n";
//            }
//            std::cout << "}, \n";
//        } else if (dims == 4) {
//            for (size_t l = 0; l < shape[0]; l++) {
//                for (size_t i = 0; i < shape[1]; i++) {
//                    for (size_t j = 0; j < shape[2]; j++) {
//                        std::cout << "{ ";
//                        for (size_t k = 0; k < shape[3]; k++) {
//                            std::cout << buffer[strides[0] * l + strides[1] *
//                            i + strides[2] * j + k] << " ";
//                        }
//                        std::cout << "} ";
//                    }
//                    std::cout << std::endl;
//                }
//                std::cout <<"\n";
//            }
//        }
//
//        else {
//            std::cerr << "Printing only supported for 2D matrices." <<
//            std::endl; return;
//        }
//    }
//
//    void print() const {
//        if (!buffer) {return; }
//        if (flags & (1u << 1)) { printNonCont(); return;}
//        if (dims == 0) {
//            std::cout << "{ ";
//                std::cout << buffer[0] << " ,";
//            std::cout << "} \n";
//        }
//        else if (dims == 1) {
//            std::cout << "{ ";
//            for (size_t i = 0; i < shape[0]; i++) {
//                std::cout << buffer[i] << " ,";
//            }
//            std::cout << "} \n";
//        }
//        else if (dims == 2) {
//            std::cout << "{ \n";
//            for (size_t i = 0; i < shape[0]; i++) {
//                std::cout << "{ ";
//                for (size_t j = 0; j < shape[1]; j++) {
//                    std::cout << buffer[shape[1] * i + j] << " ";
//                }
//                std::cout << "} \n";
//            }
//            std::cout << "} \n";
//        } else if (dims == 3) {
//            std::cout << "{ ";
//            for (size_t i = 0; i < shape[0]; i++) {
//                std::cout << "{ ";
//                for (size_t j = 0; j < shape[1]; j++) {
//                    std::cout << " { ";
//                    for (size_t k = 0; k < shape[2]; k++) {
//                        std::cout << buffer[shape[2]*(shape[1] * i + j) + k]
//                        << ", ";
//                    }
//                    std::cout << "}, ";
//                }
//                std::cout << "}, \n";
//            }
//            std::cout << "}, \n";
//        } else if (dims == 4) {
//            for (size_t l = 0; l < shape[0]; l++) {
//                for (size_t i = 0; i < shape[1]; i++) {
//                    for (size_t j = 0; j < shape[2]; j++) {
//                        std::cout << "{ ";
//                        for (size_t k = 0; k < shape[3]; k++) {
//                            std::cout << buffer[shape[3]*(shape[2]*(shape[1] *
//                            l + i) + j)  + k] << " ";
//                        }
//                        std::cout << "} ";
//                    }
//                    std::cout << std::endl;
//                }
//                std::cout <<"\n";
//            }
//        }
//
//        else {
//            std::cerr << "Printing only supported for 2D matrices." <<
//            std::endl; return;
//        }
//
//    }
//
//
//    Type* operator()(size_t i) const {
//        Type* value = buffer + i * total_size / shape[0];
//        return value;
//    }
//
//    Type* operator()(size_t i, size_t j) {
//        Type* value = buffer + i * (total_size / shape[0]) + j * (total_size /
//        (shape[0] * shape[1])); return value;
//    }
//
//    Type* operator()(size_t i, size_t j, size_t k) {
//        Type* value = buffer + i * (total_size / shape[0]) + j * (total_size /
//        (shape[0] * shape[1])) + k * (total_size / (shape[0] * shape[1] *
//        shape[2])); return value;
//    }
//
//    template <int Newdims, typename OutType>
//    void To(matrix<Newdims, OutType>& output, int type) const {
//        int valuesIn = 1;
//        int valuesOut = 1;
//        int currentTypeCode = get_dtype_code<Type>();
//        int OutTypeCode = get_dtype_code<OutType>();
//
//        if (currentTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<Type>();
//            valuesIn = typeInfo.values;
//            currentTypeCode = typeInfo.baseType;
//        }
//
//        if (OutTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<OutType>();
//            valuesOut = typeInfo.values;
//            OutTypeCode = typeInfo.baseType;
//        }
//
//        if (output.total_size * valuesOut != total_size * valuesIn) {
//            std::cerr << "matrix: Invalid Dims, cannot convert from (" <<
//            total_size <<", " << valuesIn << "(imp)) To (" <<
//            output.total_size <<", " << valuesOut << ") \n";
//        }
//
//        if (!GlobalGPUManager.typeCasting[currentTypeCode][OutTypeCode]) {
//            GlobalGPUManager.initTypeCasting(currentTypeCode, OutTypeCode);
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size * valuesIn, 1,
//        1);
//
//
////        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:output.buffer
/// length:output.total_size*sizeof(OutType)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }]; / id<MTLBuffer> buffer2 =
/// [GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:buffer
/// length:total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }];
//
//
//        [commandEncoder setBuffer:output.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
////        [commandEncoder setBytes:&type length:sizeof(int) atIndex:2];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.typeCasting[currentTypeCode][OutTypeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    template <typename OutType>
//    void To(matrix<dims, OutType>& output, int type) const {
//        int valuesIn = 1;
//        int valuesOut = 1;
//        int currentTypeCode = get_dtype_code<Type>();
//        int OutTypeCode = get_dtype_code<OutType>();
//
//        if (currentTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<Type>();
//            valuesIn = typeInfo.values;
//            currentTypeCode = typeInfo.baseType;
//        }
//
//        if (OutTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<OutType>();
//            valuesOut = typeInfo.values;
//            OutTypeCode = typeInfo.baseType;
//        }
//
//        if (output.total_size * valuesOut != total_size * valuesIn) {
//            std::cerr << "matrix: Invalid Dims, cannot convert from (" <<
//            total_size <<", " << valuesIn << "(imp)) To (" <<
//            output.total_size <<", " << valuesOut << ") \n";
//        }
//        if (!GlobalGPUManager.typeCasting[currentTypeCode][OutTypeCode]) {
//            GlobalGPUManager.initTypeCasting(currentTypeCode, OutTypeCode);
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size * valuesIn ,1,
//        1);
//
//
////        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:output.buffer
/// length:output.total_size*sizeof(OutType)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }]; / id<MTLBuffer> buffer2 =
/// [GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:buffer
/// length:total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }];
//
//        [commandEncoder setBuffer:output.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.typeCasting[currentTypeCode][OutTypeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
////    explicit operator matrix<dims, float>() const {
////        matrix<dims, float> result;
////        result.total_size = total_size;
////        result.buffer = new float[total_size];
////        result.metalBuffer = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:result.buffer length:result.total_size *
/// sizeof(float) options:MTLResourceStorageModeShared deallocator:^(void *
///_Nonnull pointer, NSUInteger length) { /        }]; /
/// std::memcpy(result.shape, shape, sizeof(size_m) * dims);
////
////        this->To<float>(result, 0);
////
////        return result;
////    }
//
//    template <typename OutType>
//    explicit operator matrix<dims, OutType>() const {
//        int valuesIn = 1;
//        int valuesOut = 1;
//        int currentTypeCode = get_dtype_code<Type>();
//        int OutTypeCode = get_dtype_code<OutType>();
//
//        if (valuesIn != valuesOut) {
//            std::cerr << "matrix: increase dims" << "\n";
//        }
//
//        if (currentTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<Type>();
//            valuesIn = typeInfo.values;
//            currentTypeCode = typeInfo.baseType;
//        }
//
//        if (OutTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<OutType>();
//            valuesOut = typeInfo.values;
//            OutTypeCode = typeInfo.baseType;
//        }
//
//        matrix<dims, OutType> result;
//        result.total_size = total_size ;
//        result.buffer = new OutType[total_size];
//        result.buildMetalBuffer();
//        std::memcpy(result.shape, shape, sizeof(size_m) * dims);
//        this->To<OutType>(result, 0);
//        return result;
//    }
//
//    template <typename OutType, int DimsNew>
//    explicit operator matrix<DimsNew, OutType>() const {
//        int valuesIn = 1;
//        int valuesOut = 1;
//        int currentTypeCode = get_dtype_code<Type>();
//        int OutTypeCode = get_dtype_code<OutType>();
//        uint8_t dimBias = 0;
//
//
//
//        if (currentTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<Type>();
//            valuesIn = typeInfo.values;
//            currentTypeCode = typeInfo.baseType;
//        }
//
//        if (OutTypeCode > valueLimit) {
//            auto typeInfo = get_dtype_info<OutType>();
//            valuesOut = typeInfo.values;
//            OutTypeCode = typeInfo.baseType;
//        }
//
//        matrix<DimsNew, OutType> result;
//        result.total_size = (total_size * valuesIn) / valuesOut;
//        result.buffer = new OutType[result.total_size];
//        result.buildMetalBuffer();
//
//        if (DimsNew - dims == 1){
//            result.shape[DimsNew-1] = valuesIn;
//            std::memcpy(result.shape, shape, sizeof(size_m) * dims);
//        } else if (dims - DimsNew == 1) {
//            if (shape[dims-1] != valuesOut) {
//                std::cerr << "matrix: For conversion last dim should be " <<
//                valuesOut << "\n";
//            }
//            std::memcpy(result.shape, shape, sizeof(size_m) * DimsNew);
//        } else {
//            std::cerr << "matrix: not supported as of yet" << "\n";
//        }
//
//
//        this->To(result, 0);
//
//        return result;
//    }
//
//
//
//
//    template <int dimsNew>
//    explicit operator matrix<dimsNew, Type>() {
//        return this->unsqueeze<dimsNew-dims>();
//    }
//
//
//
////    template<int DimsNew>
////    explicit operator matrix<DimsNew, float>() const {
////        matrix<DimsNew, float> result;
////        uint8_t dimBias = 0;
////        int code = 00;
////        if (std::is_same<Type, simd_float2>::value) {
////            result.total_size = total_size * 2;
////            result.shape[DimsNew-1] = 2;
////            dimBias = 1;
////        } else if (std::is_same<Type, simd_float3>::value) {
////            result.total_size = total_size * 3;
////            result.shape[DimsNew-1] = 3;
////            dimBias = 1;
////        } else if (std::is_same<Type, simd_float4>::value) {
////            result.total_size = total_size * 4;
////            result.shape[DimsNew-1] = 4;
////            dimBias = 1;
////        } else if (std::is_same<Type, simd_float2x2>::value) {
////            result.total_size = total_size * 4;
////            result.shape[DimsNew-1] = 2;
////            result.shape[DimsNew-2] = 2;
////            dimBias = 2;
////        } else if (std::is_same<Type, simd_float3x3>::value) {
////            result.total_size = total_size * 9;
////            result.shape[DimsNew-1] = 3;
////            result.shape[DimsNew-2] = 3;
////            dimBias = 2;
////        } else if (std::is_same<Type, simd_float4x4>::value) {
////            result.total_size = total_size * 16;
////            result.shape[DimsNew-1] = 4;
////            result.shape[DimsNew-2] = 4;
////            dimBias = 2;
////        }
////        else {
////            result.total_size = total_size;
////        }
////
////        result.buffer = new float[total_size];
////        result.metalBuffer = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:result.buffer length:result.total_size *
/// sizeof(uint8_t) options:MTLResourceStorageModeShared deallocator:^(void *
///_Nonnull pointer, NSUInteger length) { /        }]; /
/// std::memcpy(result.shape + (DimsNew - dims) - dimBias, shape, sizeof(size_m)
///* dims); /        std::fill(result.shape, result.shape + (DimsNew - dims) -
/// dimBias, 1);
////
////        this->To<DimsNew, float>(result, 1);
////
////
////        return result;
////    }
////
////    template<int DimsNew>
////    explicit operator matrix<DimsNew, uint8_t>() const {
////        matrix<DimsNew, uint8_t> result;
////        result.total_size = total_size;
////        result.buffer = new uint8_t[total_size];
////        result.metalBuffer = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:result.buffer length:result.total_size *
/// sizeof(uint8_t) options:MTLResourceStorageModeShared deallocator:^(void *
///_Nonnull pointer, NSUInteger length) { /        }]; /
/// std::memcpy(result.shape, shape, sizeof(size_m) * dims); /
/// std::fill(result.shape + dims, result.shape + DimsNew, 1);
////
////        if (std::is_same<Type, uint8_t>::value) {
////            this->To<DimsNew, uint8_t>(result, 1);
////        }
////        else if (std::is_same<Type, int16_t>::value) {
////            this->To<DimsNew, uint8_t>(result, 3);
////        }
////        else {
////            std::cerr << "matrix: Type Not Suported Yet" << "\n";
////        }
////
////        return result;
////    }
//
//
//
//
//
//
//    matrix<dims, Type> Transpose(const std::initializer_list<size_m>& axis) {
//        if (axis.size() != dims) {
//            std::cerr << "matrix: Axis size should be equal to Dims of " <<
//            dims << "\n";
//        }
//
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.TransposeInit[typeCode]) {
//            GlobalGPUManager.initTransposeAll(typeCode);
//        }
//
//        matrix<dims, Type> output;
//        output.total_size = total_size;
//        output.buffer = new Type[total_size];
//        output.buildMetalBuffer();
//
//
//
//        size_m inputStrides[dims];
//        size_t acc = 1;
//        for (int i = dims-1; i >= 0; i--) {
//            inputStrides[i] = acc;
//            acc *= shape[i];
//        }
//
//        acc = 1;
//        size_m outputStrides[dims];
//        for (int i = dims-1; i >= 0; i--) {
//            outputStrides[*(axis.begin() + i)] = acc;
//            if (*(axis.begin() + i) >= dims) {std::cerr << "matrix: Rearranged
//            axis should not increase dims" << "\n"; } acc *=
//            shape[*(axis.begin() + i)]; output.shape[i] = shape[*(axis.begin()
//            + i)];
//        }
//
//        int dimensions = dims;
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size, 1, 1);
//
//        [commandEncoder setBuffer:output.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBytes:inputStrides length:dims * sizeof(size_m)
//        atIndex:2]; [commandEncoder setBytes:outputStrides length:dims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:&dimensions
//        length: sizeof(dims) atIndex:4]; [commandEncoder
//        setComputePipelineState:GlobalGPUManager.TransposeComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//        return output;
//    }
//
//
//
//    static matrix<dims, Type> sin(matrix<dims, Type>& mat) {
//
//
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.SinInit[typeCode]) {
//            GlobalGPUManager.initSin_All(typeCode);
//        }
//
//        matrix<dims, Type> output;
//        output.total_size = mat.total_size;
//        output.buffer = new Type[mat.total_size];
//        output.buildMetalBuffer();
//        memcpy(output.shape, mat.shape, sizeof(size_m) * dims);
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(mat.total_size, 1, 1);
//
//        [commandEncoder setBuffer:output.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:mat.metalBuffer offset:0 atIndex:1];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.SinComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//        return output;
//    }
//
//    matrix<dims-1, Type> Sum(int axis) {
//        if (axis < 0){
//            axis += dims;
//        }
//        if ((dims-1 < axis)) {
//            std::cerr << "matrix: Axis should not excede Dims of " << dims <<
//            "\n"; throw;
//        }
//
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.SumInit[typeCode]) {
//            GlobalGPUManager.initSum_All(typeCode);
//        }
//
//        matrix<dims-1, Type> output;
//        memcpy(output.shape, shape, axis * sizeof(size_m));
//        memcpy(output.shape + axis, shape + axis + 1, (dims-axis) *
//        sizeof(size_m));
//
//        output.total_size = output.accumul(0, dims-1);
//        output.buffer = new Type[output.total_size];
//        memset(output.buffer, 0, output.total_size * sizeof(Type));
//        output.buildMetalBuffer();
//        std::cout << output.total_size << "\n";
//
//        size_t ElStride = accumul(axis+1, dims);
//
//        size_t noOfOpp = shape[axis];
//        size_t axisStride;
//        if (axis != dims-1) {
//            axisStride = 1;
//        }
//        else {
//            axisStride = shape[axis];
//        }
//
//        size_t inputStrides[dims-1];
//        size_t acc = 1;
//        for (int i = dims-2; i >= 0; i--) {
//            inputStrides[i] = acc;
//            acc *= output.shape[i];
//        }
//
//        size_t maskedStrides[dims-1];
//        memcpy(maskedStrides, inputStrides, sizeof(size_m) * (dims-1));
//
//        acc = 1;
//        for (int i = 0; i < axis; i++) {
//            maskedStrides[i] *= shape[axis];
//        }
////        std::cout << "AxStride: " << axisStride << " ElStride: " << ElStride
///<< " noOfOpp: " << noOfOpp << "\n"; /        printArray(inputStrides,
/// dims-1); /        printArray(maskedStrides, dims-1);
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(output.total_size, 1, 1);
//
//        size_t outputDims = dims -1;
//        [commandEncoder setBuffer:output.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBytes:&axisStride length: sizeof(size_m)
//        atIndex:2]; [commandEncoder setBytes:&ElStride length: sizeof(size_m)
//        atIndex:3]; [commandEncoder setBytes:&noOfOpp length: sizeof(size_m)
//        atIndex:4]; [commandEncoder setBytes:&inputStrides length: (dims-1) *
//        sizeof(size_m) atIndex:5]; [commandEncoder setBytes:&maskedStrides
//        length: (dims-1)* sizeof(size_m) atIndex:6]; [commandEncoder
//        setBytes:&outputDims length:  sizeof(size_m) atIndex:7];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.SumComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//
//
//        return output;
//    }
//
//
//    matrix<dims, Type> T() const {
//        size_t axis[dims];
//
//
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.TransposeInit[typeCode]) {
//            GlobalGPUManager.initTransposeAll(typeCode);
//        }
//
//        matrix<dims, Type> output;
//        output.total_size = total_size;
//        output.buffer = new Type[total_size];
//        output.buildMetalBuffer();
//
//
//
//        size_t inputStrides[dims];
//        size_t acc = 1;
//        for (int i = dims-1; i >= 0; i--) {
//            inputStrides[i] = acc;
//            acc *= shape[i];
//            axis[dims-1-i]=i;
//        }
//
//
//        acc = 1;
//        size_t outputStrides[dims];
//        for (int i = dims-1; i >= 0; i--) {
//            outputStrides[axis[i]] = acc;
//            if (*(axis + i) >= dims) {std::cerr << "matrix: Rearranged axis
//            should not increase dims" << "\n"; } acc *= shape[axis[i]];
//            output.shape[i] = shape[axis[i]];
//        }
//
//        int dimensions = dims;
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size, 1, 1);
//
//        [commandEncoder setBuffer:output.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBytes:inputStrides length:dims * sizeof(size_t)
//        atIndex:2]; [commandEncoder setBytes:outputStrides length:dims *
//        sizeof(size_t) atIndex:3]; [commandEncoder setBytes:&dimensions
//        length: sizeof(dims) atIndex:4]; [commandEncoder
//        setComputePipelineState:GlobalGPUManager.TransposeComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//
//
//        return output;
//    }
//
//
//    template<int kDims>
//    void conv(matrix<dims, Type>& result, const matrix<kDims, Type> &kernel,
//    int sepAxis = kDims, ConvMode mode = ConvMode::Same) {
//
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.ConvolveInit[typeCode]) {
//            GlobalGPUManager.initConvolve_All(typeCode);
//        }
//
//        size_m elementStride = accumul(sepAxis, dims);
//        size_m noOfOpp;
//        size_m newShape[dims];
//        switch (mode) {
//            case ConvMode::Same:
//                noOfOpp = accumul(0, sepAxis);
//                memcpy(newShape, shape, dims * sizeof(size_m));
//                break;
//            case ConvMode::Valid:
//                noOfOpp = 1;
//                for (size_m i = 0; i < sepAxis; ++i) {
//                    newShape[i] = shape[i] - (kernel.shape[i] - 1);
//                    noOfOpp *= newShape[i];
//                }
//                memcpy(newShape + sepAxis, shape + sepAxis, (dims - sepAxis) *
//                sizeof(size_m)); break;
//            case ConvMode::Full:
//                noOfOpp = 1;
//                for (size_m i = 0; i < sepAxis; ++i) {
//                    newShape[i] = shape[i] + (kernel.shape[i] - 1);
//                    noOfOpp *= newShape[i];
//                }
//                memcpy(newShape + sepAxis, shape + sepAxis, (dims - sepAxis) *
//                sizeof(size_m)); break;
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        MTLLogStateDescriptor *logStateDesc = [MTLLogStateDescriptor new];
//        logStateDesc.bufferSize = 1024*1024;
//        logStateDesc.level = MTLLogLevelInfo;
//        NSError* error = nil;
//        id<MTLLogState> logState = [GlobalGPUManager.metalDevice
//        newLogStateWithDescriptor:logStateDesc error:&error]; [logState
//        addLogHandler:^(NSString *substring, NSString *category,
//                                  MTLLogLevel level, NSString *message)
//        {
//        }];
//
//
//        MTLCommandBufferDescriptor *cbufDesc = [MTLCommandBufferDescriptor
//        new]; cbufDesc.logState = logState;
//
//        id<MTLCommandBuffer> commandBuffer = [commandQueue
//        commandBufferWithDescriptor:cbufDesc]; id<MTLComputeCommandEncoder>
//        commandEncoder = [commandBuffer computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(noOfOpp, 1, 1);
//
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:kernel.metalBuffer offset:0 atIndex:2];
//
//        [commandEncoder setBytes:&kernel.total_size length: sizeof(size_t)
//        atIndex:3]; [commandEncoder setBytes:shape length: kDims *
//        sizeof(size_m) atIndex:4]; [commandEncoder setBytes:kernel.shape
//        length:kDims * sizeof(size_m) atIndex:5]; if (sepAxis == dims) {
//            [commandEncoder setBytes:strides length:kDims * sizeof(size_m)
//            atIndex:6];
//        } else {
//            size_m stridesNew[kDims];
//            size_m acc = 1;
//            for (int i = kDims-1; i >= 0; i--) {
//                stridesNew[i] = acc;
//                acc *= shape[i];
//            }
//            [commandEncoder setBytes:stridesNew length:kDims * sizeof(size_m)
//            atIndex:6];
//        }
//        [commandEncoder setBytes:&elementStride length: sizeof(size_m)
//        atIndex:7]; [commandEncoder setBytes:&sepAxis length: sizeof(int)
//        atIndex:8];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.ConvolveComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    void Dot(matrix<dims, Type>& result, const matrix<dims, Type> &other, bool
//    TransposeB) {
//
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.GEMMAInit[typeCode]) {
//            GlobalGPUManager.initGEMMA_All(typeCode);
//        }
//
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(result.total_size, 1, 1);
//
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//
//        if (!TransposeB) {
//            matrix<dims, Type> B_transposed = other.T();
//            [commandEncoder setBuffer:B_transposed.metalBuffer offset:0
//            atIndex:2]; [commandEncoder setBytes:other.shape length:dims *
//            sizeof(size_m) atIndex:4];
//
//        } else {
//            size_m* reverseShapeBuffer = new size_m[dims];
//            reverseBuffer(other.shape, reverseShapeBuffer, dims);
//            [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:2];
//            [commandEncoder setBytes:reverseShapeBuffer length:dims *
//            sizeof(size_m) atIndex:4]; delete [] reverseShapeBuffer;
//        }
//
//        [commandEncoder setBytes:shape length:dims * sizeof(size_m)
//        atIndex:3];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.GEMMAComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    matrix<dims, Type> Dot(const matrix<dims, Type> &other) {
//        if (shape[dims - 1] != other.shape[0]) {
//            std::cerr << "ValueError: shapes (" ;
//            printShape(false);
//            std::cerr << ") and (";
//            other.printShape(false);
//            std::cerr << ") not aligned: "<< shape[dims-1]<<" (dim "<< dims-1
//            <<") != "<< other.shape[0] <<" (dim 0) \n"; throw;
//        }
//
//        matrix<dims, Type> result = matrix<dims, Type>::withShape({shape[0],
//        other.shape[1]}); Dot(result, other, false); return result;
//    }
//
//    matrix<dims, Type> Dot(const matrix<dims, Type> &other, bool TransposeB) {
//        if (shape[dims - 1] != other.shape[0]) {
//            std::cerr << "ValueError: shapes (" ;
//            printShape(false);
//            std::cerr << ") and (";
//            other.printShape(false);
//            std::cerr << ") not aligned: "<< shape[dims-1]<<" (dim "<< dims-1
//            <<") != "<< other.shape[0] <<" (dim 0) \n"; throw;
//        }
//
//        matrix<dims, Type> result = matrix<dims, Type>::withShape({shape[0],
//        other.shape[1]}); Dot(result, other, TransposeB); return result;
//    }
//
//    template <int dimsB, int resultDims>
//    void BrodcastedAdd(matrix<resultDims, Type>& result, const matrix<dimsB,
//    Type> &other) const {
////        result.parentNodes.push_back(std::make_shared<matrix<dims,
/// Type>>(*this)); /
/// result.parentNodes.push_back(std::make_shared<matrix<dimsB, Type>>(other));
/// /        result.gradFunc = [](matrix<dims, Type>& selfs) { / auto p1 =
/// selfs.parentNodes[0]->gradFunc ?
/// selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
/// selfs.parentNodes[0]->ones(); /            auto p2 =
/// selfs.parentNodes[1]->gradFunc ?
/// selfs.parentNodes[1]->gradFunc(*selfs.parentNodes[1]) :
/// selfs.parentNodes[1]->ones(); /            return p1 + p2; /        };
////
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.BrodcastedAddInit[typeCode]) {
//            GlobalGPUManager.initBrodcastedAddInit(typeCode);
//        }
//
//        if (resultDims != fmax(dims, dimsB)) {
//            std::invalid_argument("Incompatible dims of the result mat");
//            throw;
//        }
//
//        size_m* strideA = new size_m[resultDims];
//        size_m* strideB = new size_m[resultDims];
//
//        memcpy(strideA + (resultDims -  dims), strides, dims *
//        sizeof(size_m)); memcpy(strideB + (resultDims - dimsB), other.strides,
//        dimsB * sizeof(size_m));
//
//        for (int i = 0; i < resultDims; i++) {
//            // dims - i-1 < 0
//            if (dims < i+1) {
//                result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                strideA[resultDims-i-1] =0;
//            } else if (dimsB < i+1) {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//                strideB[resultDims-i-1] =0;
//            } else if (shape[dims-i-1] != other.shape[dimsB-i-1]) {
//                if (shape[dims-i-1] == 1) {
//                    result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                    strideA[resultDims-i-1] =0;
//                } else if (other.shape[dimsB-i-1] == 1) {
//                    result.shape[resultDims-i-1] = shape[dims-i-1];
//                    strideB[resultDims-i-1] =0;
//                } else {
//                    std::invalid_argument("Incompatible shapes for
//                    broadcasting");
//                }
//            } else {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//            }
//        }
//
//        result.calcStrides();
//        if (result.total_size != result.accumul(0, resultDims)) {
//            result.total_size = result.accumul(0, resultDims);
//            if (result.buffer) {delete [] result.buffer; }
//            result.buffer = new Type[result.total_size];
//            result.buildMetalBuffer();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(result.total_size, 1, 1);
//        int rDims = resultDims;
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:2];
//        [commandEncoder setBytes:result.strides length:resultDims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:strideA
//        length:resultDims * sizeof(size_m) atIndex:4]; [commandEncoder
//        setBytes:strideB length:resultDims * sizeof(size_m) atIndex:5];
//        [commandEncoder setBytes:&rDims length:sizeof(int) atIndex:6];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.BrodcastedAddComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    template <int dimsB, int resultDims>
//    void BrodcastedSub(matrix<resultDims, Type>& result, const matrix<dimsB,
//    Type> &other) const {
////        result.parentNodes.push_back(std::make_shared<matrix<dims,
/// Type>>(*this)); /
/// result.parentNodes.push_back(std::make_shared<matrix<dimsB, Type>>(other));
/// /        result.gradFunc = [](matrix<dims, Type>& selfs) { / auto p1 =
/// selfs.parentNodes[0]->gradFunc ?
/// selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
/// selfs.parentNodes[0]->ones(); /            auto p2 =
/// selfs.parentNodes[1]->gradFunc ?
/// selfs.parentNodes[1]->gradFunc(*selfs.parentNodes[1]) :
/// selfs.parentNodes[1]->ones(); /            return p1 + p2; /        };
////
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.BrodcastedSubInit[typeCode]) {
//            GlobalGPUManager.initBrodcastedSubInit(typeCode);
//        }
//
//        if (resultDims != fmax(dims, dimsB)) {
//            std::invalid_argument("Incompatible dims of the result mat");
//            throw;
//        }
//
//        size_m* strideA = new size_m[resultDims];
//        size_m* strideB = new size_m[resultDims];
//
//        memcpy(strideA + (resultDims -  dims), strides, dims *
//        sizeof(size_m)); memcpy(strideB + (resultDims - dimsB), other.strides,
//        dimsB * sizeof(size_m));
//
//        for (int i = 0; i < resultDims; i++) {
//            // dims - i-1 < 0
//            if (dims < i+1) {
//                result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                strideA[resultDims-i-1] =0;
//            } else if (dimsB < i+1) {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//                strideB[resultDims-i-1] =0;
//            } else if (shape[dims-i-1] != other.shape[dimsB-i-1]) {
//                if (shape[dims-i-1] == 1) {
//                    result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                    strideA[resultDims-i-1] =0;
//                } else if (other.shape[dimsB-i-1] == 1) {
//                    result.shape[resultDims-i-1] = shape[dims-i-1];
//                    strideB[resultDims-i-1] =0;
//                } else {
//                    std::invalid_argument("Incompatible shapes for
//                    broadcasting");
//                }
//            } else {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//            }
//        }
//
//        result.calcStrides();
//        if (result.total_size != result.accumul(0, resultDims)) {
//            result.total_size = result.accumul(0, resultDims);
//            if (result.buffer) {delete [] result.buffer; }
//            result.buffer = new Type[result.total_size];
//            result.buildMetalBuffer();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(result.total_size, 1, 1);
//        int rDims = resultDims;
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:2];
//        [commandEncoder setBytes:result.strides length:resultDims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:strideA
//        length:resultDims * sizeof(size_m) atIndex:4]; [commandEncoder
//        setBytes:strideB length:resultDims * sizeof(size_m) atIndex:5];
//        [commandEncoder setBytes:&rDims length:sizeof(int) atIndex:6];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.BrodcastedSubComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    template <int dimsB, int resultDims>
//    void BrodcastedMul(matrix<resultDims, Type>& result, const matrix<dimsB,
//    Type> &other) const {
////        result.parentNodes.push_back(std::make_shared<matrix<dims,
/// Type>>(*this)); /
/// result.parentNodes.push_back(std::make_shared<matrix<dimsB, Type>>(other));
/// /        result.gradFunc = [](matrix<dims, Type>& selfs) { / auto p1 =
/// selfs.parentNodes[0]->gradFunc ?
/// selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
/// selfs.parentNodes[0]->ones(); /            auto p2 =
/// selfs.parentNodes[1]->gradFunc ?
/// selfs.parentNodes[1]->gradFunc(*selfs.parentNodes[1]) :
/// selfs.parentNodes[1]->ones(); /            return p1 + p2; /        };
////
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.BrodcastedMulInit[typeCode]) {
//            GlobalGPUManager.initBrodcastedMulInit(typeCode);
//        }
//
//        if (resultDims != fmax(dims, dimsB)) {
//            std::invalid_argument("Incompatible dims of the result mat");
//            throw;
//        }
//
//        size_m* strideA = new size_m[resultDims];
//        size_m* strideB = new size_m[resultDims];
//
//        memcpy(strideA + (resultDims -  dims), strides, dims *
//        sizeof(size_m)); memcpy(strideB + (resultDims - dimsB), other.strides,
//        dimsB * sizeof(size_m));
//
//        for (int i = 0; i < resultDims; i++) {
//            // dims - i-1 < 0
//            if (dims < i+1) {
//                result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                strideA[resultDims-i-1] =0;
//            } else if (dimsB < i+1) {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//                strideB[resultDims-i-1] =0;
//            } else if (shape[dims-i-1] != other.shape[dimsB-i-1]) {
//                if (shape[dims-i-1] == 1) {
//                    result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                    strideA[resultDims-i-1] =0;
//                } else if (other.shape[dimsB-i-1] == 1) {
//                    result.shape[resultDims-i-1] = shape[dims-i-1];
//                    strideB[resultDims-i-1] =0;
//                } else {
//                    std::invalid_argument("Incompatible shapes for
//                    broadcasting");
//                }
//            } else {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//            }
//        }
//
//        result.calcStrides();
//        if (result.total_size != result.accumul(0, resultDims)) {
//            result.total_size = result.accumul(0, resultDims);
//            if (result.buffer) {delete [] result.buffer; }
//            result.buffer = new Type[result.total_size];
//            result.buildMetalBuffer();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(result.total_size, 1, 1);
//        int rDims = resultDims;
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:2];
//        [commandEncoder setBytes:result.strides length:resultDims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:strideA
//        length:resultDims * sizeof(size_m) atIndex:4]; [commandEncoder
//        setBytes:strideB length:resultDims * sizeof(size_m) atIndex:5];
//        [commandEncoder setBytes:&rDims length:sizeof(int) atIndex:6];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.BrodcastedMulComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    template <int dimsB, int resultDims>
//    void BrodcastedDiv(matrix<resultDims, Type>& result, const matrix<dimsB,
//    Type> &other) const {
////        result.parentNodes.push_back(std::make_shared<matrix<dims,
/// Type>>(*this)); /
/// result.parentNodes.push_back(std::make_shared<matrix<dimsB, Type>>(other));
/// /        result.gradFunc = [](matrix<dims, Type>& selfs) { / auto p1 =
/// selfs.parentNodes[0]->gradFunc ?
/// selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
/// selfs.parentNodes[0]->ones(); /            auto p2 =
/// selfs.parentNodes[1]->gradFunc ?
/// selfs.parentNodes[1]->gradFunc(*selfs.parentNodes[1]) :
/// selfs.parentNodes[1]->ones(); /            return p1 + p2; /        };
////
//        uint8_t typeCode = get_dtype_code<Type>();
//
//        if (!GlobalGPUManager.BrodcastedDivInit[typeCode]) {
//            GlobalGPUManager.initBrodcastedDivInit(typeCode);
//        }
//
//        if (resultDims != fmax(dims, dimsB)) {
//            std::invalid_argument("Incompatible dims of the result mat");
//            throw;
//        }
//
//        size_m* strideA = new size_m[resultDims];
//        size_m* strideB = new size_m[resultDims];
//
//        memcpy(strideA + (resultDims -  dims), strides, dims *
//        sizeof(size_m)); memcpy(strideB + (resultDims - dimsB), other.strides,
//        dimsB * sizeof(size_m));
//
//        for (int i = 0; i < resultDims; i++) {
//            // dims - i-1 < 0
//            if (dims < i+1) {
//                result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                strideA[resultDims-i-1] =0;
//            } else if (dimsB < i+1) {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//                strideB[resultDims-i-1] =0;
//            } else if (shape[dims-i-1] != other.shape[dimsB-i-1]) {
//                if (shape[dims-i-1] == 1) {
//                    result.shape[resultDims-i-1] = other.shape[dimsB-i-1];
//                    strideA[resultDims-i-1] =0;
//                } else if (other.shape[dimsB-i-1] == 1) {
//                    result.shape[resultDims-i-1] = shape[dims-i-1];
//                    strideB[resultDims-i-1] =0;
//                } else {
//                    std::invalid_argument("Incompatible shapes for
//                    broadcasting");
//                }
//            } else {
//                result.shape[resultDims-i-1] = shape[dims-i-1];
//            }
//        }
//
//        result.calcStrides();
//        if (result.total_size != result.accumul(0, resultDims)) {
//            result.total_size = result.accumul(0, resultDims);
//            if (result.buffer) {delete [] result.buffer; }
//            result.buffer = new Type[result.total_size];
//            result.buildMetalBuffer();
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(result.total_size, 1, 1);
//        int rDims = resultDims;
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:2];
//        [commandEncoder setBytes:result.strides length:resultDims *
//        sizeof(size_m) atIndex:3]; [commandEncoder setBytes:strideA
//        length:resultDims * sizeof(size_m) atIndex:4]; [commandEncoder
//        setBytes:strideB length:resultDims * sizeof(size_m) atIndex:5];
//        [commandEncoder setBytes:&rDims length:sizeof(int) atIndex:6];
//
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.BrodcastedDivComputeState[typeCode]];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    void Add(matrix<dims, Type>& result, const matrix<dims, Type> &other) {
//
//        result.parentNodes.push_back(std::make_shared<matrix<dims,
//        Type>>(*this));
//        result.parentNodes.push_back(std::make_shared<matrix<dims,
//        Type>>(other)); result.gradFunc = [](matrix<dims, Type>& selfs) {
//            auto p1 = selfs.parentNodes[0]->gradFunc ?
//            selfs.parentNodes[0]->gradFunc(*selfs.parentNodes[0]) :
//            selfs.parentNodes[0]->ones(); auto p2 =
//            selfs.parentNodes[1]->gradFunc ?
//            selfs.parentNodes[1]->gradFunc(*selfs.parentNodes[1]) :
//            selfs.parentNodes[1]->ones(); return p1 + p2;
//        };
//
//        id<MTLComputePipelineState> computeState;
//        if constexpr (std::is_integral<Type>::value) {
//            if (!GlobalGPUManager.AddIntInit) {
//                GlobalGPUManager.initAddInt();
//            }
//            computeState = GlobalGPUManager.AddIntCompute;
//        } else if constexpr (std::is_floating_point<Type>::value) {
//            if (!GlobalGPUManager.AddFloatInit) {
//                GlobalGPUManager.initAddFloat();
//            }
//            computeState = GlobalGPUManager.AddFloatCompute;
//        } else {
//            std::cerr << "matrix: Type not supported" << "\n";
//        }
//
//
//
////        id<MTLBuffer> buffer1 = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:buffer length:total_size*sizeof(Type)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }]; /        id<MTLBuffer> buffer2 =
///[GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:other.buffer
/// length:other.total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }]; /
/// id<MTLBuffer> buffer3 = [GlobalGPUManager.metalDevice
/// newBufferWithBytesNoCopy:result.buffer length:total_size*sizeof(Type)
/// options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull pointer,
/// NSUInteger length) { /        }];
//
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(total_size, 1, 1);
//
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:other.metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:2];
//        [commandEncoder setComputePipelineState:computeState];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//    }
//
//    template<int dimsB>
//    matrix<dims, Type> operator+(const matrix<dimsB, Type> &other) requires
//    (dims > dimsB) {
//        matrix<dims, Type> result;
//        BrodcastedAdd(result, other);
//        return result;
//    }
//
//    template<int dimsB>
//    matrix<dimsB, Type> operator+(const matrix<dimsB, Type> &other) requires
//    (dims < dimsB) {
//        matrix<dimsB, Type> result;
//        BrodcastedAdd(result, other);
//        return result;
//    }
//
//    matrix<dims, Type> operator+(const Type value) {
//        matrix<dims, Type> result;
//        auto other = matrix<0, Type>(value);
//        BrodcastedAdd(result, other);
//        return result;
//    }
//    friend matrix<dims, Type> operator+(Type value, const matrix<dims, Type>&
//    mat) {
//        matrix<dims, Type> result;
//        auto other = matrix<0, Type>(value);
//        mat.BrodcastedAdd(result, other);
//        return result;
//    }
//
//    matrix<dims, Type> operator+(const matrix<dims, Type> &other) {
//        matrix<dims, Type> result;
//        if (total_size == other.total_size) {
//            result.buffer = new Type[total_size];
//            result.total_size = total_size;
//            result.metalBuffer = [GlobalGPUManager.metalDevice
//            newBufferWithBytesNoCopy:result.buffer length:total_size *
//            sizeof(Type) options:MTLResourceStorageModeShared
//            deallocator:^(void * _Nonnull pointer, NSUInteger length) {
//            }];
//            memcpy(result.shape, shape, sizeof(size_m) * dims);
//            Add(result, other);
//        } else {
//            BrodcastedAdd(result, other);
//        }
//
////        id<MTLDevice> metalDevice = MTLCreateSystemDefaultDevice();
////
////        id<MTLBuffer> buffer1 = [metalDevice newBufferWithBytesNoCopy:buffer
/// length:total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }]; /
/// id<MTLBuffer> buffer2 = [metalDevice newBufferWithBytesNoCopy:other.buffer
/// length:other.total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }]; /
/// id<MTLBuffer> buffer3 = [metalDevice newBufferWithBytesNoCopy:result.buffer
/// length:total_size*sizeof(Type) options:MTLResourceStorageModeShared
/// deallocator:^(void * _Nonnull pointer, NSUInteger length) { /        }];
////
////        id<MTLLibrary> lib = [metalDevice newDefaultLibrary];
////        id<MTLFunction> func1;
////
////        if constexpr (std::is_integral<Type>::value) {
////            func1 = [lib newFunctionWithName:@"AddGPU_I"];
////        } else if constexpr (std::is_floating_point<Type>::value) {
////            func1 = [lib newFunctionWithName:@"AddGPU_F"];
////        } else {
////            func1 = [lib newFunctionWithName:@"AddGPU_C"];
////        }
////
////
////        NSError *error = nil;
////        id<MTLComputePipelineState> computeState = [metalDevice
/// newComputePipelineStateWithFunction:func1 error:&error];
////
////        if (error) {
////            NSLog(@"Adder: %@", error.localizedDescription);
////        }
////
////        id<MTLCommandQueue> commandQueue = [metalDevice newCommandQueue];
////        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
////        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
/// computeCommandEncoder];
////
////        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
////        auto _dispatchExecutionSize =  MTLSizeMake(total_size, 1, 1);
////
////        [commandEncoder setBuffer:buffer1 offset:0 atIndex:0];
////        [commandEncoder setBuffer:buffer2 offset:0 atIndex:1];
////        [commandEncoder setBuffer:buffer3 offset:0 atIndex:2];
////        [commandEncoder setComputePipelineState:computeState];
////        [commandEncoder dispatchThreads:_dispatchExecutionSize
////                  threadsPerThreadgroup:_threadsPerThreadgroup];
////
////        [commandEncoder endEncoding];
////        [commandBuffer commit];
////        [commandBuffer waitUntilCompleted];
//
//        return result;
//    }
//
//    template<int dimsB>
//    matrix<dims, Type> operator*(const matrix<dimsB, Type> &other) requires
//    (dims > dimsB) {
//        matrix<dims, Type> result;
//        BrodcastedMul(result, other);
//        return result;
//    }
//
//    template<int dimsB>
//    matrix<dimsB, Type> operator*(const matrix<dimsB, Type> &other) requires
//    (dims < dimsB) {
//        matrix<dimsB, Type> result;
//        BrodcastedMul(result, other);
//        return result;
//    }
//
//    matrix<dims, Type> operator*(const Type value) {
//        matrix<dims, Type> result;
//        auto other = matrix<0, Type>(value);
//        BrodcastedMul(result, other);
//        return result;
//    }
//    friend matrix<dims, Type> operator*(Type value, const matrix<dims, Type>&
//    mat) {
//        matrix<dims, Type> result;
//        auto other = matrix<0, Type>(value);
//        mat.BrodcastedMul(result, other);
//        return result;
//    }
//
//
//    matrix<dims, Type> operator*(const matrix<dims, Type>& other) {
//        if (total_size == other.total_size) {
//            return MulMat(other);
//        } else {
//            matrix<dims, Type> result;
//            BrodcastedMul(result, other);
//            return result;
//        }
//    }
//
//
//    template <size_t D = dims, typename = std::enable_if_t<(D > 1)>>
//    matrix<dims-1, Type> operator[] (int i) {
//        if (i < 0) {
//            i = shape[0] + i;
//        }
//        if (i >= shape[0]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//        matrix<dims-1, Type> result;
//        result.total_size = accumul(1, dims);
//        std::memcpy(result.shape, shape + 1, sizeof(size_m) * (dims-1));
//        result.buffer = buffer + result.total_size * i;
//        flags |= (1u << 0);      // sets bit 0 to
//        result.metalBuffer = [GlobalGPUManager.metalDevice
//        newBufferWithBytesNoCopy:result.buffer length:result.total_size *
//        sizeof(Type) options:MTLResourceStorageModeShared deallocator:^(void *
//        _Nonnull pointer, NSUInteger length) {
//        }];
//        return result;
//    }
//
//    template <size_t D = dims, typename = std::enable_if_t<(D == 1)>>
//    Type& operator[] (int i) const {
//    #ifdef SAFE_MODE
//        if (i < 0) {
//            i = shape[0] + i;
//        }
//        if (i >= shape[0]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//    #endif
//        return buffer[i];
//    }
//
//    template <size_t D = dims, typename = std::enable_if_t<(D == 2)>>
//    Type& operator[] (int i, int j) const {
//    #ifdef SAFE_MODE
//        if (i < 0) {
//            i = shape[0] + i;
//        }
//        if (i >= shape[0]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//    #endif
//        return buffer[shape[1] * i + j];
//    }
//
//    template <size_t D = dims, typename = std::enable_if_t<(D == 4)>>
//    Type& operator[] (int i, int j, int k, int l) const {
//    #ifdef SAFE_MODE
//        if (i < 0) {
//            i = shape[0] + i;
//        }
//        if (i >= shape[0]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//
//        if (j < 0) {
//            j = shape[1] + j;
//        }
//        if (j >= shape[1]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//
//        if (k < 0) {
//            k = shape[2] + k;
//        }
//        if (k >= shape[2]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//    #endif
//        return buffer[strides[0] * i + strides[1] * j + strides[2] * k +
//        strides[3] * l];
//    }
//
//    template <size_t D = dims, typename = std::enable_if_t<(D > 2)>>
//    matrix<dims-2, Type> operator[] (int i, int j) const {
//    #ifdef SAFE_MODE
//        if (i < 0) {
//            i = shape[0] + i;
//        }
//        if (i >= shape[0]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//
//        if (j < 0) {
//            j = shape[1] + j;
//        }
//        if (j >= shape[1]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//    #endif
//        matrix<dims-2, Type> slicedMat;
//        slicedMat.buffer = buffer + strides[0] * i + strides[1] * j;
//        memcpy(slicedMat.strides, strides + 2, (dims-2) *sizeof(size_m));
//        memcpy(slicedMat.shape, shape + 2, (dims-2) *sizeof(size_m));
//        slicedMat.total_size = strides[1];
//        slicedMat.buildMetalBuffer();
//        return slicedMat;
//    }
//
//    template <size_t D = dims, typename = std::enable_if_t<(D > 3)>>
//    matrix<dims-3, Type> operator[] (int i, int j, int k) const {
//    #ifdef SAFE_MODE
//        if (i < 0) {
//            i = shape[0] + i;
//        }
//        if (i >= shape[0]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//
//        if (j < 0) {
//            j = shape[1] + j;
//        }
//        if (j >= shape[1]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//
//        if (k < 0) {
//            k = shape[2] + k;
//        }
//        if (k >= shape[2]) {
//            throw std::invalid_argument( "Index Out Of range" );
//        }
//    #endif
//        matrix<dims-3, Type> slicedMat;
//
//        slicedMat.buffer = buffer + strides[0] * i + strides[1] * j +
//        strides[2] * k; memcpy(slicedMat.strides, strides + 3, (dims-3)
//        *sizeof(size_m)); memcpy(slicedMat.shape, shape + 3, (dims-3)
//        *sizeof(size_m)); slicedMat.total_size = strides[2];
//        slicedMat.buildMetalBuffer();
//        return slicedMat;
//    }
//
//
//
//    ~matrix() {
////        std::cout << "Matrix Destroyed" << "\n";
//        if (flags & 0) {
//            delete [] buffer;
//        }
//
//    }
//
//    matrix(const matrix<dims, Type>& other) {
//        std::cout << "Copied" << "\n";
//        // copy constructor doesnt need to delete its buffer as  its called
//        only on uninitlised matricies
////        if () {
//            buffer = new Type[other.total_size];
//            total_size = other.total_size;
//            metalBuffer = [GlobalGPUManager.metalDevice
//            newBufferWithBytesNoCopy:buffer length:total_size * sizeof(Type)
//            options:MTLResourceStorageModeShared deallocator:^(void * _Nonnull
//            pointer, NSUInteger length) {
//            }];
//        gradFunc = other.gradFunc;
//        parentNodes = other.parentNodes;
////        } else if (total_size != other.total_size) {
////            // copy constructor doesnt need to delete it
//////            if (buffer) {
//////                delete [] buffer;
//////            }
////            buffer = new Type[other.total_size];
////            total_size = other.total_size;
////
////        }
//
//        memcpy(buffer, other.buffer, sizeof(Type) * total_size);
//        memcpy(shape, other.shape, sizeof(size_m) * dims);
//        memcpy(strides, other.strides, dims * sizeof(size_m));
//    }
//
//    matrix( matrix<dims, Type>&& other) {
//        std::cout << "Moved" << "\n";
//        if (buffer) {
//            delete [] buffer;
//        }
//        buffer = other.buffer;
//        other.buffer = nullptr;
//        memcpy(shape, other.shape, dims * sizeof(size_m));
//        memcpy(strides, other.strides, dims * sizeof(size_m));
//        metalBuffer = other.metalBuffer;
//        total_size = other.total_size;
//        gradFunc = std::move(other.gradFunc);
//        parentNodes = std::move(other.parentNodes);
//        other.~matrix();
//    }
//
//    // const fill
//    matrix<dims, Type>& operator=(Type value) {
//        if (flags & (1u << 1)) {
//            fill_nd_iterative(buffer, shape, strides, dims, value);
//        } else {
//            std::fill(buffer, buffer+total_size, value);
////            memset(buffer, 0, total_size * sizeof(Type));
//        }
//
//        return *this;
//    }
//
//    // copy assignment
//    matrix<dims, Type>& operator=(const matrix<dims, Type>& other) {
//
//        if (&other == this) { }
//        else if (total_size == other.total_size) {
//            std::cout << "Copy Assignment" << "\n";
//            memcpy(buffer, other.buffer, total_size * sizeof(Type));
//            memcpy(shape, other.shape, dims * sizeof(size_m));
//            memcpy(strides, other.strides, dims * sizeof(size_m));
//            gradFunc = other.gradFunc;
//            parentNodes = other.parentNodes;
//            other.print();
//
//            print();
//
//        } else {
//            std::cout << "Copy Create Assignment" << "\n";
//            if (buffer) {
//                delete [] buffer;
//            }
//            total_size = other.total_size;
//            buffer = new Type[total_size];
//            buildMetalBuffer();
//            memcpy(buffer, other.buffer, total_size * sizeof(Type));
//            memcpy(shape, other.shape, dims * sizeof(size_m));
//            memcpy(strides, other.strides, dims * sizeof(size_m));
//            gradFunc = other.gradFunc;
//            parentNodes = other.parentNodes;
//        }
//
//        return *this;
//    }
//
//    matrix<dims, Type>& operator=(matrix<dims, Type>&& other) {
//        if (&other == this) { }
////        else if (total_size == other.total_size) {
////            std::cout << "Copy Assignment" << "\n";
////            memcpy(buffer, other.buffer, total_size * sizeof(Type));
////            memcpy(shape, other.shape, dims * sizeof(size_m));
////        } else {
//        std::cout << "Move Assignment" << "\n";
//        if (buffer && (flags & 0)) {
//            delete [] buffer;
//        }
//        buffer = other.buffer;
//        metalBuffer = other.metalBuffer;
//        flags = other.flags;
//        other.buffer = nullptr;
//        memcpy(shape, other.shape, dims * sizeof(size_m));
//        memcpy(strides, other.strides, dims * sizeof(size_m));
//        total_size = other.total_size;
//        gradFunc = std::move(other.gradFunc);
//        parentNodes = std::move(other.parentNodes);
//        other.~matrix();
//        return *this;
//    }
//
////    template <int d>
////    matrix<d, Type>& operator=(matrix<d, Type>&& other) {
////
////        this->~matrix();
////        return *other;
////    }
//
//    matrix<dims, Type> Derivative(matrix<dims, Type>& result, int axis, int
//    loopBack) {
//        size_t stride = accumul(axis+1, dims);
//        size_t max = shape[axis] - 1;
//        int lastResolve = loopBack;
//        if (!result.buffer) {
//            result.buffer = new Type[total_size];
//            result.total_size = total_size;
//            result.buildMetalBuffer();
//        }
//        else if (result.total_size != total_size) {
//            delete [] result.buffer;
//            result.buffer = new Type[total_size];
//            result.total_size = total_size;
//            result.buildMetalBuffer();
//        }
//
//        if (!compareShapes(result.shape)) {
//            memcpy(result.shape, shape, sizeof(size_m) * dims);
//        }
//
//
//        if (!GlobalGPUManager.DerivativeAllInit) {
//            GlobalGPUManager.initDerivativeAll();
//        }
//
//        int type = 0;
//
//        // for treating simd_float2 as 2 floats
//        int typeBias = 1;
//
//        if constexpr (std::is_integral<Type>::value) {
//            if (std::is_unsigned<Type>::value) {
//                type = 2;
//            } else {
//                type = 1;
//            }
//
//        } else if constexpr (std::is_floating_point<Type>::value) {
//            type = 0;
//        } else if constexpr (std::is_same<Type, simd_float2>::value) {
//            type = 0;
//            stride *= 2;
//            typeBias *= 2;
//        }
//        else {
//            std::cerr << "matrix: Type Not supported" << "\n";
//        }
//
//        id<MTLCommandQueue> commandQueue = GlobalGPUManager.gCommandQueue;
//        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
//        id<MTLComputeCommandEncoder> commandEncoder = [commandBuffer
//        computeCommandEncoder];
//
//        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
//        auto _dispatchExecutionSize =  MTLSizeMake(typeBias*total_size, 1, 1);
//
//        [commandEncoder setBuffer:result.metalBuffer offset:0 atIndex:0];
//        [commandEncoder setBuffer:metalBuffer offset:0 atIndex:1];
//        [commandEncoder setBytes:&stride length:sizeof(size_t) atIndex:2];
//        [commandEncoder setBytes:&max length:sizeof(size_t) atIndex:3];
//        [commandEncoder setBytes:&lastResolve length:sizeof(int) atIndex:4];
//
//
//
//        [commandEncoder setBytes:&type length:sizeof(int) atIndex:5];
//        [commandEncoder
//        setComputePipelineState:GlobalGPUManager.DerivativeAll];
//        [commandEncoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
//
//        [commandEncoder endEncoding];
//        [commandBuffer commit];
//        [commandBuffer waitUntilCompleted];
//
//        return result;
//    }
//
//    void SliceBuffer(Type* outBuff, Type* inBuff, size_t stride, size_t size,
//    uint rows) {
//        for (int i = 0; i < rows; i++) {
//            memcpy(outBuff + i * size, inBuff + i * stride, size *
//            sizeof(Type));
//        }
//    }
//
//
//
//    void SliceCopy(matrix<dims, Type>& slicedMat,
//    std::initializer_list<std::optional<std::pair<size_t, size_t>>> slice) {
//        uint index = 0;
//        size_t offsets[dims];
//        bool firstNonNullStrideFound = false;
//        memset(offsets, 0, dims * sizeof(size_m));
//        memcpy(slicedMat.shape, shape, dims * sizeof(size_m));
//        Type* MemArena;
//
//        for (auto i : slice) {
//            if (i.has_value()) {
//                offsets[index] = i->first;
//                size_t stride = slicedMat.accumul(index, dims);
//                slicedMat.shape[index] = i->second - i->first;
//                size_t size = slicedMat.accumul(index, dims);
//                uint noOfOp = slicedMat.accumul(0, index);
//                if (!firstNonNullStrideFound) {
//                    MemArena = new Type[slicedMat.accumul(index, dims)];
//                    SliceBuffer(MemArena, buffer + offsets[index] * stride,
//                    stride, size, noOfOp); firstNonNullStrideFound = true;
//                    index++;
//                    continue;
//
//                }
//                SliceBuffer(MemArena, MemArena + offsets[index] * stride,
//                stride, size, noOfOp);
//            }
//            index++;
//        }
//        slicedMat.calcStrides();
////        slicedMat.total_size = slicedMat.accumul(0, dims);
//        slicedMat.total_size = slicedMat.strides[0] * slicedMat.shape[0];
//        memcpy(slicedMat.buffer, MemArena, sizeof(Type) *
//        slicedMat.total_size);
//    }
//
//    matrix<dims, Type>
//    SliceCopy(std::initializer_list<std::optional<std::pair<size_t, size_t>>>
//    slice) {
//        uint index = 0;
//        size_t offsets[dims];
//        bool firstNonNullStrideFound = false;
//
//        size_t acc = 1;
//        for (auto i : slice) {
//            if (i.has_value()) {
//                acc *= i->second - i->first;
//            }
//            else {
//                acc *= shape[index];
//            }
//            index ++;
//        }
//
//        acc *= accumul(index, dims);
//        matrix<dims, Type> slicedMat(acc);
//
//        index = 0;
//        memset(offsets, 0, dims * sizeof(size_m));
//        memcpy(slicedMat.shape, shape, dims * sizeof(size_m));
//        Type* MemArena;
//
//        for (auto i : slice) {
//            if (i.has_value()) {
//                offsets[index] = i->first;
//                size_t stride = slicedMat.accumul(index, dims);
//                slicedMat.shape[index] = i->second - i->first;
//                size_t size = slicedMat.accumul(index, dims);
//                uint noOfOp = slicedMat.accumul(0, index);
//                std::cout << "Stride: " << stride << "size: " << size << "no
//                of Opp: " << noOfOp << "\n"; if (!firstNonNullStrideFound) {
//                    MemArena = new Type[slicedMat.accumul(index, dims)];
//                    SliceBuffer(MemArena, buffer + offsets[index] * stride,
//                    stride, size, noOfOp); firstNonNullStrideFound = true;
//                    index++;
//                    continue;
//
//                }
//                SliceBuffer(MemArena, MemArena + offsets[index] * stride,
//                stride, size, noOfOp);
//            }
//            index++;
//        }
//        slicedMat.calcStrides();
//        slicedMat.total_size = acc;
//        memcpy(slicedMat.buffer, MemArena, sizeof(Type) *
//        slicedMat.total_size); return slicedMat;
//    }
//
//    matrix<dims, Type>
//    Slice(std::initializer_list<std::optional<std::pair<size_t, size_t>>>
//    slice) {
//        uint index = 0;
//        size_m offsets[dims];
//        bool firstNonNullStrideFound = false;
//        memset(offsets, 0, dims * sizeof(size_m));
//
//        matrix<dims, Type> slicedMat;
//        for (auto i : slice) {
//            if (i.has_value()) {
//                slicedMat.shape[index] = i->second - i->first;
//                offsets[index] = i->first;
//            }
//            else {
//                slicedMat.shape[index] *= shape[index];
//            }
//            index ++;
//        }
//
//        memcpy(slicedMat.strides, strides, dims * sizeof(size_m));
//        slicedMat.total_size = slicedMat.accumul(0, dims);
//        slicedMat.buffer = buffer + dotArray(offsets, strides, dims);
//        return slicedMat;
//    }
//
////    void operator=(const matrix<dims, Type> &other) {
////        if (buffer && total_size == other.total_size) {
////            memcpy(buffer, other.buffer, other.total_size * sizeof(Type));
////            memcpy(shape, other.shape, dims * sizeof(size_m));
//////            delete [] other.buffer;
////
////        } else {
////            if (buffer) {
////                delete [] buffer;
////            }
////            buffer = new Type[other.total_size];
////            total_size = other.total_size;
////            memcpy(buffer, other.buffer, other.total_size * sizeof(Type));
////            memcpy(shape, other.shape, dims * sizeof(size_m));
////        }
////    }
//
//};

matrix matrix::conv(const matrix& input, const matrix& kernel, const std::vector<int>& stride, const std::vector<int>& padding, const std::vector<int>& kernel_dilation, const std::vector<int>& input_dilation, int groups, bool flip) {
    // symmetric padding: the same amount on the low and high side of every axis
    return conv(input, kernel, stride, ConvPadding{padding, padding}, kernel_dilation, input_dilation, groups, flip);
}

matrix matrix::conv(const matrix& input, const matrix& kernel, const std::vector<int>& stride_, const ConvPadding& padding_, const std::vector<int>& kernel_dilation_, const std::vector<int>& input_dilation_, int groups, bool flip) {
    // generic ND convolution, argument order as MLX's conv_general
    // input shape [batch, S1, S2, ..., SN, channels]
    // kernel shape [out_channel, K1, K2, ..., KN, in_channel]
    // stride, padding lows/highs, kernel_dilation, input_dilation lengths are N (or empty for the default)
    // N = input.dims - 2

    if (input.dims < 3) {
        throw std::invalid_argument("conv: input must be [batch, spatial..., channels], got " + std::to_string(input.dims) + " dims");
    }
    if (kernel.dims != input.dims) {
        throw std::invalid_argument("conv: kernel dims (" + std::to_string(kernel.dims) + ") must match input dims (" + std::to_string(input.dims) + ")");
    }

    int N = input.dims - 2;
    auto or_default = [N](const std::vector<int>& v, int value) { return v.empty() ? std::vector<int>(N, value) : v; };
    std::vector<int> stride = or_default(stride_, 1);
    std::vector<int> padding = or_default(padding_.lo, 0);     // low side: the only one the kernels use
    std::vector<int> padding_hi = or_default(padding_.hi, 0);  // high side: only grows the output
    std::vector<int> dilation_rhs = or_default(kernel_dilation_, 1);
    std::vector<int> dilation_lhs = or_default(input_dilation_, 1);
    if ((int)stride.size() != N || (int)padding.size() != N || (int)padding_hi.size() != N || (int)dilation_rhs.size() != N || (int)dilation_lhs.size() != N) {
        throw std::invalid_argument("conv: stride, padding (lows and highs), kernel_dilation and input_dilation must each have " + std::to_string(N) + " entries (or be empty)");
    }

    int in_c = (int)input.shape()[input.dims - 1];
    int out_c = (int)kernel.shape()[0];
    int kernel_in_c = (int)kernel.shape()[kernel.dims - 1];
    if (groups < 1) {
        throw std::invalid_argument("conv: groups must be >= 1, got " + std::to_string(groups));
    }
    if (in_c % groups != 0 || out_c % groups != 0) {
        throw std::invalid_argument("conv: in_channels (" + std::to_string(in_c) + ") and out_channels (" + std::to_string(out_c) + ") must both be divisible by groups (" + std::to_string(groups) + ")");
    }
    if (kernel_in_c != in_c / groups) {
        throw std::invalid_argument("conv: kernel's last axis (" + std::to_string(kernel_in_c) + ") must be in_channels / groups (" + std::to_string(in_c / groups) + ")");
    }

    matrix output(input.dims, input.type);
    output.shape()[0] = input.shape()[0];

    for (int i = 0; i < N; i++) {
        if (stride[i] < 1 || dilation_lhs[i] < 1 || dilation_rhs[i] < 1) {
            throw std::invalid_argument("conv: stride, kernel_dilation and input_dilation must be >= 1 (axis " + std::to_string(i) + ")");
        }
        int dialated_input = dilation_lhs[i] * ((int)input.shape()[i + 1] - 1) + 1;
        int dialated_kernel = dilation_rhs[i] * ((int)kernel.shape()[i + 1] - 1) + 1;

        int span = dialated_input + padding[i] + padding_hi[i] - dialated_kernel;
        // C++ division truncates toward zero, so a negative span would still give a size of 1
        if (span < 0) {
            throw std::invalid_argument("conv: dilated kernel (" + std::to_string(dialated_kernel) + ") is larger than the padded, dilated input (" + std::to_string(dialated_input + padding[i] + padding_hi[i]) + ") on axis " + std::to_string(i));
        }
        output.shape()[i + 1] = span / stride[i] + 1;
    }

    output.shape()[input.dims - 1] = kernel.shape()[0];
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    output.tape = new ConvolvePrimitive(input, kernel, padding, padding_hi, stride, dilation_lhs, dilation_rhs, groups, flip);
    return output;
}

void matrix::conv_gpu(const matrix& kernel, matrix& output) {
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    int typeCode = (int)type;
    if (!GlobalGPUManager.ConvInit[typeCode]) {
        GlobalGPUManager.initConv(typeCode);
    }
    
    [commandEncoder setComputePipelineState:GlobalGPUManager.ConvComputeState[typeCode]];
    
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    int groups = prim->groups;
    
    // N = output.dims - 2
    int N = output.dims - 2;
    int num_spatial_dims = N;
    
    // Calculate total spatial dimensions for thread grid
    size_t batch_and_remaining_spatial = output.shape()[0];
    for (int i = 1; i < N; i++) {
        batch_and_remaining_spatial *= output.shape()[i];
    }
    
    // Grid: [Channels, Last Spatial Dim, Batch * Remaining Spatial Dims]
    MTLSize gridSize = MTLSizeMake(output.shape()[output.dims - 1], output.shape()[N], batch_and_remaining_spatial);
    
    NSUInteger threadGroupSize = GlobalGPUManager.ConvComputeState[typeCode].maxTotalThreadsPerThreadgroup;
    if (threadGroupSize > gridSize.width) {
        threadGroupSize = gridSize.width;
    }
    MTLSize threadgroupSize = MTLSizeMake(threadGroupSize, 1, 1);
    
    setBufferOrBytes(commandEncoder, output, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, kernel, 2);

    [commandEncoder setBytes:shape() length:dims * sizeof(size_m) atIndex:3];
    [commandEncoder setBytes:kernel.shape() length:kernel.dims * sizeof(size_m) atIndex:4];
    [commandEncoder setBytes:output.shape() length:output.dims * sizeof(size_m) atIndex:5];
    
    [commandEncoder setBytes:prim->padding.data() length:prim->padding.size() * sizeof(int) atIndex:6];
    [commandEncoder setBytes:prim->stride.data() length:prim->stride.size() * sizeof(int) atIndex:7];
    [commandEncoder setBytes:prim->dilation_rhs.data() length:prim->dilation_rhs.size() * sizeof(int) atIndex:8];
    [commandEncoder setBytes:prim->dilation_lhs.data() length:prim->dilation_lhs.size() * sizeof(int) atIndex:15];
    [commandEncoder setBytes:&prim->flip length:sizeof(int) atIndex:16];
    [commandEncoder setBytes:&groups length:sizeof(int) atIndex:9];
    
    [commandEncoder setBytes:strides() length:dims * sizeof(size_m) atIndex:10];
    [commandEncoder setBytes:kernel.strides() length:kernel.dims * sizeof(size_m) atIndex:11];
    [commandEncoder setBytes:output.strides() length:output.dims * sizeof(size_m) atIndex:12];
    [commandEncoder setBytes:&num_spatial_dims length:sizeof(int) atIndex:13];
    
    int kernel_dot_totalsize = 1;
    for (int i = 1; i < kernel.dims; i++) {
        kernel_dot_totalsize *= kernel.shape()[i];
    }
    [commandEncoder setBytes:&kernel_dot_totalsize length:sizeof(int) atIndex:14];
    
    [commandEncoder dispatchThreads:gridSize threadsPerThreadgroup:threadgroupSize];
}

void matrix::conv_cpu(const matrix& kernel, matrix& output) const {
    ConvolvePrimitive* prim = (ConvolvePrimitive*)output.tape;
    const size_m* in_shape = shape();
    const size_m* kernel_shape = kernel.shape();
    const size_m* out_shape = output.shape();
    const size_m* in_strides = strides();
    const size_m* kernel_strides = kernel.strides();
    const size_m* out_strides = output.strides();
    const int* padding = prim->padding.data();
    const int* stride = prim->stride.data();
    const int* dilation = prim->dilation_rhs.data();
    const int* dilation_lhs = prim->dilation_lhs.data();
    int groups = prim->groups;
    int flip = prim->flip;

    int num_spatial_dims = output.dims - 2;

    size_t batch_and_remaining_spatial = out_shape[0];
    for (int i = 1; i < num_spatial_dims; i++) {
        batch_and_remaining_spatial *= out_shape[i];
    }

    int kernel_dot_size = 1;
    for (int i = 1; i < kernel.dims; i++) {
        kernel_dot_size *= kernel_shape[i];
    }

    int out_c = out_shape[num_spatial_dims+1];
    int in_c_per_group = kernel_shape[num_spatial_dims+1];

    // signed: padding sends in_index below 0 (the Metal kernel relies on uint wraparound)
    std::vector<int64_t> out_index(output.dims), in_index(output.dims);

    dispatch_type(output.type, output.buffer, [&](auto* outMat) {
        using T = std::remove_pointer_t<decltype(outMat)>;
        const T* inMat = (const T*)buffer;
        const T* Kernel = (const T*)kernel.buffer;

        // GID: [Channels, Last Spatial Dim, Batch * Spatial Dims(except last)]
        for (size_t gid_z = 0; gid_z < batch_and_remaining_spatial; gid_z++) {
            for (size_m gid_y = 0; gid_y < out_shape[num_spatial_dims]; gid_y++) {
                for (int oc = 0; oc < out_c; oc++) {
                    int group_idx = oc / (out_c / groups);
                    int in_c_start = group_idx * in_c_per_group;

                    T sum = 0;

                    int rem = (int)gid_z;

                    out_index[num_spatial_dims+1] = oc;
                    in_index[num_spatial_dims+1] = in_c_start;

                    out_index[num_spatial_dims] = gid_y;
                    in_index[num_spatial_dims] = out_index[num_spatial_dims] * stride[num_spatial_dims-1] + dilation[num_spatial_dims-1] * (kernel_shape[num_spatial_dims]/2) - padding[num_spatial_dims-1];

                    for (int i = num_spatial_dims-1; i >= 1; i--) {
                        out_index[i] = rem % out_shape[i];
                        in_index[i] = out_index[i] * stride[i-1] + dilation[i-1] * (kernel_shape[i]/2) - padding[i-1];
                        rem /= out_shape[i];
                    }

                    int b = rem;
                    out_index[0] = b;
                    in_index[0] = b;

                    int out_gid = 0;
                    for (int i = 0; i < num_spatial_dims+2; i++) {
                        out_gid += out_index[i] * out_strides[i];
                    }

                    for (int i = 0; i < kernel_dot_size; i++) {
                        int in_gid = b * in_strides[0];
                        int k_gid = oc * kernel_strides[0];

                        int kernel_idx_along_axis = (i % kernel_shape[num_spatial_dims+1]);
                        k_gid += kernel_idx_along_axis * kernel_strides[num_spatial_dims+1];
                        int rem_k = i / kernel_shape[num_spatial_dims+1];

                        in_gid += (in_c_start + kernel_idx_along_axis) * in_strides[num_spatial_dims+1];

                        bool valid = true;
                        for (int j = num_spatial_dims; j >= 1; j--) {
                            kernel_idx_along_axis = rem_k % kernel_shape[j];
                            int kernel_offset_along_axis = ( kernel_idx_along_axis - (int)(kernel_shape[j] / 2) ) * dilation[j-1];
                            int64_t sample = in_index[j] + kernel_offset_along_axis;
                            int64_t in_l = ((int64_t)in_shape[j] - 1) * dilation_lhs[j-1] + 1; // dialated input length along axis j
                            int64_t sample_ = sample / dilation_lhs[j-1]; // in non dialated input space
                            if (sample < 0 || sample >= in_l || sample != sample_ * dilation_lhs[j-1]) {valid = false; break;}
                            int k_read = flip ? ((int)kernel_shape[j] - 1 - kernel_idx_along_axis) : kernel_idx_along_axis; // flip: kernel back to front
                            k_gid += k_read * kernel_strides[j];
                            in_gid += sample_ * in_strides[j];
                            rem_k /= kernel_shape[j];
                        }

                        if (valid) {
                            sum += Kernel[k_gid] * inMat[in_gid];
                        }
                    }
                    outMat[out_gid] = sum;
                }
            }
        }
    });
}

matrix matrix::dft(const matrix& signal, int axis) {
    axis = axis < 0 ? axis + signal.dims : axis;
    int N = signal.shape()[axis];
    
    matrix n = matrix::linespace(0.0f, float(N - 1), N).astype(dtype::Int32);   // [N]

    // rows = k (frequency), cols = j (sample). k*j is reduced mod N in exact integers before it
    // becomes an angle: scaled first, k*j*2pi/N reaches ~N*2pi radians, where float32 loses ~1e-4.
    matrix kj = n.unsqueeze(-1) * n;                                             // [N, N]
    matrix angle = (kj - (kj / N) * N).astype(dtype::Float) * (-2.0f * float(M_PI) / N);
    matrix c = matrix::cos(angle), s = matrix::sin(angle);
    auto rows = [&](const matrix& m) { return m.moveaxis(axis, -1).unsqueeze(-2); };

    matrix re, im;
    if (is_complex(signal.type)) {
        // (a + ib)(cos + i sin) = (a cos - b sin) + i (a sin + b cos)
        matrix a = rows(matrix::real(signal)), b = rows(matrix::imag(signal));
        re = (a * c).sum(-1) - (b * s).sum(-1);
        im = (a * s).sum(-1) + (b * c).sum(-1);
    } else {
        matrix x = rows(signal);
        re = (x * c).sum(-1);
        im = (x * s).sum(-1);
    }
    return matrix::complex(re, im).moveaxis(-1, axis);
}

// MARK: Resample (generic ND nearest / N-linear resize)

// Scans backward from the last axis and returns the smallest index `k` such that every
// axis in [k, ndims-1] is both untouched by the resize (in_shape == out_shape) and
// contiguously packed in *both* the input and the output -- same collapsibility test
// collapse_dims() uses (Mods/Utils.mm), just walked from the inner axis outward instead
// of outer-to-inner, and checked against two independent stride arrays instead of one.
// A multi-axis identity tail (e.g. a packed [H,W,C] block, or separate trailing axes
// that just happen to also be contiguous) collapses to a single flat run this way, so
// resample_tail_backend_{cpu,gpu}() can loop it with one stride, same as a single-axis
// tail. Returns `ndims` when even the last axis alone isn't an eligible tail.
static uint32_t resample_collapsed_tail_start(const matrix& input, const matrix& output, uint32_t ndims) {
    if (ndims < 2) return ndims;
    if (input.shape()[ndims-1] != output.shape()[ndims-1]) return ndims;

    uint32_t k = ndims - 1;
    while (k > 0) {
        uint32_t i = k - 1;
        if (input.shape()[i] != output.shape()[i]) break;
        if (input.strides()[i] != input.strides()[k] * input.shape()[k]) break;
        if (output.strides()[i] != output.strides()[k] * output.shape()[k]) break;
        k = i;
    }
    return k;
}

// Opt-in fast path for resample_tail_backend_cpu()'s most common real case: a
// [H, W, C] image with C untouched. Only tried when the caller passes
// useAccelerateCPU=true to matrix::resample() (see ResamplePrimitive::useAccelerateCPU)
// -- never attempted by default. Apple Silicon's Accelerate/vImage offloads 2D
// resampling to the AMX matrix co-processor, which is dramatically faster than any
// hand-rolled scalar loop here. Returns false (caller falls through to the normal
// specialized loops) whenever the shape/dtype/layout isn't something vImage handles:
// vImageScale_<fmt> only exists for 1-channel and 4-channel images (no 3-channel/RGB
// variant -- see Accelerate/vImage's Geometry.h), and only for Float/UInt8 here since
// those are matrix's two image dtypes.
//
// CAVEAT (this is a real behavior difference, not just an implementation detail):
// vImageScale_<fmt> uses its own internal resampling grid convention, which is NOT
// the align-corners convention (out_idx * (in_size-1)/(out_size-1)) the rest of this
// file uses -- Apple's docs don't specify it exactly and there's no flag to select
// align-corners. So results from this path are a correct, good-quality resize, but
// will NOT bit-match the general/tail CPU loops or the Metal kernels for the same
// input. If exact cross-device/cross-path parity matters more than CPU throughput,
// force ExecutionDevice::METAL for image resamples, or extend the guard below to
// reject the case entirely.
static bool resample_try_vimage_tail(const matrix& input, matrix& output, ResampleMode mode, uint32_t leading_rank, size_m tail_size) {
    if (mode != ResampleMode::Linear) return false; // vImageScale has no true nearest-neighbor mode
    if (leading_rank != 2) return false;             // only a plain [H, W, tail] shape
    if (tail_size != 1 && tail_size != 4) return false; // vImage only has Planar (1) / ARGB (4) scalers
    if (input.type != dtype::Float && input.type != dtype::UInt8) return false;
    if (output.type != input.type) return false; // resample() never changes dtype; be defensive anyway
    // Rows must be pixel-packed (no per-pixel gaps) for both src and dst -- vImage's
    // rowBytes covers padding *between* rows, not gaps *within* a row.
    if (input.strides()[1] != tail_size || output.strides()[1] != tail_size) return false;

    size_t elem_size = dtype_size(input.type);
    vImage_Buffer src_buf = {
        (void*)input.buffer,
        (vImagePixelCount)input.shape()[0],
        (vImagePixelCount)input.shape()[1],
        (size_t)input.strides()[0] * elem_size,
    };
    vImage_Buffer dst_buf = {
        (void*)output.buffer,
        (vImagePixelCount)output.shape()[0],
        (vImagePixelCount)output.shape()[1],
        (size_t)output.strides()[0] * elem_size,
    };

    // kvImageNoFlags (not kvImageHighQualityResampling): vImageScale's docs call this
    // the cheaper/faster of the two, closer in spirit to a plain bilinear filter --
    // matches both this being a speed optimization and ResampleMode::Linear's intent
    // better than the pricier, more Lanczos-like high-quality mode would. Passing no
    // edging flag still gets defined kvImageEdgeExtend behavior for vImageScale_<fmt>
    // specifically (unlike vImage's rotate/warp functions, where it'd be undefined).
    vImage_Flags flags = kvImageNoFlags;
    vImage_Error err;
    if (tail_size == 1) {
        err = (input.type == dtype::Float)
            ? vImageScale_PlanarF(&src_buf, &dst_buf, nullptr, flags)
            : vImageScale_Planar8(&src_buf, &dst_buf, nullptr, flags);
    } else {
        err = (input.type == dtype::Float)
            ? vImageScale_ARGBFFFF(&src_buf, &dst_buf, nullptr, flags)
            : vImageScale_ARGB8888(&src_buf, &dst_buf, nullptr, flags);
    }
    return err == kvImageNoError;
}

matrix matrix::resample(const matrix& input, const std::vector<size_m>& new_shape, ResampleMode mode, bool useAccelerateCPU) {
    if (input.dims == 0) {
        // A 0-D scalar has no spatial content to interpolate -- nearest and linear
        // are indistinguishable for a constant field, so "resampling" a scalar to
        // any target shape is just broadcasting it there: every output element reads
        // the same value. Route to the existing lazy broadcast machinery
        // (BrodcastPrimitive, zero-copy stride-0 view) instead of matrix::repeating(),
        // which eagerly materializes a full copy -- resample() otherwise never
        // allocates until eval_cpu()/eval_metal() actually runs, so this keeps that
        // contract instead of being a special-cased exception to it. `mode` and
        // `useAccelerateCPU` are meaningless here (nothing to interpolate) and ignored.
        std::vector<size_m> target_shape = new_shape;
        return input.broadcast_toV2(target_shape.data(), (int)target_shape.size());
    }
    if ((int)new_shape.size() != (int)input.dims) {
        throw std::invalid_argument("matrix::resample: new_shape rank must match input rank");
    }
    if (input.dims > MAX_TENSOR_DIMS) {
        throw std::invalid_argument("matrix::resample: input rank must be within [1, MAX_TENSOR_DIMS]");
    }

    matrix output(input.dims, input.type);
    for (int i = 0; i < input.dims; i++) {
        output.shape()[i] = new_shape[i];
    }
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    ResamplePrimitive* prim = new ResamplePrimitive(input, mode, useAccelerateCPU);
    for (int i = 0; i < input.dims; i++) {
        size_m in_s = input.shape()[i];
        size_m out_s = new_shape[i];
        // Matches linspace(0, in_s-1, out_s): out_idx * scale == the continuous
        // source coordinate. Degenerates to 0 whenever either side is a single element.
        prim->scale[i] = (in_s > 1 && out_s > 1) ? (float)(in_s - 1) / (float)(out_s - 1) : 0.0f;
    }
    output.tape = prim;
    return output;
}

// Thin dispatcher: picks the identity-tail fast path or the general path, then the
// CPU or GPU backend for whichever one applies. All the actual work lives in
// resample_backend_{cpu,gpu}() and resample_tail_backend_{cpu,gpu}() below.
void matrix::resample(matrix& output, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = output.total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }

    uint32_t ndims = dims;

    // Collapse the maximal trailing run of untouched, contiguously-packed axes (e.g. a
    // packed [H,W,C] channel block, not just a single channel axis) into one flat tail.
    // Every element along that flattened run shares the exact same leading-axis
    // interpolation coordinates/weights, so they're computed once per leading position
    // and reused across the whole tail, instead of every element along it (and, for
    // linear mode, both the "floor" and identical "ceil" sample) redoing that math
    // independently like the general path does.
    uint32_t tail_start = resample_collapsed_tail_start(*this, output, ndims);
    size_m tail_size = 1;
    for (uint32_t i = tail_start; i < ndims; i++) { tail_size *= shape()[i]; }
    bool identity_tail = (tail_start < ndims) && (tail_start >= 1) && (tail_size > 1);

    if (identity_tail) {
        size_m in_tail_stride = strides()[ndims-1];
        size_m out_tail_stride = output.strides()[ndims-1];
        if (exec_device == ExecutionDevice::METAL) {
            resample_tail_backend_gpu(output, tail_start, tail_size, in_tail_stride, out_tail_stride);
        } else {
            resample_tail_backend_cpu(output, tail_start, tail_size, in_tail_stride, out_tail_stride);
        }
        return;
    }

    if (exec_device == ExecutionDevice::METAL) {
        resample_backend_gpu(output);
    } else {
        resample_backend_cpu(output);
    }
}

void matrix::resample_backend_gpu(matrix& output) {
    ResamplePrimitive* primit = static_cast<ResamplePrimitive*>(output.tape);
    ResampleMode mode = primit->mode;
    float* scale = primit->scale;
    uint32_t ndims = dims;

    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    int typeCode = (int)type;
    int kernel_code = ndims > 3 ? 3 : ((int)ndims - 1);
    bool linear = (mode == ResampleMode::Linear);

    id<MTLComputePipelineState> pipeline = nil;
    if (linear) {
        if (!GlobalGPUManager.ResampleLinearInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initResampleLinear_nd(typeCode, kernel_code);
        }
        pipeline = GlobalGPUManager.ResampleLinearComputeState_nd[typeCode][kernel_code];
        [commandEncoder setComputePipelineState:pipeline];
    } else {
        if (!GlobalGPUManager.ResampleNearestInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initResampleNearest_nd(typeCode, kernel_code);
        }
        pipeline = GlobalGPUManager.ResampleNearestComputeState_nd[typeCode][kernel_code];
        [commandEncoder setComputePipelineState:pipeline];
    }

    setBufferOrBytes(commandEncoder, output, 0); // dst
    setBufferOrBytes(commandEncoder, *this, 1); // src

    auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

    if (ndims == 1) {
        size_m out_stride = output.strides()[0];
        size_m in_stride = strides()[0];
        size_m in_shape0 = shape()[0];
        [commandEncoder setBytes:&out_stride length:sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&in_stride length:sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&in_shape0 length:sizeof(size_m) atIndex:4];
        // Nearest takes each axis's output size (it computes exact integer indices); linear the scale.
        if (linear) [commandEncoder setBytes:scale length:sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:sizeof(size_m) atIndex:5];
        _dispatchExecutionSize = MTLSizeMake(output.shape()[0], 1, 1);
    } else if (ndims == 2) {
        [commandEncoder setBytes:output.strides() length:2 * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:strides() length:2 * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:shape() length:2 * sizeof(size_m) atIndex:4];
        if (linear) [commandEncoder setBytes:scale length:2 * sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:2 * sizeof(size_m) atIndex:5];
        _dispatchExecutionSize = MTLSizeMake(output.shape()[1], output.shape()[0], 1);
    } else if (ndims == 3) {
        [commandEncoder setBytes:output.strides() length:3 * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:strides() length:3 * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:shape() length:3 * sizeof(size_m) atIndex:4];
        if (linear) [commandEncoder setBytes:scale length:3 * sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:3 * sizeof(size_m) atIndex:5];
        _dispatchExecutionSize = MTLSizeMake(output.shape()[2], output.shape()[1], output.shape()[0]);
    } else {
        [commandEncoder setBytes:output.strides() length:ndims * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:strides() length:ndims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:shape() length:ndims * sizeof(size_m) atIndex:4];
        if (linear) [commandEncoder setBytes:scale length:ndims * sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:ndims * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:output.shape() length:ndims * sizeof(size_m) atIndex:6];
        int ndim_i = (int)ndims;
        [commandEncoder setBytes:&ndim_i length:sizeof(int) atIndex:7];

        size_m threads_x = output.shape()[ndims-1];
        size_m threads_y = output.shape()[ndims-2];
        size_m threads_z = output.total_size / (threads_x * threads_y);
        _dispatchExecutionSize = MTLSizeMake(threads_x, threads_y, threads_z);
    }

    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
}

// Nearest source index along one axis, exactly: output i sits at i * (in - 1) / (out - 1) of the
// input (linspace(0, in - 1, out)), rounded half away from zero. Integer math, so exact .5 ties and
// large sizes pick the same element as the Metal kernels (resample_nearest_index in Resample.metal).
static inline size_m resample_nearest_index(size_m i, size_m in_size, size_m out_size) {
    if (in_size <= 1 || out_size <= 1) return 0;
    const uint64_t num = (uint64_t)i * (in_size - 1);
    const uint64_t den = out_size - 1;
    return (size_m)((2 * num + den) / (2 * den));
}

// CPU backend for the general (no identity tail) resample path. Rank-specialized like
// SinPrimitive's CPU backend (matrix::sin's CPU branch): a plain unrolled for-loop per
// rank up to 3, each hoisting the outer axes' index/weight math out of the inner loops
// instead of recomputing it, so there's no per-element modulo/division chain. Rank 4+
// falls back to the one generic modular-decomposition loop, which is what every rank
// used to run through -- still correct, just not worth hand-specializing further.
void matrix::resample_backend_cpu(matrix& output) {
    ResamplePrimitive* primit = static_cast<ResamplePrimitive*>(output.tape);
    ResampleMode mode = primit->mode;
    float* scale = primit->scale;
    uint32_t ndims = dims;

    dispatch_type(type, output.buffer, [&](auto *out_data) {
        using T = std::decay_t<decltype(*out_data)>;
        T* in_data = (T*)buffer;
        const size_m* out_shape_ = output.shape();
        const size_m* out_strides_ = output.strides();
        const size_m* in_shape_ = shape();
        const size_m* in_strides_ = strides();

        if (mode == ResampleMode::Nearest) {
            if (ndims == 1) {
                size_m out_s0 = out_strides_[0], in_s0 = in_strides_[0], in_sh0 = in_shape_[0];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    size_m in_i = resample_nearest_index(i, in_sh0, out_shape_[0]);
                    out_data[i * out_s0] = in_data[in_i * in_s0];
                }
            } else if (ndims == 2) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    size_m in_i = resample_nearest_index(i, in_sh0, out_shape_[0]);
                    size_m out_row = i * out_s0, in_row = in_i * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        size_m in_j = resample_nearest_index(j, in_sh1, out_shape_[1]);
                        out_data[out_row + j * out_s1] = in_data[in_row + in_j * in_s1];
                    }
                }
            } else if (ndims == 3) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1], out_s2 = out_strides_[2];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1], in_s2 = in_strides_[2];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1], in_sh2 = in_shape_[2];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    size_m in_i = resample_nearest_index(i, in_sh0, out_shape_[0]);
                    size_m out_plane = i * out_s0, in_plane = in_i * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        size_m in_j = resample_nearest_index(j, in_sh1, out_shape_[1]);
                        size_m out_row = out_plane + j * out_s1, in_row = in_plane + in_j * in_s1;
                        for (size_m k = 0; k < out_shape_[2]; k++) {
                            size_m in_k = resample_nearest_index(k, in_sh2, out_shape_[2]);
                            out_data[out_row + k * out_s2] = in_data[in_row + in_k * in_s2];
                        }
                    }
                }
            } else {
                for (size_t gid = 0; gid < output.total_size; gid++) {
                    size_m rem = (size_m)gid;
                    size_m out_off = 0;
                    size_m in_off = 0;
                    for (int i = (int)ndims - 1; i >= 0; i--) {
                        size_m out_idx = rem % out_shape_[i];
                        rem /= out_shape_[i];
                        out_off += out_idx * out_strides_[i];
                        size_m in_idx = resample_nearest_index(out_idx, in_shape_[i], out_shape_[i]);
                        in_off += in_idx * in_strides_[i];
                    }
                    out_data[out_off] = in_data[in_off];
                }
            }
        } else { // Linear
            if (ndims == 1) {
                size_m out_s0 = out_strides_[0], in_s0 = in_strides_[0], in_sh0 = in_shape_[0];
                float sc0 = scale[0];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    float coord = (float)i * sc0;
                    float f = std::floor(coord);
                    size_m fi = (size_m)f; if (fi >= in_sh0) fi = in_sh0 - 1;
                    size_m ci = fi + 1;    if (ci >= in_sh0) ci = in_sh0 - 1;
                    float frac = coord - f;
                    float sum = (float)in_data[fi * in_s0] * (1.0f - frac) + (float)in_data[ci * in_s0] * frac;
                    out_data[i * out_s0] = (T)sum;
                }
            } else if (ndims == 2) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1];
                float sc0 = scale[0], sc1 = scale[1];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    float coord0 = (float)i * sc0;
                    float f0 = std::floor(coord0);
                    size_m fi0 = (size_m)f0; if (fi0 >= in_sh0) fi0 = in_sh0 - 1;
                    size_m ci0 = fi0 + 1;    if (ci0 >= in_sh0) ci0 = in_sh0 - 1;
                    float frac0 = coord0 - f0;
                    size_m in_row_fi0 = fi0 * in_s0, in_row_ci0 = ci0 * in_s0;
                    size_m out_row = i * out_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        float coord1 = (float)j * sc1;
                        float f1 = std::floor(coord1);
                        size_m fi1 = (size_m)f1; if (fi1 >= in_sh1) fi1 = in_sh1 - 1;
                        size_m ci1 = fi1 + 1;    if (ci1 >= in_sh1) ci1 = in_sh1 - 1;
                        float frac1 = coord1 - f1;

                        float v00 = (float)in_data[in_row_fi0 + fi1 * in_s1];
                        float v01 = (float)in_data[in_row_fi0 + ci1 * in_s1];
                        float v10 = (float)in_data[in_row_ci0 + fi1 * in_s1];
                        float v11 = (float)in_data[in_row_ci0 + ci1 * in_s1];
                        float top = v00 * (1.0f - frac1) + v01 * frac1;
                        float bot = v10 * (1.0f - frac1) + v11 * frac1;
                        float sum = top * (1.0f - frac0) + bot * frac0;
                        out_data[out_row + j * out_s1] = (T)sum;
                    }
                }
            } else if (ndims == 3) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1], out_s2 = out_strides_[2];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1], in_s2 = in_strides_[2];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1], in_sh2 = in_shape_[2];
                float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    float coord0 = (float)i * sc0;
                    float f0 = std::floor(coord0);
                    size_m fi0 = (size_m)f0; if (fi0 >= in_sh0) fi0 = in_sh0 - 1;
                    size_m ci0 = fi0 + 1;    if (ci0 >= in_sh0) ci0 = in_sh0 - 1;
                    float frac0 = coord0 - f0;
                    size_m out_plane = i * out_s0;
                    size_m in_plane_fi0 = fi0 * in_s0, in_plane_ci0 = ci0 * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        float coord1 = (float)j * sc1;
                        float f1 = std::floor(coord1);
                        size_m fi1 = (size_m)f1; if (fi1 >= in_sh1) fi1 = in_sh1 - 1;
                        size_m ci1 = fi1 + 1;    if (ci1 >= in_sh1) ci1 = in_sh1 - 1;
                        float frac1 = coord1 - f1;
                        size_m out_row = out_plane + j * out_s1;
                        size_m base_fi0_fi1 = in_plane_fi0 + fi1 * in_s1;
                        size_m base_fi0_ci1 = in_plane_fi0 + ci1 * in_s1;
                        size_m base_ci0_fi1 = in_plane_ci0 + fi1 * in_s1;
                        size_m base_ci0_ci1 = in_plane_ci0 + ci1 * in_s1;
                        for (size_m k = 0; k < out_shape_[2]; k++) {
                            float coord2 = (float)k * sc2;
                            float f2 = std::floor(coord2);
                            size_m fi2 = (size_m)f2; if (fi2 >= in_sh2) fi2 = in_sh2 - 1;
                            size_m ci2 = fi2 + 1;    if (ci2 >= in_sh2) ci2 = in_sh2 - 1;
                            float frac2 = coord2 - f2;

                            float v000 = (float)in_data[base_fi0_fi1 + fi2 * in_s2];
                            float v001 = (float)in_data[base_fi0_fi1 + ci2 * in_s2];
                            float v010 = (float)in_data[base_fi0_ci1 + fi2 * in_s2];
                            float v011 = (float)in_data[base_fi0_ci1 + ci2 * in_s2];
                            float v100 = (float)in_data[base_ci0_fi1 + fi2 * in_s2];
                            float v101 = (float)in_data[base_ci0_fi1 + ci2 * in_s2];
                            float v110 = (float)in_data[base_ci0_ci1 + fi2 * in_s2];
                            float v111 = (float)in_data[base_ci0_ci1 + ci2 * in_s2];

                            float c00 = v000 * (1.0f - frac2) + v001 * frac2;
                            float c01 = v010 * (1.0f - frac2) + v011 * frac2;
                            float c10 = v100 * (1.0f - frac2) + v101 * frac2;
                            float c11 = v110 * (1.0f - frac2) + v111 * frac2;
                            float c0 = c00 * (1.0f - frac1) + c01 * frac1;
                            float c1 = c10 * (1.0f - frac1) + c11 * frac1;
                            float sum = c0 * (1.0f - frac0) + c1 * frac0;
                            out_data[out_row + k * out_s2] = (T)sum;
                        }
                    }
                }
            } else {
                size_m num_corners = 1u << ndims;
                for (size_t gid = 0; gid < output.total_size; gid++) {
                    size_m rem = (size_m)gid;
                    size_m out_off = 0;
                    size_m floor_idx[MAX_TENSOR_DIMS];
                    float frac[MAX_TENSOR_DIMS];
                    for (int i = (int)ndims - 1; i >= 0; i--) {
                        size_m out_idx = rem % out_shape_[i];
                        rem /= out_shape_[i];
                        out_off += out_idx * out_strides_[i];
                        float coord = (float)out_idx * scale[i];
                        float f = std::floor(coord);
                        size_m fi = (size_m)f;
                        if (fi >= in_shape_[i]) fi = in_shape_[i] - 1;
                        floor_idx[i] = fi;
                        frac[i] = coord - f;
                    }
                    float sum = 0.0f;
                    for (size_m corner = 0; corner < num_corners; corner++) {
                        float weight = 1.0f;
                        size_m in_off = 0;
                        for (int i = 0; i < (int)ndims; i++) {
                            bool bit = (corner >> i) & 1u;
                            size_m idx = floor_idx[i];
                            if (bit) {
                                size_m ceil_i = idx + 1;
                                if (ceil_i >= in_shape_[i]) ceil_i = in_shape_[i] - 1;
                                idx = ceil_i;
                                weight *= frac[i];
                            } else {
                                weight *= (1.0f - frac[i]);
                            }
                            in_off += idx * in_strides_[i];
                        }
                        if (weight != 0.0f) {
                            sum += weight * (float)in_data[in_off];
                        }
                    }
                    out_data[out_off] = (T)sum;
                }
            }
        }
    });
}

// GPU backend for the identity-tail fast path (see resample_collapsed_tail_start()).
void matrix::resample_tail_backend_gpu(matrix& output, uint32_t leading_rank, size_m tail_size, size_m in_tail_stride, size_m out_tail_stride) {
    ResamplePrimitive* primit = static_cast<ResamplePrimitive*>(output.tape);
    ResampleMode mode = primit->mode;
    float* scale = primit->scale;

    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    int typeCode = (int)type;
    int kernel_code = leading_rank > 3 ? 3 : ((int)leading_rank - 1);
    bool linear = (mode == ResampleMode::Linear);

    id<MTLComputePipelineState> pipeline = nil;
    if (linear) {
        if (!GlobalGPUManager.ResampleLinearTailInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initResampleLinearTail_nd(typeCode, kernel_code);
        }
        pipeline = GlobalGPUManager.ResampleLinearTailComputeState_nd[typeCode][kernel_code];
        [commandEncoder setComputePipelineState:pipeline];
    } else {
        if (!GlobalGPUManager.ResampleNearestTailInit_nd[typeCode][kernel_code]) {
            GlobalGPUManager.initResampleNearestTail_nd(typeCode, kernel_code);
        }
        pipeline = GlobalGPUManager.ResampleNearestTailComputeState_nd[typeCode][kernel_code];
        [commandEncoder setComputePipelineState:pipeline];
    }

    setBufferOrBytes(commandEncoder, output, 0); // dst
    setBufferOrBytes(commandEncoder, *this, 1); // src

    auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

    if (leading_rank == 1) {
        size_m out_stride0 = output.strides()[0];
        size_m in_stride0 = strides()[0];
        size_m in_shape0 = shape()[0];
        [commandEncoder setBytes:&out_stride0 length:sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&in_stride0 length:sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&in_shape0 length:sizeof(size_m) atIndex:4];
        // Nearest takes each axis's output size (it computes exact integer indices); linear the scale.
        if (linear) [commandEncoder setBytes:scale length:sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&tail_size length:sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&in_tail_stride length:sizeof(size_m) atIndex:7];
        [commandEncoder setBytes:&out_tail_stride length:sizeof(size_m) atIndex:8];
        _dispatchExecutionSize = MTLSizeMake(output.shape()[0], 1, 1);
    } else if (leading_rank == 2) {
        [commandEncoder setBytes:output.strides() length:2 * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:strides() length:2 * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:shape() length:2 * sizeof(size_m) atIndex:4];
        if (linear) [commandEncoder setBytes:scale length:2 * sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:2 * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&tail_size length:sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&in_tail_stride length:sizeof(size_m) atIndex:7];
        [commandEncoder setBytes:&out_tail_stride length:sizeof(size_m) atIndex:8];
        _dispatchExecutionSize = MTLSizeMake(output.shape()[1], output.shape()[0], 1);
    } else if (leading_rank == 3) {
        [commandEncoder setBytes:output.strides() length:3 * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:strides() length:3 * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:shape() length:3 * sizeof(size_m) atIndex:4];
        if (linear) [commandEncoder setBytes:scale length:3 * sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:3 * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:&tail_size length:sizeof(size_m) atIndex:6];
        [commandEncoder setBytes:&in_tail_stride length:sizeof(size_m) atIndex:7];
        [commandEncoder setBytes:&out_tail_stride length:sizeof(size_m) atIndex:8];
        _dispatchExecutionSize = MTLSizeMake(output.shape()[2], output.shape()[1], output.shape()[0]);
    } else {
        [commandEncoder setBytes:output.strides() length:leading_rank * sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:strides() length:leading_rank * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:shape() length:leading_rank * sizeof(size_m) atIndex:4];
        if (linear) [commandEncoder setBytes:scale length:leading_rank * sizeof(float) atIndex:5];
        else [commandEncoder setBytes:output.shape() length:leading_rank * sizeof(size_m) atIndex:5];
        [commandEncoder setBytes:output.shape() length:leading_rank * sizeof(size_m) atIndex:6];
        int ndim_i = (int)leading_rank;
        [commandEncoder setBytes:&ndim_i length:sizeof(int) atIndex:7];
        [commandEncoder setBytes:&tail_size length:sizeof(size_m) atIndex:8];
        [commandEncoder setBytes:&in_tail_stride length:sizeof(size_m) atIndex:9];
        [commandEncoder setBytes:&out_tail_stride length:sizeof(size_m) atIndex:10];

        size_t leading_total = output.total_size / tail_size;
        size_m threads_x = output.shape()[leading_rank-1];
        size_m threads_y = output.shape()[leading_rank-2];
        size_m threads_z = (size_m)(leading_total / ((size_t)threads_x * (size_t)threads_y));
        _dispatchExecutionSize = MTLSizeMake(threads_x, threads_y, threads_z);
    }

    [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
}

// CPU backend for the identity-tail fast path. If the caller opted in via
// matrix::resample()'s useAccelerateCPU, tries Accelerate/vImage first for the common
// image-shaped case (see resample_try_vimage_tail() for exactly when and why); off by
// default since it's a real numeric behavior change, not just a speed one. Either way,
// falls back to rank-specialized loops (leading_rank 1/2/3 unrolled, same hoisting
// idea as resample_backend_cpu(); 4+ falls back to the generic modular-decomposition +
// corner-array loop) that additionally loop the identity tail axis innermost, reusing
// the leading-axis weights computed once per leading position.
void matrix::resample_tail_backend_cpu(matrix& output, uint32_t leading_rank, size_m tail_size, size_m in_tail_stride, size_m out_tail_stride) {
    ResamplePrimitive* primit = static_cast<ResamplePrimitive*>(output.tape);
    ResampleMode mode = primit->mode;
    float* scale = primit->scale;

    if (primit->useAccelerateCPU && resample_try_vimage_tail(*this, output, mode, leading_rank, tail_size)) {
        return;
    }

    dispatch_type(type, output.buffer, [&](auto *out_data) {
        using T = std::decay_t<decltype(*out_data)>;
        T* in_data = (T*)buffer;
        const size_m* out_shape_ = output.shape();
        const size_m* out_strides_ = output.strides();
        const size_m* in_shape_ = shape();
        const size_m* in_strides_ = strides();

        if (mode == ResampleMode::Nearest) {
            if (leading_rank == 1) {
                size_m out_s0 = out_strides_[0], in_s0 = in_strides_[0], in_sh0 = in_shape_[0];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    size_m in_i = resample_nearest_index(i, in_sh0, out_shape_[0]);
                    size_m out_off = i * out_s0, in_off = in_i * in_s0;
                    for (size_m c = 0; c < tail_size; c++) {
                        out_data[out_off + c * out_tail_stride] = in_data[in_off + c * in_tail_stride];
                    }
                }
            } else if (leading_rank == 2) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    size_m in_i = resample_nearest_index(i, in_sh0, out_shape_[0]);
                    size_m out_row = i * out_s0, in_row = in_i * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        size_m in_j = resample_nearest_index(j, in_sh1, out_shape_[1]);
                        size_m out_off = out_row + j * out_s1, in_off = in_row + in_j * in_s1;
                        for (size_m c = 0; c < tail_size; c++) {
                            out_data[out_off + c * out_tail_stride] = in_data[in_off + c * in_tail_stride];
                        }
                    }
                }
            } else if (leading_rank == 3) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1], out_s2 = out_strides_[2];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1], in_s2 = in_strides_[2];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1], in_sh2 = in_shape_[2];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    size_m in_i = resample_nearest_index(i, in_sh0, out_shape_[0]);
                    size_m out_plane = i * out_s0, in_plane = in_i * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        size_m in_j = resample_nearest_index(j, in_sh1, out_shape_[1]);
                        size_m out_row = out_plane + j * out_s1, in_row = in_plane + in_j * in_s1;
                        for (size_m k = 0; k < out_shape_[2]; k++) {
                            size_m in_k = resample_nearest_index(k, in_sh2, out_shape_[2]);
                            size_m out_off = out_row + k * out_s2, in_off = in_row + in_k * in_s2;
                            for (size_m c = 0; c < tail_size; c++) {
                                out_data[out_off + c * out_tail_stride] = in_data[in_off + c * in_tail_stride];
                            }
                        }
                    }
                }
            } else {
                size_t leading_total = output.total_size / tail_size;
                for (size_t gid = 0; gid < leading_total; gid++) {
                    size_m rem = (size_m)gid;
                    size_m out_off = 0;
                    size_m in_off = 0;
                    for (int i = (int)leading_rank - 1; i >= 0; i--) {
                        size_m out_idx = rem % out_shape_[i];
                        rem /= out_shape_[i];
                        out_off += out_idx * out_strides_[i];
                        size_m in_idx = resample_nearest_index(out_idx, in_shape_[i], out_shape_[i]);
                        in_off += in_idx * in_strides_[i];
                    }
                    for (size_m c = 0; c < tail_size; c++) {
                        out_data[out_off + c * out_tail_stride] = in_data[in_off + c * in_tail_stride];
                    }
                }
            }
        } else { // Linear
            if (leading_rank == 1) {
                size_m out_s0 = out_strides_[0], in_s0 = in_strides_[0], in_sh0 = in_shape_[0];
                float sc0 = scale[0];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    float coord = (float)i * sc0;
                    float f = std::floor(coord);
                    size_m fi = (size_m)f; if (fi >= in_sh0) fi = in_sh0 - 1;
                    size_m ci = fi + 1;    if (ci >= in_sh0) ci = in_sh0 - 1;
                    float frac = coord - f;
                    size_m out_off = i * out_s0;
                    size_m fi_off = fi * in_s0, ci_off = ci * in_s0;
                    float w0 = 1.0f - frac, w1 = frac;
                    for (size_m c = 0; c < tail_size; c++) {
                        size_m tail_off = c * in_tail_stride;
                        float sum = (float)in_data[fi_off + tail_off] * w0 + (float)in_data[ci_off + tail_off] * w1;
                        out_data[out_off + c * out_tail_stride] = (T)sum;
                    }
                }
            } else if (leading_rank == 2) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1];
                float sc0 = scale[0], sc1 = scale[1];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    float coord0 = (float)i * sc0;
                    float f0 = std::floor(coord0);
                    size_m fi0 = (size_m)f0; if (fi0 >= in_sh0) fi0 = in_sh0 - 1;
                    size_m ci0 = fi0 + 1;    if (ci0 >= in_sh0) ci0 = in_sh0 - 1;
                    float frac0 = coord0 - f0;
                    size_m out_row = i * out_s0;
                    size_m in_row_fi0 = fi0 * in_s0, in_row_ci0 = ci0 * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        float coord1 = (float)j * sc1;
                        float f1 = std::floor(coord1);
                        size_m fi1 = (size_m)f1; if (fi1 >= in_sh1) fi1 = in_sh1 - 1;
                        size_m ci1 = fi1 + 1;    if (ci1 >= in_sh1) ci1 = in_sh1 - 1;
                        float frac1 = coord1 - f1;

                        size_m off00 = in_row_fi0 + fi1 * in_s1;
                        size_m off01 = in_row_fi0 + ci1 * in_s1;
                        size_m off10 = in_row_ci0 + fi1 * in_s1;
                        size_m off11 = in_row_ci0 + ci1 * in_s1;
                        float w00 = (1.0f - frac0) * (1.0f - frac1);
                        float w01 = (1.0f - frac0) * frac1;
                        float w10 = frac0 * (1.0f - frac1);
                        float w11 = frac0 * frac1;

                        size_m out_off = out_row + j * out_s1;
                        for (size_m c = 0; c < tail_size; c++) {
                            size_m tail_off = c * in_tail_stride;
                            float sum = w00 * (float)in_data[off00 + tail_off]
                                      + w01 * (float)in_data[off01 + tail_off]
                                      + w10 * (float)in_data[off10 + tail_off]
                                      + w11 * (float)in_data[off11 + tail_off];
                            out_data[out_off + c * out_tail_stride] = (T)sum;
                        }
                    }
                }
            } else if (leading_rank == 3) {
                size_m out_s0 = out_strides_[0], out_s1 = out_strides_[1], out_s2 = out_strides_[2];
                size_m in_s0 = in_strides_[0], in_s1 = in_strides_[1], in_s2 = in_strides_[2];
                size_m in_sh0 = in_shape_[0], in_sh1 = in_shape_[1], in_sh2 = in_shape_[2];
                float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
                for (size_m i = 0; i < out_shape_[0]; i++) {
                    float coord0 = (float)i * sc0;
                    float f0 = std::floor(coord0);
                    size_m fi0 = (size_m)f0; if (fi0 >= in_sh0) fi0 = in_sh0 - 1;
                    size_m ci0 = fi0 + 1;    if (ci0 >= in_sh0) ci0 = in_sh0 - 1;
                    float frac0 = coord0 - f0;
                    size_m out_plane = i * out_s0;
                    size_m in_plane_fi0 = fi0 * in_s0, in_plane_ci0 = ci0 * in_s0;
                    for (size_m j = 0; j < out_shape_[1]; j++) {
                        float coord1 = (float)j * sc1;
                        float f1 = std::floor(coord1);
                        size_m fi1 = (size_m)f1; if (fi1 >= in_sh1) fi1 = in_sh1 - 1;
                        size_m ci1 = fi1 + 1;    if (ci1 >= in_sh1) ci1 = in_sh1 - 1;
                        float frac1 = coord1 - f1;
                        size_m out_row = out_plane + j * out_s1;
                        size_m base_fi0_fi1 = in_plane_fi0 + fi1 * in_s1;
                        size_m base_fi0_ci1 = in_plane_fi0 + ci1 * in_s1;
                        size_m base_ci0_fi1 = in_plane_ci0 + fi1 * in_s1;
                        size_m base_ci0_ci1 = in_plane_ci0 + ci1 * in_s1;
                        for (size_m k = 0; k < out_shape_[2]; k++) {
                            float coord2 = (float)k * sc2;
                            float f2 = std::floor(coord2);
                            size_m fi2 = (size_m)f2; if (fi2 >= in_sh2) fi2 = in_sh2 - 1;
                            size_m ci2 = fi2 + 1;    if (ci2 >= in_sh2) ci2 = in_sh2 - 1;
                            float frac2 = coord2 - f2;

                            size_m off000 = base_fi0_fi1 + fi2 * in_s2, off001 = base_fi0_fi1 + ci2 * in_s2;
                            size_m off010 = base_fi0_ci1 + fi2 * in_s2, off011 = base_fi0_ci1 + ci2 * in_s2;
                            size_m off100 = base_ci0_fi1 + fi2 * in_s2, off101 = base_ci0_fi1 + ci2 * in_s2;
                            size_m off110 = base_ci0_ci1 + fi2 * in_s2, off111 = base_ci0_ci1 + ci2 * in_s2;
                            float w000 = (1.0f - frac0) * (1.0f - frac1) * (1.0f - frac2);
                            float w001 = (1.0f - frac0) * (1.0f - frac1) * frac2;
                            float w010 = (1.0f - frac0) * frac1 * (1.0f - frac2);
                            float w011 = (1.0f - frac0) * frac1 * frac2;
                            float w100 = frac0 * (1.0f - frac1) * (1.0f - frac2);
                            float w101 = frac0 * (1.0f - frac1) * frac2;
                            float w110 = frac0 * frac1 * (1.0f - frac2);
                            float w111 = frac0 * frac1 * frac2;

                            size_m out_off = out_row + k * out_s2;
                            for (size_m c = 0; c < tail_size; c++) {
                                size_m tail_off = c * in_tail_stride;
                                float sum = w000 * (float)in_data[off000 + tail_off]
                                          + w001 * (float)in_data[off001 + tail_off]
                                          + w010 * (float)in_data[off010 + tail_off]
                                          + w011 * (float)in_data[off011 + tail_off]
                                          + w100 * (float)in_data[off100 + tail_off]
                                          + w101 * (float)in_data[off101 + tail_off]
                                          + w110 * (float)in_data[off110 + tail_off]
                                          + w111 * (float)in_data[off111 + tail_off];
                                out_data[out_off + c * out_tail_stride] = (T)sum;
                            }
                        }
                    }
                }
            } else {
                size_m num_corners = 1u << leading_rank;
                size_t leading_total = output.total_size / tail_size;
                for (size_t gid = 0; gid < leading_total; gid++) {
                    size_m rem = (size_m)gid;
                    size_m out_off = 0;
                    size_m floor_idx[MAX_TENSOR_DIMS];
                    float frac[MAX_TENSOR_DIMS];
                    for (int i = (int)leading_rank - 1; i >= 0; i--) {
                        size_m out_idx = rem % out_shape_[i];
                        rem /= out_shape_[i];
                        out_off += out_idx * out_strides_[i];
                        float coord = (float)out_idx * scale[i];
                        float f = std::floor(coord);
                        size_m fi = (size_m)f;
                        if (fi >= in_shape_[i]) fi = in_shape_[i] - 1;
                        floor_idx[i] = fi;
                        frac[i] = coord - f;
                    }

                    // Precompute each corner's leading-axis input offset & weight once,
                    // then reuse them across every element of the identity tail axis.
                    float corner_weight[1 << (MAX_TENSOR_DIMS - 1)];
                    size_m corner_off[1 << (MAX_TENSOR_DIMS - 1)];
                    for (size_m corner = 0; corner < num_corners; corner++) {
                        float weight = 1.0f;
                        size_m off = 0;
                        for (int i = 0; i < (int)leading_rank; i++) {
                            bool bit = (corner >> i) & 1u;
                            size_m idx = floor_idx[i];
                            if (bit) {
                                size_m ceil_i = idx + 1;
                                if (ceil_i >= in_shape_[i]) ceil_i = in_shape_[i] - 1;
                                idx = ceil_i;
                                weight *= frac[i];
                            } else {
                                weight *= (1.0f - frac[i]);
                            }
                            off += idx * in_strides_[i];
                        }
                        corner_weight[corner] = weight;
                        corner_off[corner] = off;
                    }

                    for (size_m c = 0; c < tail_size; c++) {
                        size_m tail_off = c * in_tail_stride;
                        float sum = 0.0f;
                        for (size_m corner = 0; corner < num_corners; corner++) {
                            if (corner_weight[corner] != 0.0f) {
                                sum += corner_weight[corner] * (float)in_data[corner_off[corner] + tail_off];
                            }
                        }
                        out_data[out_off + c * out_tail_stride] = (T)sum;
                    }
                }
            }
        }
    });
}

template matrix &matrix::operator=<float>(float);
//template matrix &matrix::operator=<float16_t>(float16_t);
template matrix &matrix::operator=<uint8_t>(uint8_t);
template matrix &matrix::operator=<int>(int);
template matrix &matrix::operator=<int16_t>(int16_t);
template matrix &matrix::operator=<uint32_t>(uint32_t);
template matrix &matrix::operator=<uint16_t>(uint16_t);
template matrix &matrix::operator=<bool>(bool);
template matrix &matrix::operator=<int8_t>(int8_t);
template matrix &matrix::operator=<bfloat16_t>(bfloat16_t);
template matrix &matrix::operator=<int64_t>(int64_t);
template matrix &matrix::operator=<uint64_t>(uint64_t);

// MARK: Max / Min Boilerplate

matrix matrix::max(const matrix& a, const matrix& b) {
    dtype res_type = promote_types(a.type, b.type);
    matrix result(std::max(a.dims, b.dims), res_type);
    auto primit = new MaxPrimitive(a, b);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(a.array_desc, b.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, a.dims, b.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->dims_collapsed = true;
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

void matrix::max(const matrix& other, matrix& result, ExecutionDevice exec_device) const {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    const_cast<matrix*>(this)->update_from_trace();
    const_cast<matrix*>(&other)->update_from_trace();
    
    if (result.dims != std::max(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }
    
    int cdims = ((MaxPrimitive *)result.tape)->collapsed_dims_3.out_dims;
    size_m* strideA = ((MaxPrimitive *)result.tape)->collapsed_dims_3.stridesA;
    size_m* strideB = ((MaxPrimitive *)result.tape)->collapsed_dims_3.stridesB;
    size_m* strideR = ((MaxPrimitive *)result.tape)->collapsed_dims_3.stridesC;
    size_m* result_shape = ((MaxPrimitive *)result.tape)->collapsed_dims_3.shape;
    
    if (exec_device == ExecutionDevice::METAL) {
        int typeCode = (int)type;
        int kernelCode = -1;
        if (cdims == 0) { kernelCode = 0; }
        else if (cdims == 1) { kernelCode = 0; }
        else if (cdims == 2) { kernelCode = 1; }
        else if (cdims == 3) { kernelCode = 2; }
        else { kernelCode = 3; }
        
        if (!GlobalGPUManager.BrodcastedMaxInit[typeCode][kernelCode]) {
            GlobalGPUManager.initBrodcastedMaxInit(typeCode, kernelCode);
        }
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        id<MTLComputePipelineState> pipeline = nil;
        pipeline = GlobalGPUManager.BrodcastedMaxComputeState[typeCode][kernelCode];
        [commandEncoder setComputePipelineState:pipeline];
        
        setBufferOrBytes(commandEncoder, result, 0);
        setBufferOrBytes(commandEncoder, *this, 1);
        setBufferOrBytes(commandEncoder, other, 2);
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        
        if (cdims == 0) {
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            [commandEncoder setBytes:strideR length:sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(result_shape[0], 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:strideR length:2 * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(result_shape[1], result_shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:strideR length:3 * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(result_shape[2], result_shape[1], result_shape[0]);
        } else {
            [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:result_shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= result_shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(result_shape[cdims-1], result_shape[cdims-2], acc);
        }
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        if (result.dims == 0) {
            dispatch_type(type, result.buffer, [&](auto *out_data) {
                using T = std::decay_t<decltype(*out_data)>;
                out_data[0] = std::max(static_cast<T*>(buffer)[0], static_cast<T*>(other.buffer)[0]);
            });
            return;
        }
        dispatch_type(type, result.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            for (int gid = 0; gid < result.total_size; gid++) {
                size_t GindexA = 0;
                size_t GindexB = 0;
                size_t indexR = 0;
                int rem = gid;
                for (int i = 0; i < cdims; i++) {
                    indexR = rem / strideR[i];
                    GindexA += indexR * strideA[i];
                    GindexB += indexR * strideB[i];
                    rem %= strideR[i];
                }
                out_data[gid] = std::max(static_cast<T *>(buffer)[GindexA], static_cast<T *>(other.buffer)[GindexB]);
            }
        });
    }
}


// Pointwise graph construction. Shape inference and collapse happen exactly once here;
// primitives own storage and the backend below only executes the cached maps.
namespace {
void require_pointwise_real(dtype t) {
    if (t == dtype::Complex64 || static_cast<unsigned>(t) >= kNumDtypes)
        throw std::invalid_argument("pointwise operation requires a real dtype");
}

matrix pointwise_cast(const matrix& in, dtype type) {
    // astype always creates a materializing node, even for the same dtype.
    return in.type == type ? ensure_graph_ready(in) : in.astype(type);
}

dtype pointwise_promote(const matrix& a, const matrix& b) {
    require_pointwise_real(a.type);
    require_pointwise_real(b.type);
    return promote_types(a.type, b.type);
}

std::vector<size_m> pointwise_shape(const std::vector<matrix>& inputs) {
    uint32_t rank = 0;
    for (const auto& in : inputs) rank = std::max(rank, in.dims);
    if (rank > MAX_TENSOR_DIMS) throw std::invalid_argument("pointwise rank exceeds MAX_TENSOR_DIMS");
    std::vector<size_m> shape(rank, 1);
    for (const auto& in : inputs) {
        for (uint32_t d = 0; d < in.dims; ++d) {
            auto& n = shape[rank - in.dims + d];
            size_m m = in.shape()[d];
            if (n == 1) n = m; // In particular, broadcasting 0 with 1 gives 0.
            else if (m != 1 && n != m) throw std::invalid_argument("incompatible pointwise broadcast shapes");
        }
    }
    return shape;
}

template <class Node>
matrix make_pointwise(const std::vector<matrix>& inputs,
                      const std::vector<size_m>& shape, dtype type) {
    if (shape.size() > MAX_TENSOR_DIMS) throw std::invalid_argument("pointwise rank exceeds MAX_TENSOR_DIMS");
    size_t count = 1;
    for (size_m n : shape) {
        if (n && count > UINT32_MAX / n) throw std::overflow_error("pointwise tensor exceeds 32-bit indexing");
        count *= n;
    }
    // Validate all operands before creating the primitive, including fixed-shape full().
    for (const auto& in : inputs) {
        if (in.dims > shape.size()) throw std::invalid_argument("input rank exceeds pointwise output rank");
        for (uint32_t d = 0; d < in.dims; ++d)
            if (in.shape()[d] != 1 && in.shape()[d] != shape[shape.size() - in.dims + d])
                throw std::invalid_argument("input cannot broadcast to pointwise output shape");
    }
    matrix out(static_cast<uint32_t>(shape.size()), type);
    std::copy(shape.begin(), shape.end(), out.shape());
    out.calcStrides(); out.total_size = count;
    auto* prim = new Node(inputs, shape);
    out.tape = prim;
    size_m all_strides[3][MAX_TENSOR_DIMS]{};
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& in = inputs[i];
        for (uint32_t d = 0; d < in.dims; ++d)
            all_strides[i][out.dims - in.dims + d] = in.shape()[d] == 1 ? 0 : in.strides()[d];
    }
    // Collapse once across all operands for the CPU and Metal kernels.
    // Ignore size-one axes; merge adjacent axes only when every input is
    // contiguous across them (zero-stride broadcasts merge naturally).
    if (count) {
        auto& cd = prim->collapsed_dims;
        for (uint32_t d = 0; d < out.dims; ++d) {
            if (out.shape()[d] == 1) continue;
            bool merge = cd.dims > 0 && uint64_t(cd.shape[cd.dims - 1]) * out.shape()[d] <= INT32_MAX;
            if (merge) {
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (uint64_t(cd.strides[i][cd.dims - 1]) != uint64_t(all_strides[i][d]) * out.shape()[d]) {
                        merge = false;
                        break;
                    }
            }
            uint32_t target = merge ? cd.dims - 1 : cd.dims++;
            if (merge) cd.shape[target] *= out.shape()[d];
            else cd.shape[target] = out.shape()[d];
            for (size_t i = 0; i < inputs.size(); ++i) cd.strides[i][target] = all_strides[i][d];
        }
    }
    return out;
}

template <class Node>
matrix binary_pointwise(const matrix& a, const matrix& b, dtype type, dtype output_type) {
    require_pointwise_real(a.type); require_pointwise_real(b.type);
    std::vector<matrix> inputs{pointwise_cast(a, type), pointwise_cast(b, type)};
    return make_pointwise<Node>(inputs, pointwise_shape(inputs), output_type);
}
}

matrix matrix::arctan2(const matrix& a, const matrix& b) { return binary_pointwise<Arctan2Primitive>(a, b, dtype::Float, dtype::Float); }
matrix matrix::greater(const matrix& a, const matrix& b) { return binary_pointwise<GreaterPrimitive>(a, b, pointwise_promote(a, b), dtype::Bool); }
matrix matrix::less(const matrix& a, const matrix& b) { return binary_pointwise<LessPrimitive>(a, b, pointwise_promote(a, b), dtype::Bool); }
matrix matrix::logical_and(const matrix& a, const matrix& b) { return binary_pointwise<LogicalAndPrimitive>(a, b, dtype::Bool, dtype::Bool); }
matrix matrix::arcsin(const matrix& x) {
    require_pointwise_real(x.type);
    return make_pointwise<ArcsinPrimitive>({pointwise_cast(x, dtype::Float)}, {x.shape(), x.shape() + x.dims}, dtype::Float);
}
matrix matrix::floor(const matrix& x) {
    require_pointwise_real(x.type);
    return make_pointwise<FloorPrimitive>({ensure_graph_ready(x)}, {x.shape(), x.shape() + x.dims}, x.type);
}
matrix matrix::where(const matrix& cond, const matrix& a, const matrix& b) {
    require_pointwise_real(cond.type); require_pointwise_real(a.type); require_pointwise_real(b.type);
    dtype type = promote_types(a.type, b.type);
    std::vector<matrix> inputs{pointwise_cast(cond, dtype::Bool), pointwise_cast(a, type), pointwise_cast(b, type)};
    return make_pointwise<WherePrimitive>(inputs, pointwise_shape(inputs), type);
}
matrix matrix::full(const std::vector<size_m>& shape, const matrix& value, dtype type) {
    require_pointwise_real(value.type); require_pointwise_real(type);
    return make_pointwise<FullPrimitive>({pointwise_cast(value, type)}, shape, type);
}
matrix matrix::arange(double start, double stop, double step, dtype type) {
    require_pointwise_real(type);
    if (type == dtype::Bool) throw std::invalid_argument("arange does not support Bool");
    if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step) || step == 0)
        throw std::invalid_argument("arange requires finite bounds and a finite nonzero step");
    double length = std::max(0.0, std::ceil((stop - start) / step));
    if (!std::isfinite(length) || length > UINT32_MAX)
        throw std::overflow_error("arange exceeds 32-bit indexing");
    return make_pointwise<ArangePrimitive>({matrix::scalar(start, type), matrix::scalar(step, type)},
                                           {static_cast<size_m>(length)}, type);
}

// arctan2: CPU dimensional specializations; operation is inside each loop.
void matrix::arctan2_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<Arctan2Primitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const size_m* sb = cd.strides[1];
    const matrix& a = prim->a;
    const matrix& b = prim->b;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        const T* bv = static_cast<const T*>(b.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            const size_t ib = 0;
            ((float*)output.buffer)[i] = std::atan2(float(av[ia]), float(bv[ib]));
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                const size_t ib = x * sb[0];
                ((float*)output.buffer)[i] = std::atan2(float(av[ia]), float(bv[ib]));
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                const size_t b0 = y * sb[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    const size_t ib = b0 + x * sb[1];
                    ((float*)output.buffer)[i] = std::atan2(float(av[ia]), float(bv[ib]));
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    const size_t b0 = z * sb[0] + y * sb[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        const size_t ib = b0 + x * sb[2];
                        ((float*)output.buffer)[i] = std::atan2(float(av[ia]), float(bv[ib]));
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0, b0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d]; b0 += idx * sb[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    const size_t by = b0 + y * sb[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        const size_t ib = by + x * sb[xd];
                        ((float*)output.buffer)[i] = std::atan2(float(av[ia]), float(bv[ib]));
                        ++i;
                    }
                }
            }
        }
    });
}

// arcsin: CPU dimensional specializations; operation is inside each loop.
void matrix::arcsin_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<ArcsinPrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const matrix& a = prim->input;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            ((float*)output.buffer)[i] = std::asin(float(av[ia]));
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                ((float*)output.buffer)[i] = std::asin(float(av[ia]));
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    ((float*)output.buffer)[i] = std::asin(float(av[ia]));
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        ((float*)output.buffer)[i] = std::asin(float(av[ia]));
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        ((float*)output.buffer)[i] = std::asin(float(av[ia]));
                        ++i;
                    }
                }
            }
        }
    });
}

// floor: CPU dimensional specializations; operation is inside each loop.
void matrix::floor_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<FloorPrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const matrix& a = prim->input;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        T* dst = static_cast<T*>(output.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            if constexpr (std::is_integral_v<T>) dst[i] = av[ia]; else dst[i] = dtype_cast<T>(std::floor(float(av[ia])));
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                if constexpr (std::is_integral_v<T>) dst[i] = av[ia]; else dst[i] = dtype_cast<T>(std::floor(float(av[ia])));
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    if constexpr (std::is_integral_v<T>) dst[i] = av[ia]; else dst[i] = dtype_cast<T>(std::floor(float(av[ia])));
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        if constexpr (std::is_integral_v<T>) dst[i] = av[ia]; else dst[i] = dtype_cast<T>(std::floor(float(av[ia])));
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        if constexpr (std::is_integral_v<T>) dst[i] = av[ia]; else dst[i] = dtype_cast<T>(std::floor(float(av[ia])));
                        ++i;
                    }
                }
            }
        }
    });
}

// greater: CPU dimensional specializations; operation is inside each loop.
void matrix::greater_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<GreaterPrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const size_m* sb = cd.strides[1];
    const matrix& a = prim->a;
    const matrix& b = prim->b;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        const T* bv = static_cast<const T*>(b.buffer);
        bool* mask = static_cast<bool*>(output.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            const size_t ib = 0;
            mask[i] = av[ia] > bv[ib];
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                const size_t ib = x * sb[0];
                mask[i] = av[ia] > bv[ib];
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                const size_t b0 = y * sb[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    const size_t ib = b0 + x * sb[1];
                    mask[i] = av[ia] > bv[ib];
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    const size_t b0 = z * sb[0] + y * sb[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        const size_t ib = b0 + x * sb[2];
                        mask[i] = av[ia] > bv[ib];
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0, b0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d]; b0 += idx * sb[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    const size_t by = b0 + y * sb[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        const size_t ib = by + x * sb[xd];
                        mask[i] = av[ia] > bv[ib];
                        ++i;
                    }
                }
            }
        }
    });
}

// less: CPU dimensional specializations; operation is inside each loop.
void matrix::less_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<LessPrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const size_m* sb = cd.strides[1];
    const matrix& a = prim->a;
    const matrix& b = prim->b;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        const T* bv = static_cast<const T*>(b.buffer);
        bool* mask = static_cast<bool*>(output.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            const size_t ib = 0;
            mask[i] = av[ia] < bv[ib];
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                const size_t ib = x * sb[0];
                mask[i] = av[ia] < bv[ib];
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                const size_t b0 = y * sb[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    const size_t ib = b0 + x * sb[1];
                    mask[i] = av[ia] < bv[ib];
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    const size_t b0 = z * sb[0] + y * sb[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        const size_t ib = b0 + x * sb[2];
                        mask[i] = av[ia] < bv[ib];
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0, b0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d]; b0 += idx * sb[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    const size_t by = b0 + y * sb[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        const size_t ib = by + x * sb[xd];
                        mask[i] = av[ia] < bv[ib];
                        ++i;
                    }
                }
            }
        }
    });
}

// logical_and: CPU dimensional specializations; operation is inside each loop.
void matrix::logical_and_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<LogicalAndPrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const size_m* sb = cd.strides[1];
    const matrix& a = prim->a;
    const matrix& b = prim->b;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        const T* bv = static_cast<const T*>(b.buffer);
        bool* mask = static_cast<bool*>(output.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            const size_t ib = 0;
            mask[i] = bool(av[ia]) && bool(bv[ib]);
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                const size_t ib = x * sb[0];
                mask[i] = bool(av[ia]) && bool(bv[ib]);
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                const size_t b0 = y * sb[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    const size_t ib = b0 + x * sb[1];
                    mask[i] = bool(av[ia]) && bool(bv[ib]);
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    const size_t b0 = z * sb[0] + y * sb[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        const size_t ib = b0 + x * sb[2];
                        mask[i] = bool(av[ia]) && bool(bv[ib]);
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0, b0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d]; b0 += idx * sb[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    const size_t by = b0 + y * sb[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        const size_t ib = by + x * sb[xd];
                        mask[i] = bool(av[ia]) && bool(bv[ib]);
                        ++i;
                    }
                }
            }
        }
    });
}

// where: CPU dimensional specializations; operation is inside each loop.
void matrix::where_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<WherePrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[1];
    const size_m* sb = cd.strides[2];
    const size_m* sc = cd.strides[0];
    const matrix& a = prim->a;
    const matrix& b = prim->b;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        const T* bv = static_cast<const T*>(b.buffer);
        T* dst = static_cast<T*>(output.buffer);
        const bool* cond = static_cast<const bool*>(prim->cond.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            const size_t ib = 0;
            const size_t ic = 0;
            dst[i] = cond[ic] ? av[ia] : bv[ib];
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                const size_t ib = x * sb[0];
                const size_t ic = x * sc[0];
                dst[i] = cond[ic] ? av[ia] : bv[ib];
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                const size_t b0 = y * sb[0];
                const size_t c0 = y * sc[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    const size_t ib = b0 + x * sb[1];
                    const size_t ic = c0 + x * sc[1];
                    dst[i] = cond[ic] ? av[ia] : bv[ib];
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    const size_t b0 = z * sb[0] + y * sb[1];
                    const size_t c0 = z * sc[0] + y * sc[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        const size_t ib = b0 + x * sb[2];
                        const size_t ic = c0 + x * sc[2];
                        dst[i] = cond[ic] ? av[ia] : bv[ib];
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0, b0 = 0, c0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d]; b0 += idx * sb[d]; c0 += idx * sc[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    const size_t by = b0 + y * sb[yd];
                    const size_t cy = c0 + y * sc[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        const size_t ib = by + x * sb[xd];
                        const size_t ic = cy + x * sc[xd];
                        dst[i] = cond[ic] ? av[ia] : bv[ib];
                        ++i;
                    }
                }
            }
        }
    });
}

// full: CPU dimensional specializations; operation is inside each loop.
void matrix::full_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<FullPrimitive*>(output.tape);
    const auto& cd = prim->collapsed_dims;
    const size_m* sa = cd.strides[0];
    const matrix& a = prim->value;
    dispatch_type(a.type, a.buffer, [&](auto* av) {
        using T = std::decay_t<decltype(*av)>;
        T* dst = static_cast<T*>(output.buffer);
        size_t i = 0;
        if (cd.dims == 0) {
            const size_t ia = 0;
            dst[i] = av[ia];
            ++i;
        } else if (cd.dims == 1) {
            for (size_t x = 0; x < cd.shape[0]; ++x) {
                const size_t ia = x * sa[0];
                dst[i] = av[ia];
                ++i;
            }
        } else if (cd.dims == 2) {
            for (size_t y = 0; y < cd.shape[0]; ++y) {
                const size_t a0 = y * sa[0];
                for (size_t x = 0; x < cd.shape[1]; ++x) {
                    const size_t ia = a0 + x * sa[1];
                    dst[i] = av[ia];
                    ++i;
                }
            }
        } else if (cd.dims == 3) {
            for (size_t z = 0; z < cd.shape[0]; ++z)
                for (size_t y = 0; y < cd.shape[1]; ++y) {
                    const size_t a0 = z * sa[0] + y * sa[1];
                    for (size_t x = 0; x < cd.shape[2]; ++x) {
                        const size_t ia = a0 + x * sa[2];
                        dst[i] = av[ia];
                        ++i;
                    }
                }
        } else {
            const uint32_t yd = cd.dims - 2, xd = cd.dims - 1;
            const size_t planes = output.total_size / (size_t(cd.shape[yd]) * cd.shape[xd]);
            for (size_t plane = 0; plane < planes; ++plane) {
                size_t rem = plane, a0 = 0;
                for (int d = int(yd) - 1; d >= 0; --d) {
                    const size_t idx = rem % cd.shape[d]; rem /= cd.shape[d];
                    a0 += idx * sa[d];
                }
                for (size_t y = 0; y < cd.shape[yd]; ++y) {
                    const size_t ay = a0 + y * sa[yd];
                    for (size_t x = 0; x < cd.shape[xd]; ++x) {
                        const size_t ia = ay + x * sa[xd];
                        dst[i] = av[ia];
                        ++i;
                    }
                }
            }
        }
    });
}

// arange is a generator with a single, contiguous output axis.
void matrix::arange_backend_cpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<ArangePrimitive*>(output.tape);
    const matrix& start = prim->start;
    const matrix& step = prim->step;
    dispatch_type(output.type, output.buffer, [&](auto* dst) {
        using T = std::decay_t<decltype(*dst)>;
        const T a = *static_cast<const T*>(start.buffer), b = *static_cast<const T*>(step.buffer);
        for (size_t i = 0; i < output.total_size; ++i) {
            if constexpr (std::is_integral_v<T>) dst[i] = static_cast<T>(uint64_t(a) + uint64_t(i) * uint64_t(b));
            else dst[i] = dtype_cast<T>(float(a) + float(i) * float(b));
        }
    });
}

void matrix::arctan2_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<Arctan2Primitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    size_m dst_strides[MAX_TENSOR_DIMS];
    dst_strides[dims.dims - 1] = 1;
    for (int d = int(dims.dims) - 2; d >= 0; --d)
        dst_strides[d] = dst_strides[d + 1] * dims.shape[d + 1];
    const int type = static_cast<int>(prim->a.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.Arctan2Init[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initArctan2(type, specialization);
    auto pipeline = GlobalGPUManager.Arctan2ComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->a, 1);
    setBufferOrBytes(encoder, prim->b, 2);
    [encoder setBytes:dst_strides length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:4];
    [encoder setBytes:dims.strides[1] length:dims.dims * sizeof(size_m) atIndex:5];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:6];
    if (dims.dims > 3) [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:7];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::arcsin_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<ArcsinPrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    size_m dst_strides[MAX_TENSOR_DIMS];
    dst_strides[dims.dims - 1] = 1;
    for (int d = int(dims.dims) - 2; d >= 0; --d)
        dst_strides[d] = dst_strides[d + 1] * dims.shape[d + 1];
    const int type = static_cast<int>(prim->input.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.ArcsinInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initArcsin(type, specialization);
    auto pipeline = GlobalGPUManager.ArcsinComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->input, 1);
    [encoder setBytes:dst_strides length:dims.dims * sizeof(size_m) atIndex:2];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:4];
    if (dims.dims > 3) [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:5];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::floor_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<FloorPrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    const int type = static_cast<int>(prim->input.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.FloorInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initFloor(type, specialization);
    auto pipeline = GlobalGPUManager.FloorComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->input, 1);
    [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:2];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:4];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::greater_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<GreaterPrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    const int type = static_cast<int>(prim->a.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.GreaterInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initGreater(type, specialization);
    auto pipeline = GlobalGPUManager.GreaterComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->a, 1);
    setBufferOrBytes(encoder, prim->b, 2);
    [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:4];
    [encoder setBytes:dims.strides[1] length:dims.dims * sizeof(size_m) atIndex:5];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:6];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::less_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<LessPrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    const int type = static_cast<int>(prim->a.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.LessInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initLess(type, specialization);
    auto pipeline = GlobalGPUManager.LessComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->a, 1);
    setBufferOrBytes(encoder, prim->b, 2);
    [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:4];
    [encoder setBytes:dims.strides[1] length:dims.dims * sizeof(size_m) atIndex:5];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:6];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::logical_and_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<LogicalAndPrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    const int type = static_cast<int>(prim->a.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.LogicalAndInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initLogicalAnd(type, specialization);
    auto pipeline = GlobalGPUManager.LogicalAndComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->a, 1);
    setBufferOrBytes(encoder, prim->b, 2);
    [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:4];
    [encoder setBytes:dims.strides[1] length:dims.dims * sizeof(size_m) atIndex:5];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:6];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::where_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<WherePrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    const int type = static_cast<int>(prim->a.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.WhereInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initWhere(type, specialization);
    auto pipeline = GlobalGPUManager.WhereComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->cond, 1);
    setBufferOrBytes(encoder, prim->a, 2);
    setBufferOrBytes(encoder, prim->b, 3);
    [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:4];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:5];
    [encoder setBytes:dims.strides[1] length:dims.dims * sizeof(size_m) atIndex:6];
    [encoder setBytes:dims.strides[2] length:dims.dims * sizeof(size_m) atIndex:7];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:8];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::arange_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<ArangePrimitive*>(output.tape);
    const int type = static_cast<int>(output.type);
    if (!GlobalGPUManager.ArangeInit[type].load(std::memory_order_acquire)) GlobalGPUManager.initArange(type);
    auto pipeline = GlobalGPUManager.ArangeComputeState[type];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->start, 1);
    setBufferOrBytes(encoder, prim->step, 2);
    auto grid = MTLSizeMake(output.total_size, 1, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

void matrix::full_backend_gpu(matrix& output) {
    if (!output.total_size) return;
    auto* prim = static_cast<FullPrimitive*>(output.tape);
    auto dims = prim->collapsed_dims;
    if (!dims.dims) { dims.dims = 1; dims.shape[0] = 1; }
    const int type = static_cast<int>(prim->value.type);
    const int specialization = dims.dims > 3 ? 3 : int(dims.dims) - 1;
    if (!GlobalGPUManager.FullInit[type][specialization].load(std::memory_order_acquire))
        GlobalGPUManager.initFull(type, specialization);
    auto pipeline = GlobalGPUManager.FullComputeState[type][specialization];
    auto encoder = GlobalGPUManager.getCommandEncoder();
    [encoder setComputePipelineState:pipeline];
    setBufferOrBytes(encoder, output, 0);
    setBufferOrBytes(encoder, prim->value, 1);
    [encoder setBytes:dims.shape length:dims.dims * sizeof(size_m) atIndex:2];
    [encoder setBytes:dims.strides[0] length:dims.dims * sizeof(size_m) atIndex:3];
    [encoder setBytes:&dims.dims length:sizeof(dims.dims) atIndex:4];
    MTLSize grid;
    if (dims.dims == 1) grid = MTLSizeMake(dims.shape[0], 1, 1);
    else if (dims.dims == 2) grid = MTLSizeMake(dims.shape[1], dims.shape[0], 1);
    else if (dims.dims == 3) grid = MTLSizeMake(dims.shape[2], dims.shape[1], dims.shape[0]);
    else {
        size_t outer = 1;
        for (uint32_t d = 0; d < dims.dims - 2; ++d) outer *= dims.shape[d];
        grid = MTLSizeMake(dims.shape[dims.dims - 1], dims.shape[dims.dims - 2], outer);
    }
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup_for_grid(grid, pipeline.maxTotalThreadsPerThreadgroup)];
}

matrix matrix::equal(const matrix& a, const matrix& b) {
    dtype res_type = promote_types(a.type, b.type);
    matrix lhs = (a.type != res_type) ? a.astype(res_type) : a;
    matrix rhs = (b.type != res_type) ? b.astype(res_type) : b;

    matrix result(std::max(lhs.dims, rhs.dims), res_type);
    auto primit = new EqualPrimitive(lhs, rhs);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, lhs.dims, rhs.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->out_shape.assign(result.shape(), result.shape() + result.dims);
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

void matrix::equal_backend(matrix& output, ExecutionDevice exec_device) {
    EqualPrimitive* primit = static_cast<EqualPrimitive*>(output.tape);
    const matrix& a = primit->a;
    const matrix& b = primit->b;
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = output.total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }

    // Both-scalar inputs collapse to rank 0: run it as one element in 1D.
    CollapsedDims_3 res = primit->collapsed_dims_3;
    if (res.out_dims == 0) {
        res.out_dims = 1;
        res.shape[0] = 1;
        res.stridesA[0] = res.stridesB[0] = res.stridesC[0] = 0;
    }
    uint32_t cdims = res.out_dims;
    if (output.total_size == 0) return;

    if (exec_device == ExecutionDevice::METAL) {
        int typeCode = (int)output.type;
        int kernelCode = cdims > 3 ? 3 : cdims - 1;
        if (!GlobalGPUManager.EqualInit[typeCode][kernelCode]) {
            GlobalGPUManager.initEqual(typeCode, kernelCode);
        }
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        id<MTLComputePipelineState> pipeline = nil;
        pipeline = GlobalGPUManager.EqualComputeState[typeCode][kernelCode];
        [commandEncoder setComputePipelineState:pipeline];

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, a, 1);
        setBufferOrBytes(commandEncoder, b, 2);
        [commandEncoder setBytes:res.stridesC length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:5];

        MTLSize _dispatchExecutionSize;
        if (cdims == 1) {
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:6];
            int ndims = cdims;
            [commandEncoder setBytes:&ndims length:sizeof(int) atIndex:7];
            size_m acc = 1;
            for (uint32_t i = 0; i < cdims - 2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        dispatch_type(output.type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            const T* a_data = (const T*)a.buffer;
            const T* b_data = (const T*)b.buffer;
            for (size_t gid = 0; gid < output.total_size; gid++) {
                size_m rem = gid;
                size_t ia = 0, ib = 0, ir = 0;
                for (int d = cdims - 1; d >= 0; --d) {
                    size_m idx = rem % res.shape[d];
                    ia += idx * res.stridesA[d];
                    ib += idx * res.stridesB[d];
                    ir += idx * res.stridesC[d];
                    rem /= res.shape[d];
                }
                out_data[ir] = a_data[ia] == b_data[ib] ? T(1) : T(0);
            }
        });
    }
}

matrix matrix::C(const matrix& n, const matrix& r) {
    dtype res_type = promote_types(n.type, r.type);
    matrix lhs = (n.type != res_type) ? n.astype(res_type) : n;
    matrix rhs = (r.type != res_type) ? r.astype(res_type) : r;

    matrix result(std::max(lhs.dims, rhs.dims), res_type);
    auto primit = new CombinationPrimitive(lhs, rhs);
    primit->desc_n = BroadcastDescriptor::create(result.dims);
    primit->desc_r = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_n, primit->desc_r, lhs.dims, rhs.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_n->shape(), primit->desc_n->strides(result.dims), primit->desc_r->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->out_shape.assign(result.shape(), result.shape() + result.dims);
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

// nCr for the integer dtypes, exact in 64 bits. Each step is r = r * (n - k + i) / i, which stays
// an integer (it is C(n - k + i, i)); dividing out g = gcd(r, i) first keeps the product from
// overflowing before the answer does. Returns UINT64_MAX on overflow. Combination.metal does the
// same in 32 bits.
static uint64_t comb_u64(int64_t n, int64_t k) {
    if (n < 0 || k < 0 || k > n) return 0;
    k = std::min(k, n - k);
    uint64_t r = 1;
    for (int64_t i = 1; i <= k; i++) {
        uint64_t g = std::gcd(r, (uint64_t)i);
        uint64_t a = r / g, b = (uint64_t)(n - k + i) / ((uint64_t)i / g);
        if (b != 0 && a > UINT64_MAX / b) return UINT64_MAX;
        r = a * b;
    }
    return r;
}

// nCr for Float/Float16, in float. Every step's value is an integer, so it is rounded back to one,
// which keeps the result exact while the products stay below 2^24 (and the Metal path, whose
// division is not correctly rounded, in step). Same as comb_f32 in ComputeShaders/Combination.metal.
static float comb_f32(float n, float k) {
    n = std::trunc(n);
    k = std::trunc(k);
    if (n < 0 || k < 0 || k > n) return 0.0f;
    k = std::min(k, n - k);
    float r = 1.0f;
    for (float i = 1.0f; i <= k && !std::isinf(r); i += 1.0f) r = std::rint(r * (n - k + i) / i);
    return r;
}

void matrix::C_backend(matrix& output, ExecutionDevice exec_device) {
    CombinationPrimitive* primit = static_cast<CombinationPrimitive*>(output.tape);
    const matrix& n = primit->n;
    const matrix& r = primit->r;
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = output.total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }

    // Both-scalar inputs collapse to rank 0: run it as one element in 1D.
    CollapsedDims_3 res = primit->collapsed_dims_3;
    if (res.out_dims == 0) {
        res.out_dims = 1;
        res.shape[0] = 1;
        res.stridesA[0] = res.stridesB[0] = res.stridesC[0] = 0;
    }
    uint32_t cdims = res.out_dims;
    if (output.total_size == 0) return;

    if (exec_device == ExecutionDevice::METAL) {
        int typeCode = (int)output.type;
        int kernelCode = cdims > 3 ? 3 : cdims - 1;
        if (!GlobalGPUManager.CombinationInit[typeCode][kernelCode]) {
            GlobalGPUManager.initCombination(typeCode, kernelCode);
        }
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        id<MTLComputePipelineState> pipeline = nil;
        pipeline = GlobalGPUManager.CombinationComputeState[typeCode][kernelCode];
        [commandEncoder setComputePipelineState:pipeline];

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, n, 1);
        setBufferOrBytes(commandEncoder, r, 2);
        [commandEncoder setBytes:res.stridesC length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:res.stridesA length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:res.stridesB length:cdims * sizeof(size_m) atIndex:5];

        MTLSize _dispatchExecutionSize;
        if (cdims == 1) {
            _dispatchExecutionSize = MTLSizeMake(res.shape[0], 1, 1);
        } else if (cdims == 2) {
            _dispatchExecutionSize = MTLSizeMake(res.shape[1], res.shape[0], 1);
        } else if (cdims == 3) {
            _dispatchExecutionSize = MTLSizeMake(res.shape[2], res.shape[1], res.shape[0]);
        } else {
            [commandEncoder setBytes:res.shape length:cdims * sizeof(size_m) atIndex:6];
            int ndims = cdims;
            [commandEncoder setBytes:&ndims length:sizeof(int) atIndex:7];
            size_m acc = 1;
            for (uint32_t i = 0; i < cdims - 2; i++) { acc *= res.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(res.shape[cdims-1], res.shape[cdims-2], acc);
        }
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        dispatch_type(output.type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            const T* n_data = (const T*)n.buffer;
            const T* r_data = (const T*)r.buffer;
            for (size_t gid = 0; gid < output.total_size; gid++) {
                size_m rem = gid;
                size_t ni = 0, ri = 0, oi = 0;
                for (int d = cdims - 1; d >= 0; --d) {
                    size_m idx = rem % res.shape[d];
                    ni += idx * res.stridesA[d];
                    ri += idx * res.stridesB[d];
                    oi += idx * res.stridesC[d];
                    rem /= res.shape[d];
                }
                if constexpr (std::is_same_v<T, float> || std::is_same_v<T, float16_t>) {
                    out_data[oi] = (T)comb_f32((float)n_data[ni], (float)r_data[ri]);
                } else {
                    uint64_t v = comb_u64((int64_t)n_data[ni], (int64_t)r_data[ri]);
                    out_data[oi] = v > (uint64_t)std::numeric_limits<T>::max() ? std::numeric_limits<T>::max() : (T)v;
                }
            }
        });
    }
}

matrix matrix::min(const matrix& a, const matrix& b) {
    dtype res_type = promote_types(a.type, b.type);
    matrix result(std::max(a.dims, b.dims), res_type);
    auto primit = new MinPrimitive(a, b);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    broadcast_shapes(a.array_desc, b.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, a.dims, b.dims);
    primit->collapsed_dims_3 = collapse_dims(primit->desc_a->shape(), primit->desc_a->strides(result.dims), primit->desc_b->strides(result.dims), result.strides(), result.dims, INT32_MAX);
    primit->dims_collapsed = true;
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

void matrix::min(const matrix& other, matrix& result, ExecutionDevice exec_device) const {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    const_cast<matrix*>(this)->update_from_trace();
    const_cast<matrix*>(&other)->update_from_trace();
    
    if (result.dims != std::max(dims, other.dims)) {
        throw std::invalid_argument("Incompatible dims of the result mat");
    }
    
    int cdims = ((MinPrimitive *)result.tape)->collapsed_dims_3.out_dims;
    size_m* strideA = ((MinPrimitive *)result.tape)->collapsed_dims_3.stridesA;
    size_m* strideB = ((MinPrimitive *)result.tape)->collapsed_dims_3.stridesB;
    size_m* strideR = ((MinPrimitive *)result.tape)->collapsed_dims_3.stridesC;
    size_m* result_shape = ((MinPrimitive *)result.tape)->collapsed_dims_3.shape;
    
    if (exec_device == ExecutionDevice::METAL) {
        int typeCode = (int)type;
        int kernelCode = -1;
        if (cdims == 0) { kernelCode = 0; }
        else if (cdims == 1) { kernelCode = 0; }
        else if (cdims == 2) { kernelCode = 1; }
        else if (cdims == 3) { kernelCode = 2; }
        else { kernelCode = 3; }
        
        if (!GlobalGPUManager.BrodcastedMinInit[typeCode][kernelCode]) {
            GlobalGPUManager.initBrodcastedMinInit(typeCode, kernelCode);
        }
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
        id<MTLComputePipelineState> pipeline = nil;
        pipeline = GlobalGPUManager.BrodcastedMinComputeState[typeCode][kernelCode];
        [commandEncoder setComputePipelineState:pipeline];
        
        setBufferOrBytes(commandEncoder, result, 0);
        setBufferOrBytes(commandEncoder, *this, 1);
        setBufferOrBytes(commandEncoder, other, 2);
        
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        
        if (cdims == 0) {
            size_m one = 1;
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&one length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        } else if (cdims == 1) {
            [commandEncoder setBytes:strideR length:sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(result_shape[0], 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:strideR length:2 * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(result_shape[1], result_shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:strideR length:3 * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(result_shape[2], result_shape[1], result_shape[0]);
        } else {
            [commandEncoder setBytes:strideR length:cdims * sizeof(size_m) atIndex:3];
            [commandEncoder setBytes:strideA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:strideB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:result_shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= result_shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(result_shape[cdims-1], result_shape[cdims-2], acc);
        }
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    } else {
        if (result.dims == 0) {
            dispatch_type(type, result.buffer, [&](auto *out_data) {
                using T = std::decay_t<decltype(*out_data)>;
                out_data[0] = std::min(static_cast<T*>(buffer)[0], static_cast<T*>(other.buffer)[0]);
            });
            return;
        }
        dispatch_type(type, result.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            for (int gid = 0; gid < result.total_size; gid++) {
                size_t GindexA = 0;
                size_t GindexB = 0;
                size_t indexR = 0;
                int rem = gid;
                for (int i = 0; i < cdims; i++) {
                    indexR = rem / strideR[i];
                    GindexA += indexR * strideA[i];
                    GindexB += indexR * strideB[i];
                    rem %= strideR[i];
                }
                out_data[gid] = std::min(static_cast<T *>(buffer)[GindexA], static_cast<T *>(other.buffer)[GindexB]);
            }
        });
    }
}


matrix matrix::max(int axis, bool keepdims) const {
    if (dims == 0) {
        return *this;
    }
    int outputDims = keepdims ? dims : dims - 1;
    matrix output(outputDims, type);
    
    if (axis < 0) axis += dims;
    
    if (keepdims) {
        memcpy(output.shape(), shape(), output.dims * sizeof(size_m));
        output.shape()[axis] = 1;
    } else {
        memcpy(output.shape(), shape(), axis * sizeof(size_m));
        memcpy(output.shape() + axis, shape() + axis + 1, (output.dims - axis) * sizeof(size_m));
    }
    
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    
    MaxReductionPrimitive* prim = new MaxReductionPrimitive(const_cast<matrix&>(*this), axis, keepdims);
    prim->collapsed_dims = collapse_dims_reduce(shape(), output.strides(), strides(), dims, axis, false, !keepdims, UINT32_MAX);
    prim->has_collapsed_dims = true;
    output.tape = prim;
    
    return output;
}

void matrix::max(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    size_m reduce_axis_stride = strides()[axis];
    size_m noOfOpp = shape()[axis];
    
    MaxReductionPrimitive* primit = static_cast<MaxReductionPrimitive*>(output.tape);
    
    CollapsedDims_2 collapsed;
    uint32_t cdims;
    if (primit->has_collapsed_dims) {
        collapsed = primit->collapsed_dims;
        cdims = collapsed.out_dims;
    } else {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }
    
    if (cdims == 0) {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }

    if (exec_device == ExecutionDevice::METAL) {
        bool use_tgr = (noOfOpp > 256);
        int kernel_idx = cdims >= 4 ? 3 : cdims - 1;
        if (use_tgr) {
            kernel_idx += 4; // TGR kernels are at offset +4
        }
        
        if (!GlobalGPUManager.MaxInit[(int)type][kernel_idx]) {
            GlobalGPUManager.initMax_nd((int)type, kernel_idx);
        }
        
        id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, *this, 1);
        
        [commandEncoder setBytes:&reduce_axis_stride length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:3];
        
        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        
        int x_multiplier = use_tgr ? 256 : 1;
        if (use_tgr) {
            _threadsPerThreadgroup = MTLSizeMake(256, 1, 1);
        }

        if (cdims == 1) {
            [commandEncoder setBytes:&collapsed.stridesA[0] length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&collapsed.stridesB[0] length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[0] * x_multiplier, 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:collapsed.stridesA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[1] * x_multiplier, collapsed.shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:collapsed.stridesA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[2] * x_multiplier, collapsed.shape[1], collapsed.shape[0]);
        } else {
            [commandEncoder setBytes:collapsed.stridesA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:collapsed.shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= collapsed.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[cdims-1] * x_multiplier, collapsed.shape[cdims-2], acc);
        }

        [commandEncoder setComputePipelineState:GlobalGPUManager.MaxComputeState_nd[(int)type][kernel_idx]];
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
    } else {
        dispatch_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            T* in_data = (T*)buffer;
            size_t total_out = output.total_size;
            
            for (size_t gid = 0; gid < total_out; gid++) {
                size_t AxisOffset = 0;
                size_t remaining = gid;
                for (size_t i = 0; i < cdims; i++) {
                    AxisOffset += (remaining / collapsed.stridesA[i]) * collapsed.stridesB[i];
                    remaining %= collapsed.stridesA[i];
                }
                T current_max = dtype_lowest<T>();
                for (size_t i = 0; i < noOfOpp; i++) {
                    current_max = std::max(current_max, in_data[AxisOffset + i * reduce_axis_stride]);
                }
                out_data[gid] = current_max;
            }
        });
    }
}

matrix matrix::max(int start, int end, bool keepdims) const {
    matrix flat = this->flatten(start, end);
    return flat.max(start, keepdims);
}

matrix matrix::max() const{
    matrix flat = this->flatten(0, -1);
    return flat.max(0);
}

matrix matrix::min(int axis, bool keepdims) const{
    if (dims == 0) {
        return *this;
    }
    
    int outputDims = keepdims ? dims : dims - 1;
    matrix output(outputDims, type);
    
    if (axis < 0) axis += dims;
    
    if (keepdims) {
        memcpy(output.shape(), shape(), output.dims * sizeof(size_m));
        output.shape()[axis] = 1;
    } else {
        memcpy(output.shape(), shape(), axis * sizeof(size_m));
        memcpy(output.shape() + axis, shape() + axis + 1, (output.dims - axis) * sizeof(size_m));
    }
    
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);

    MinReductionPrimitive* prim = new MinReductionPrimitive(const_cast<matrix&>(*this), axis, keepdims);
    prim->collapsed_dims = collapse_dims_reduce(shape(), output.strides(), strides(), dims, axis, false, !keepdims, UINT32_MAX);
    prim->has_collapsed_dims = true;
    output.tape = prim;
    
    return output;
}

void matrix::min(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    size_m reduce_axis_stride = strides()[axis];
    size_m noOfOpp = shape()[axis];
    
    MinReductionPrimitive* primit = static_cast<MinReductionPrimitive*>(output.tape);
    
    CollapsedDims_2 collapsed;
    uint32_t cdims;
    if (primit->has_collapsed_dims) {
        collapsed = primit->collapsed_dims;
        cdims = collapsed.out_dims;
    } else {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }
    
    if (cdims == 0) {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }

    if (exec_device == ExecutionDevice::METAL) {
        bool use_tgr = (noOfOpp > 256);
        int kernel_idx = cdims >= 4 ? 3 : cdims - 1;
        if (use_tgr) {
            kernel_idx += 4; // TGR kernels are at offset +4
        }
        
        if (!GlobalGPUManager.MinInit[(int)type][kernel_idx]) {
            GlobalGPUManager.initMin_nd((int)type, kernel_idx);
        }

        id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, *this, 1);
        
        [commandEncoder setBytes:&reduce_axis_stride length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:3];
        
        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        
        int x_multiplier = use_tgr ? 256 : 1;
        if (use_tgr) {
            _threadsPerThreadgroup = MTLSizeMake(256, 1, 1);
        }

        if (cdims == 1) {
            [commandEncoder setBytes:&collapsed.stridesA[0] length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&collapsed.stridesB[0] length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[0] * x_multiplier, 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:collapsed.stridesA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[1] * x_multiplier, collapsed.shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:collapsed.stridesA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[2] * x_multiplier, collapsed.shape[1], collapsed.shape[0]);
        } else {
            [commandEncoder setBytes:collapsed.stridesA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:collapsed.shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= collapsed.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[cdims-1] * x_multiplier, collapsed.shape[cdims-2], acc);
        }

        [commandEncoder setComputePipelineState:GlobalGPUManager.MinComputeState_nd[(int)type][kernel_idx]];
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
    } else {
        dispatch_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            T* in_data = (T*)buffer;
            size_t total_out = output.total_size;
            
            for (size_t gid = 0; gid < total_out; gid++) {
                size_t AxisOffset = 0;
                size_t remaining = gid;
                for (size_t i = 0; i < cdims; i++) {
                    AxisOffset += (remaining / collapsed.stridesA[i]) * collapsed.stridesB[i];
                    remaining %= collapsed.stridesA[i];
                }
                T current_min = dtype_max<T>();
                for (size_t i = 0; i < noOfOpp; i++) {
                    current_min = std::min(current_min, in_data[AxisOffset + i * reduce_axis_stride]);
                }
                out_data[gid] = current_min;
            }
        });
    }
}

matrix matrix::min(int start, int end, bool keepdims) const {
    matrix flat = this->flatten(start, end);
    return flat.min(start, keepdims);
}

matrix matrix::min() const {
    matrix flat = this->flatten(0, -1);
    return flat.min(0);
}

matrix matrix::sum(int axis, bool keepdims) const {
    if (dims == 0) {
        return *this;
    }
    int outputDims = keepdims ? dims : dims - 1;
    matrix output(outputDims, type);
    
    if (axis < 0) axis += dims;
    
    if (keepdims) {
        memcpy(output.shape(), shape(), output.dims * sizeof(size_m));
        output.shape()[axis] = 1;
    } else {
        memcpy(output.shape(), shape(), axis * sizeof(size_m));
        memcpy(output.shape() + axis, shape() + axis + 1, (output.dims - axis) * sizeof(size_m));
    }
    
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    
    SumPrimitive* prim = new SumPrimitive(const_cast<matrix&>(*this), axis, keepdims);
    prim->collapsed_dims = collapse_dims_reduce(shape(), output.strides(), strides(), dims, axis, false, !keepdims, UINT32_MAX);
    prim->has_collapsed_dims = true;
    output.tape = prim;
    
    return output;
}

void matrix::sum(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device) {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }
    
    size_m reduce_axis_stride = strides()[axis];
    size_m noOfOpp = shape()[axis];
    
    SumPrimitive* primit = static_cast<SumPrimitive*>(output.tape);
    
    CollapsedDims_2 collapsed;
    uint32_t cdims = 0;
    if (primit->has_collapsed_dims) {
        collapsed = primit->collapsed_dims;
        cdims = collapsed.out_dims;
    } else {
        cdims = dims > 0 ? dims - 1 : 0;
        int idx = 0;
        for (int i = 0; i < dims; i++) {
            if (i != axis) {
                collapsed.shape[idx] = shape()[i];
                collapsed.stridesA[idx] = keepdims ? output.strides()[i] : output.strides()[idx];
                collapsed.stridesB[idx] = strides()[i];
                idx++;
            }
        }
    }
    
    if (cdims == 0) {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }

    if (exec_device == ExecutionDevice::METAL) {
        bool use_tgr = (noOfOpp > 256);
        int kernel_idx = cdims >= 4 ? 3 : cdims - 1;
        if (use_tgr) {
            kernel_idx += 4; // TGR kernels are at offset +4
        }
        
        if (!GlobalGPUManager.SumInit_nd[(int)type][kernel_idx]) {
            GlobalGPUManager.initSum_nd((int)type, kernel_idx);
        }

        id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, *this, 1);
        
        [commandEncoder setBytes:&reduce_axis_stride length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:3];
        
        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
        
        int x_multiplier = use_tgr ? 256 : 1;
        if (use_tgr) {
            _threadsPerThreadgroup = MTLSizeMake(256, 1, 1);
        }

        if (cdims == 1) {
            [commandEncoder setBytes:&collapsed.stridesA[0] length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&collapsed.stridesB[0] length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[0] * x_multiplier, 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:collapsed.stridesA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[1] * x_multiplier, collapsed.shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:collapsed.stridesA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[2] * x_multiplier, collapsed.shape[1], collapsed.shape[0]);
        } else {
            [commandEncoder setBytes:collapsed.stridesA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:collapsed.shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];
            
            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= collapsed.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[cdims-1] * x_multiplier, collapsed.shape[cdims-2], acc);
        }

        [commandEncoder setComputePipelineState:GlobalGPUManager.SumComputeState_nd[(int)type][kernel_idx]];
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
    } else {
        dispatch_type(type, output.buffer, [&](auto *out_data) {
            using T = std::decay_t<decltype(*out_data)>;
            T* in_data = (T*)buffer;
            size_t total_out = output.total_size;
            
            for (size_t gid = 0; gid < total_out; gid++) {
                size_t AxisOffset = 0;
                size_t remaining = gid;
                for (size_t i = 0; i < cdims; i++) {
                    AxisOffset += (remaining / collapsed.stridesA[i]) * collapsed.stridesB[i];
                    remaining %= collapsed.stridesA[i];
                }
                T current_sum = 0;
                for (size_t i = 0; i < noOfOpp; i++) {
                    current_sum += in_data[AxisOffset + i * reduce_axis_stride];
                }
                out_data[gid] = current_sum;
            }
        });
    }
}

matrix matrix::sum(int start, int end, bool keepdims) const {
    matrix flat = this->flatten(start, end);
    return flat.sum(start, keepdims);
}

matrix matrix::sum() const {
    matrix flat = this->flatten(0, -1);
    return flat.sum(0);
}

matrix matrix::mean(int axis, bool keepdims) const {
    matrix s = this->sum(axis, keepdims);
    if (axis < 0) axis += dims; // shape()[-1] would read before the shape array
    return s / (float)shape()[axis];
}

matrix matrix::mean(int start, int end, bool keepdims) const {
    matrix s = this->sum(start, end, keepdims);
    int real_start = (start < 0) ? start + dims : start;
    int real_end = (end < 0) ? end + dims : end;
    size_m collapse_size = 1;
    for (int i = real_start; i <= real_end; i++) {
        collapse_size *= shape()[i];
    }
    return s / (float)collapse_size;
}

matrix matrix::mean() const {
    matrix s = this->sum();
    return s / (float)total_size;
}

matrix matrix::rms(int axis, bool keepdims) const {
    matrix sq = (*this) * (*this);
    matrix m = sq.mean(axis, keepdims);
    return matrix::sqrt(m);
}

matrix matrix::rms(int start, int end, bool keepdims) const {
    matrix sq = (*this) * (*this);
    matrix m = sq.mean(start, end, keepdims);
    return matrix::sqrt(m);
}

matrix matrix::rms() const {
    matrix sq = (*this) * (*this);
    matrix m = sq.mean();
    return matrix::sqrt(m);
}

// L2 norm: sqrt of the sum of squares (np.linalg.norm / mx.linalg.norm with ord=None).
matrix matrix::norm(int axis, bool keepdims) const {
    matrix sq = (*this) * (*this);
    matrix s = sq.sum(axis, keepdims);
    return matrix::sqrt(s);
}

matrix matrix::norm(int start, int end, bool keepdims) const {
    matrix sq = (*this) * (*this);
    matrix s = sq.sum(start, end, keepdims);
    return matrix::sqrt(s);
}

matrix matrix::norm() const {
    matrix sq = (*this) * (*this);
    matrix s = sq.sum();
    return matrix::sqrt(s);
}

//matrix matrix::operator[](int index) {
//    if (dims == 0) throw std::runtime_error("Cannot slice a 0-dimensional matrix");
//    if (index >= shape()[0]) throw std::runtime_error("Index out of bounds");
//    if (index < 0) index + dims;
//    
//    matrix output(dims-1, type);
//    
//    output.flags = flags;
//    output.flags |= NON_OWNERSHIP_FLAG;
//    
//    
//    if (dims > 1) {
//        memcpy(output.shape(),   shape() + 1, (dims - 1) * sizeof(size_m));
//        memcpy(output.strides(), strides() + 1, (dims - 1) * sizeof(size_m));
//    }
//    output.total_size = output.accumul(0, output.dims);
//    output.tape = new SlicePrimitive()
//    return output;
//}

matrix matrix::take(const matrix& index, int axis) const {
    if (!is_integral(index.type)) throw std::runtime_error("take: indices must have an integer dtype");
    matrix output(dims - 1 + index.dims, type);
    // replaces the input axis shape with index shape =>
    // inp shape [s0, s1, ... axis ..., s_n]
    // index shape [i0, i1 .. i_m]
    // output shape [[s0, s1, ... (i0, i1 .. i_m) ..., s_n]]
    memcpy(output.shape(), shape(), axis * sizeof(size_m));
    memcpy(output.shape() + axis, index.shape(), index.dims * sizeof(size_m));
    memcpy(output.shape() + axis + index.dims, shape() + axis + 1, (dims - axis - 1) * sizeof(size_m));
    
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    output.tape = new TakePrimitive(const_cast<matrix&>(*this), const_cast<matrix&>(index), axis);
    return output;
}

// take's output is the source's axes with the index's axes spliced in at `axis`. Per output axis,
// how far one step moves in the source and in the index (0 where it moves neither); the gathered
// axis itself is reached through the index value times strides()[axis].
static void take_effective_strides(const matrix& src, const matrix& index, int axis, uint32_t cdims,
                                   size_m* eff_src_strides, size_m* eff_idx_strides) {
    if (cdims > MAX_TENSOR_DIMS) throw std::invalid_argument("take: output has more than MAX_TENSOR_DIMS dimensions");
    if (cdims == 0) return;
    memset(eff_src_strides, 0, cdims * sizeof(size_m));
    memset(eff_idx_strides, 0, cdims * sizeof(size_m));
    memcpy(eff_src_strides, src.strides(), axis * sizeof(size_m));
    memcpy(eff_idx_strides + axis, index.strides(), index.dims * sizeof(size_m));
    memcpy(eff_src_strides + index.dims + axis, src.strides() + axis + 1, (src.dims - axis - 1) * sizeof(size_m));
}

void matrix::take_backend_gpu(const matrix& index, matrix& output, int axis) const {
    uint32_t cdims = output.dims; // Dimension should be based on output
    size_m eff_src_strides[MAX_TENSOR_DIMS];
    size_m eff_idx_strides[MAX_TENSOR_DIMS];
    take_effective_strides(*this, index, axis, cdims, eff_src_strides, eff_idx_strides);

    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    int typeCode = (int)type;
    int idxTypeCode = (int)index.type;
    int kernel_code = cdims > 3 ? 3 : (cdims == 0 ? 0 : cdims - 1);

    if (!GlobalGPUManager.TakeInit_nd[typeCode][kernel_code][idxTypeCode]) {
        GlobalGPUManager.initTake_nd(typeCode, kernel_code, idxTypeCode);
    }
    id<MTLComputePipelineState> state = GlobalGPUManager.TakeComputeState_nd[typeCode][kernel_code][idxTypeCode];
    [commandEncoder setComputePipelineState:state];

    setBufferOrBytes(commandEncoder, output, 0); // dst
    setBufferOrBytes(commandEncoder, *this, 1); // src
    setBufferOrBytes(commandEncoder, index, 2); // indices

    auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

    if (cdims == 0 || cdims == 1) {
        size_m out_stride = cdims == 0 ? 1 : output.strides()[0];
        size_m src_stride = cdims == 0 ? 0 : eff_src_strides[0];
        size_m idx_stride = cdims == 0 ? 0 : eff_idx_strides[0];
        [commandEncoder setBytes:&out_stride length:sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:&src_stride length:sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:&idx_stride length:sizeof(size_m) atIndex:5];
        
        size_m src_axis_stride = strides()[axis];
        [commandEncoder setBytes:&src_axis_stride length:sizeof(size_m) atIndex:6];
        
        _dispatchExecutionSize = MTLSizeMake(cdims == 0 ? 1 : output.shape()[0], 1, 1);
    } else if (cdims == 2) {
        [commandEncoder setBytes:output.strides() length:2 * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:eff_src_strides length:2 * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:eff_idx_strides length:2 * sizeof(size_m) atIndex:5];
        
        size_m src_axis_stride = strides()[axis];
        [commandEncoder setBytes:&src_axis_stride length:sizeof(size_m) atIndex:6];
        
        _dispatchExecutionSize = MTLSizeMake(output.shape()[1], output.shape()[0], 1);
    } else if (cdims == 3) {
        [commandEncoder setBytes:output.strides() length:3 * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:eff_src_strides length:3 * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:eff_idx_strides length:3 * sizeof(size_m) atIndex:5];
        
        size_m src_axis_stride = strides()[axis];
        [commandEncoder setBytes:&src_axis_stride length:sizeof(size_m) atIndex:6];
        
        _dispatchExecutionSize = MTLSizeMake(output.shape()[2], output.shape()[1], output.shape()[0]);
    } else {
        [commandEncoder setBytes:output.strides() length:cdims * sizeof(size_m) atIndex:3];
        [commandEncoder setBytes:eff_src_strides length:cdims * sizeof(size_m) atIndex:4];
        [commandEncoder setBytes:eff_idx_strides length:cdims * sizeof(size_m) atIndex:5];
        
        size_m src_axis_stride = strides()[axis];
        [commandEncoder setBytes:&src_axis_stride length:sizeof(size_m) atIndex:6];
        
        [commandEncoder setBytes:output.shape() length:cdims * sizeof(size_m) atIndex:7];
        int ndim = cdims;
        [commandEncoder setBytes:&ndim length:sizeof(int) atIndex:8];
        
        size_m total_threads = output.total_size;
        size_m threads_y = output.shape()[cdims-2];
        size_m threads_x = output.shape()[cdims-1];
        size_m threads_z = total_threads / (threads_x * threads_y);
        _dispatchExecutionSize = MTLSizeMake(threads_x, threads_y, threads_z);
    }
    
    // We don't need to pass axis to the GPU anymore since we resolved it on CPU!

    [commandEncoder dispatchThreads:_dispatchExecutionSize
              threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, state.maxTotalThreadsPerThreadgroup)];
}

// take on the CPU when the source's block after `axis` (what the gather keeps whole), the index and
// the output are packed: out[o, i, :] = src[o, idx[i], :] is then one contiguous row copy per outer
// position o and index position i, written to the output in order. The copy is chosen once per
// call, not per row: a fixed-size memcpy (plain loads and stores once inlined) for the common small
// rows, a runtime memcpy for the rest. Returns false, having copied nothing, for any other layout.
// m's axes from `first` on are packed: back to back, the last one fastest (an axis of size 1 can have
// any stride). Used by take and scatter to move a whole block per index with one memcpy.
static bool packed_from(const matrix& m, int first) {
    size_m expected = 1;
    for (int d = (int)m.dims - 1; d >= first; d--) {
        if (m.shape()[d] != 1 && m.strides()[d] != expected) return false;
        expected *= m.shape()[d];
    }
    return true;
}

static bool take_rows_cpu(const matrix& src, const matrix& index, matrix& output, int axis) {
    if (!packed_from(src, axis + 1) || !packed_from(index, 0) || !packed_from(output, 0)) return false;

    const size_t elem = dtype_size(src.type);
    const size_t row_bytes = src.accumul(axis + 1, src.dims) * elem;
    const size_t axis_bytes = (size_t)src.strides()[axis] * elem;
    const size_t rows_per_outer = index.total_size;
    const size_t outer_total = src.accumul(0, axis);
    const size_m* shape = src.shape();
    const size_m* strides = src.strides();
    const uint8_t* s = (const uint8_t*)src.buffer;
    uint8_t* d = (uint8_t*)output.buffer;

    dispatch_int_type(index.type, index.buffer, [&](auto* idx) {
        // The outer axes (before `axis`) are walked with an odometer: a carry when one wraps.
        // Everything the row loop reads is a local: byte stores may alias anything captured by
        // reference, which would force a reload of each per row.
        auto run = [&](auto copy_row) {
            const auto* ix = idx;
            const size_t n = rows_per_outer, rb = row_bytes, ab = axis_bytes;
            uint8_t* out = d;
            size_m coord[MAX_TENSOR_DIMS] = {};
            size_t outer_off = 0;
            for (size_t o = 0; o < outer_total; o++) {
                const uint8_t* base = s + outer_off;
                for (size_t i = 0; i < n; i++, out += rb) copy_row(out, base + (size_t)ix[i] * ab);
                for (int a = axis - 1; a >= 0; a--) {
                    if (++coord[a] < shape[a]) { outer_off += (size_t)strides[a] * elem; break; }
                    coord[a] = 0;
                    outer_off -= (size_t)(shape[a] - 1) * strides[a] * elem;
                }
            }
        };
        switch (row_bytes) {
            case 1:  run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 1); }); break;
            case 2:  run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 2); }); break;
            case 3:  run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 3); }); break;
            case 4:  run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 4); }); break;
            case 6:  run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 6); }); break;
            case 8:  run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 8); }); break;
            case 12: run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 12); }); break;
            case 16: run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 16); }); break;
            case 24: run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 24); }); break;
            case 32: run([](uint8_t* o, const uint8_t* i) { memcpy(o, i, 32); }); break;
            default: run([row_bytes](uint8_t* o, const uint8_t* i) { memcpy(o, i, row_bytes); }); break;
        }
    });
    return true;
}

// CPU backend for take. Rank-specialized like resample_backend_cpu: plain nested loops up to rank
// 3, each outer axis's offsets computed once per row instead of per element, so there's no
// per-element modulo/division chain. Rank 4+ steps through the leading axes with an odometer
// (a carry when an axis wraps, no modulo) and runs the same two inner loops over the last two.
void matrix::take_backend_cpu(const matrix& index, matrix& output, int axis) const {
    const uint32_t cdims = output.dims;
    if (output.total_size == 0) return;
    if (take_rows_cpu(*this, index, output, axis)) return;
    size_m eff_src_strides[MAX_TENSOR_DIMS];
    size_m eff_idx_strides[MAX_TENSOR_DIMS];
    take_effective_strides(*this, index, axis, cdims, eff_src_strides, eff_idx_strides);
    const size_t src_axis_stride = strides()[axis];
    const size_m* out_shape = output.shape();
    const size_m* out_strides = output.strides();

    // take only moves elements: it runs on their size. The indices are read as their own integer type.
    dispatch_size(type, buffer, [&](auto* src) {
        using T = std::remove_pointer_t<decltype(src)>;
        T* dst = (T*)output.buffer;
        dispatch_int_type(index.type, index.buffer, [&](auto* idx) {
            // One element: the index value at idx_off picks the source slice; src_off is the
            // offset along every other axis.
            // By value: the element stores may alias anything (dispatch_size's carriers), so anything
            // read through a reference would be reloaded after every store.
            auto gather = [dst, src, idx, src_axis_stride](size_t dst_off, size_t src_off, size_t idx_off) {
                dst[dst_off] = src[src_off + (size_t)idx[idx_off] * src_axis_stride];
            };
            // The last two output axes, from a base offset in dst / src / idx.
            auto inner_2d = [&](size_t d, size_t s, size_t x, uint32_t a) {
                const size_t od0 = out_strides[a], os0 = eff_src_strides[a], ox0 = eff_idx_strides[a];
                const size_t od1 = out_strides[a + 1], os1 = eff_src_strides[a + 1], ox1 = eff_idx_strides[a + 1];
                const size_m n0 = out_shape[a], n1 = out_shape[a + 1];
                for (size_m i = 0; i < n0; i++) {
                    const size_t di = d + i * od0, si = s + i * os0, xi = x + i * ox0;
                    for (size_m j = 0; j < n1; j++) gather(di + j * od1, si + j * os1, xi + j * ox1);
                }
            };

            if (cdims == 0) {
                gather(0, 0, 0);
            } else if (cdims == 1) {
                const size_t od0 = out_strides[0], os0 = eff_src_strides[0], ox0 = eff_idx_strides[0];
                for (size_m i = 0; i < out_shape[0]; i++) gather(i * od0, i * os0, i * ox0);
            } else if (cdims == 2) {
                inner_2d(0, 0, 0, 0);
            } else if (cdims == 3) {
                const size_t od0 = out_strides[0], os0 = eff_src_strides[0], ox0 = eff_idx_strides[0];
                for (size_m i = 0; i < out_shape[0]; i++) inner_2d(i * od0, i * os0, i * ox0, 1);
            } else {
                const uint32_t lead = cdims - 2;
                size_m coord[MAX_TENSOR_DIMS] = {};
                size_t d = 0, s = 0, x = 0;
                const size_t lead_total = output.accumul(0, lead);
                for (size_t n = 0; n < lead_total; n++) {
                    inner_2d(d, s, x, lead);
                    for (int a = (int)lead - 1; a >= 0; a--) {
                        if (++coord[a] < out_shape[a]) {
                            d += out_strides[a]; s += eff_src_strides[a]; x += eff_idx_strides[a];
                            break;
                        }
                        coord[a] = 0;
                        d -= (size_t)(out_shape[a] - 1) * out_strides[a];
                        s -= (size_t)(out_shape[a] - 1) * eff_src_strides[a];
                        x -= (size_t)(out_shape[a] - 1) * eff_idx_strides[a];
                    }
                }
            }
        });
    });
}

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

    // out starts as a copy of dst (blit when both are contiguous), then the scatter
    // kernel runs after it on the same command buffer.
    if (dst.total_size == 0) return;
    matrix::copyGPUinplace(output, dst, 0, Execution::Encode);
    if (primit->update_count == 0) return;

    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    int typeCode = (int)output.type;
    int idxTypeCode = (int)indices.type;
    int kernel_code = cdims > 3 ? 3 : cdims - 1;

    if (!GlobalGPUManager.ScatterInit_nd[typeCode][kernel_code][idxTypeCode]) {
        GlobalGPUManager.initScatter_nd(typeCode, kernel_code, idxTypeCode);
    }
    id<MTLComputePipelineState> pipeline = nil;
    pipeline = GlobalGPUManager.ScatterComputeState_nd[typeCode][kernel_code][idxTypeCode];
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

matrix matrix::cross(const matrix& a, const matrix& b, int axis) {
    matrix lhs = a;
    matrix rhs = b;
    
    uint32_t out_dims = fmax(a.dims, b.dims);
    dtype out_type = promote_types(lhs.type, rhs.type);   // as MLX linalg::cross: ints stay ints, complex works
    
    matrix result(out_dims, out_type);
    if (axis < 0) axis += out_dims;
    if (axis < 0 || axis >= (int)out_dims) throw std::invalid_argument("cross: axis out of range");

    // As MLX: each vector axis is 2 or 3 long and is never padded; the kernels drop a size-2 side's terms.
    // Shapes align from the right, so an input's vector axis is axis - (out_dims - dims).
    for (const matrix* m : {&lhs, &rhs}) {
        int ax = axis - (int)(out_dims - m->dims);
        size_m n = ax >= 0 ? m->shape()[ax] : 0;
        if (n != 2 && n != 3) throw std::invalid_argument("cross: the vector axis must have size 2 or 3");
    }
    
    // The kernels read the vector axes by stride, so only a dtype change copies
    if (lhs.type != out_type) lhs = lhs.astype(out_type, true);
    if (rhs.type != out_type) rhs = rhs.astype(out_type, true);

    const int a_axis = axis - (int)(out_dims - lhs.dims), b_axis = axis - (int)(out_dims - rhs.dims);
    auto primit = new CrossPrimitive(lhs, rhs);
    primit->axis = axis;
    primit->cross_case = (lhs.shape()[a_axis] == 3) | ((rhs.shape()[b_axis] == 3) << 1);
    primit->desc_a = BroadcastDescriptor::create(result.dims);
    primit->desc_b = BroadcastDescriptor::create(result.dims);
    // The vector axes (2 or 3 long) don't broadcast: the output's is 3
    broadcast_shapes(lhs.array_desc, rhs.array_desc, result.array_desc,
                     primit->desc_a, primit->desc_b, lhs.dims, rhs.dims, axis, 3);
    primit->vstride[0] = lhs.strides()[a_axis];
    primit->vstride[1] = rhs.strides()[b_axis];
    primit->vstride[2] = result.strides()[axis];
    // The vector axis is left out (and splits the collapse), so each collapsed index is one vector
    primit->collapsed_dims_3 = collapse_dims_reduce(
        primit->desc_a->shape(),
        primit->desc_a->strides(result.dims),
        primit->desc_b->strides(result.dims),
        result.strides(), result.dims, axis, false, UINT32_MAX);
    result.total_size = result.accumul(0, result.dims);
    result.tape = primit;
    return result;
}

void matrix::cross_cpu_brodcasted(matrix &other, matrix &result) {
    CrossPrimitive* primit = static_cast<CrossPrimitive*>(result.tape);
    auto& collapsed_dims = primit->collapsed_dims_3;
    
    // a, b and result share the promoted dtype (cross casts both inputs to it)
    auto cross_cpu = [&](auto* out) {
        using T = std::decay_t<decltype(*out)>;
        // __restrict: the output never overlaps the inputs, so stores don't force reloads
        T* __restrict dst = out;
        const T* __restrict src_a = (const T*)buffer;
        const T* __restrict src_b = (const T*)other.buffer;

        const size_m va = primit->vstride[0], vb = primit->vstride[1], vr = primit->vstride[2];

        // MLX's four cases, picked once: a size-2 side has no third component, so its terms drop out
        auto run = [&](auto case_k) {
            constexpr int K = decltype(case_k)::value;
            // always_inline: -O0 would otherwise make this a call per vector. By-value captures: copies
            // that no store through dst can alias, so they stay in registers (char-type T aliases anything)
            auto cross_at = [dst, src_a, src_b, va, vb, vr](size_t ia, size_t ib, size_t ir) __attribute__((always_inline)) {
                const T a0 = src_a[ia], a1 = src_a[ia + va], b0 = src_b[ib], b1 = src_b[ib + vb];
                if constexpr (K == 3) {
                    const T a2 = src_a[ia + 2*va], b2 = src_b[ib + 2*vb];
                    dst[ir]      = T(a1 * b2 - a2 * b1);
                    dst[ir + vr] = T(a2 * b0 - a0 * b2);
                } else if constexpr (K == 1) {
                    const T a2 = src_a[ia + 2*va];
                    dst[ir]      = T(T(0) - a2 * b1);
                    dst[ir + vr] = T(a2 * b0);
                } else if constexpr (K == 2) {
                    const T b2 = src_b[ib + 2*vb];
                    dst[ir]      = T(a1 * b2);
                    dst[ir + vr] = T(T(0) - a0 * b2);
                } else {
                    dst[ir] = dst[ir + vr] = T(0);
                }
                dst[ir + 2*vr] = T(a0 * b1 - a1 * b0);
            };
            // One vector per collapsed index; the vector axes are read with va / vb / vr
            const size_m* sh = collapsed_dims.shape;
            const size_m* sa = collapsed_dims.stridesA;
            const size_m* sb = collapsed_dims.stridesB;
            const size_m* sr = collapsed_dims.stridesC;
            const int cdims = collapsed_dims.out_dims;
            if (cdims == 0) {
                cross_at(0, 0, 0);   // one vector: the collapse drops size-1 outer dims, so [3], [1, 3], ... land here
            } else if (cdims == 1) {
                for (size_m i = 0; i < sh[0]; i++)
                    cross_at(i * sa[0], i * sb[0], i * sr[0]);
            } else if (cdims == 2) {
                for (size_m i = 0; i < sh[0]; i++)
                    for (size_m j = 0; j < sh[1]; j++)
                        cross_at(i * sa[0] + j * sa[1], i * sb[0] + j * sb[1], i * sr[0] + j * sr[1]);
            } else if (cdims == 3) {
                for (size_m i = 0; i < sh[0]; i++)
                    for (size_m j = 0; j < sh[1]; j++)
                        for (size_m k = 0; k < sh[2]; k++)
                            cross_at(i * sa[0] + j * sa[1] + k * sa[2], i * sb[0] + j * sb[1] + k * sb[2], i * sr[0] + j * sr[1] + k * sr[2]);
            } else {
                // div/mod only once per outer index, over the leading cdims - 3 dims
                const int o_dims = cdims - 3;
                size_m outer = 1;
                for (int d = 0; d < o_dims; d++) outer *= sh[d];
                for (size_m o = 0; o < outer; o++) {
                    size_t ba = 0, bb = 0, br = 0;
                    size_m rem = o;
                    for (int d = o_dims - 1; d >= 0; d--) {
                        size_m idx = rem % sh[d];
                        ba += idx * sa[d]; bb += idx * sb[d]; br += idx * sr[d];
                        rem /= sh[d];
                    }
                    for (size_m i = 0; i < sh[o_dims]; i++)
                        for (size_m j = 0; j < sh[o_dims + 1]; j++)
                            for (size_m k = 0; k < sh[o_dims + 2]; k++)
                                cross_at(ba + i * sa[o_dims] + j * sa[o_dims + 1] + k * sa[o_dims + 2],
                                         bb + i * sb[o_dims] + j * sb[o_dims + 1] + k * sb[o_dims + 2],
                                         br + i * sr[o_dims] + j * sr[o_dims + 1] + k * sr[o_dims + 2]);
                }
            }
        };
        switch (primit->cross_case) {
            case 3: run(std::integral_constant<int, 3>{}); break;
            case 2: run(std::integral_constant<int, 2>{}); break;
            case 1: run(std::integral_constant<int, 1>{}); break;
            default: run(std::integral_constant<int, 0>{}); break;
        }
    };
    dispatch_any_type(result.type, result.buffer, cross_cpu);
}

void matrix::cross_gpu_brodcasted(matrix &other, matrix &result) {
    CrossPrimitive* primit = static_cast<CrossPrimitive*>(result.tape);
    auto& collapsed_dims = primit->collapsed_dims_3;
    
    id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
    id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();
    
    setBufferOrBytes(commandEncoder, result, 0);
    setBufferOrBytes(commandEncoder, *this, 1);
    setBufferOrBytes(commandEncoder, other, 2);
    
    [commandEncoder setBytes:collapsed_dims.stridesC length:sizeof(size_m)*10 atIndex:3];
    [commandEncoder setBytes:collapsed_dims.stridesA length:sizeof(size_m)*10 atIndex:4];
    [commandEncoder setBytes:collapsed_dims.stridesB length:sizeof(size_m)*10 atIndex:5];
    
    [commandEncoder setBytes:primit->vstride length:sizeof(primit->vstride) atIndex:9];

    int typeCode = (int)type;
    const uint32_t cdims = collapsed_dims.out_dims;
    const size_m* sh = collapsed_dims.shape;
    // Kernels 0-2 are the 1D/2D/3D ones (a single vector, cdims == 0, runs the 1D kernel on gid 0); 3 is ND
    int dimSpecialiation = cdims > 3 ? 3 : (cdims == 0 ? 0 : (int)cdims - 1);
    MTLSize _dispatchExecutionSize;
    if (cdims == 0) {
        _dispatchExecutionSize = MTLSizeMake(1, 1, 1);
    } else if (cdims == 1) {
        _dispatchExecutionSize = MTLSizeMake(sh[0], 1, 1);
    } else if (cdims == 2) {
        _dispatchExecutionSize = MTLSizeMake(sh[1], sh[0], 1);
    } else if (cdims == 3) {
        _dispatchExecutionSize = MTLSizeMake(sh[2], sh[1], sh[0]);
    } else {
        // x, y walk the two innermost dims; z folds the rest, so only gid.z is split with div/mod
        [commandEncoder setBytes:&cdims length:sizeof(int) atIndex:6];
        [commandEncoder setBytes:sh length:sizeof(size_m) * cdims atIndex:7];
        size_m outer = 1;
        for (uint32_t i = 0; i < cdims - 2; i++) outer *= sh[i];
        _dispatchExecutionSize = MTLSizeMake(sh[cdims - 1], sh[cdims - 2], outer);
    }
    
    const int crossCase = primit->cross_case;   // compiled into the pipeline (function constant)
    if (!GlobalGPUManager.BrodcastedCrossInit[typeCode][dimSpecialiation][crossCase]) {
        GlobalGPUManager.initBrodcastedCrossInit(typeCode, dimSpecialiation, crossCase);
    }
    id<MTLComputePipelineState> pipeline = GlobalGPUManager.BrodcastedCrossComputeState[typeCode][dimSpecialiation][crossCase];
    [commandEncoder setComputePipelineState:pipeline];
    if (result.total_size > 0) {
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup)];
    }
}

matrix matrix::argmax(int axis, bool keepdims) const {
    if (dims == 0) {
        return matrix::zeros({}, dtype::Int32);
    }
    int outputDims = keepdims ? dims : dims - 1;
    matrix output(outputDims, dtype::Int32);
    
    if (axis < 0) axis += dims;
    
    if (keepdims) {
        memcpy(output.shape(), shape(), output.dims * sizeof(size_m));
        output.shape()[axis] = 1;
    } else {
        if (axis > 0) {
            memcpy(output.shape(), shape(), axis * sizeof(size_m));
        }
        if (axis < dims - 1) {
            memcpy(output.shape() + axis, shape() + axis + 1, (output.dims - axis) * sizeof(size_m));
        }
    }
    
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    
    ArgMaxPrimitive* prim = new ArgMaxPrimitive(const_cast<matrix&>(*this), axis, keepdims);
    prim->collapsed_dims = collapse_dims_reduce(shape(), output.strides(), strides(), dims, axis, false, !keepdims, UINT32_MAX);
    prim->has_collapsed_dims = true;
    output.tape = prim;
    
    return output;
}

void matrix::argmax(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device) const {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }

    size_m reduce_axis_stride = strides()[axis];
    size_m noOfOpp = shape()[axis];

    ArgMaxPrimitive* primit = static_cast<ArgMaxPrimitive*>(output.tape);
    
    CollapsedDims_2 collapsed;
    uint32_t cdims;
    if (primit->has_collapsed_dims) {
        collapsed = primit->collapsed_dims;
        cdims = collapsed.out_dims;
    } else {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }
    
    if (cdims == 0) {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }

    if (exec_device == ExecutionDevice::METAL) {
        bool use_tgr = (noOfOpp > 256);
        int kernel_idx = cdims >= 4 ? 3 : cdims - 1;
        if (use_tgr) {
            kernel_idx += 4; // TGR kernels are at offset +4
        }

        if (!GlobalGPUManager.ArgMaxInit[(int)type][kernel_idx]) {
            GlobalGPUManager.initArgMax_nd((int)type, kernel_idx);
        }
        id<MTLComputePipelineState> pipeline = GlobalGPUManager.ArgMaxComputeState_nd[(int)type][kernel_idx];

        id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, *this, 1);

        [commandEncoder setBytes:&reduce_axis_stride length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:3];

        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        // TGR: one threadgroup per output, as wide as the axis can keep busy (at least 4 elements a
        // thread, up to 1024 threads), always whole 32-lane simdgroups so every shuffle lane is live.
        NSUInteger x_multiplier = 1;
        if (use_tgr) {
            NSUInteger width = std::min<NSUInteger>(1024, pipeline.maxTotalThreadsPerThreadgroup) / 32 * 32;
            while (width > 32 && width * 4 > noOfOpp) {
                width = std::max<NSUInteger>(32, width / 2 / 32 * 32);
            }
            x_multiplier = width;
            _threadsPerThreadgroup = MTLSizeMake(width, 1, 1);
        }

        if (cdims == 1) {
            [commandEncoder setBytes:&collapsed.stridesA[0] length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&collapsed.stridesB[0] length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[0] * x_multiplier, 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:collapsed.stridesA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[1] * x_multiplier, collapsed.shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:collapsed.stridesA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[2] * x_multiplier, collapsed.shape[1], collapsed.shape[0]);
        } else {
            [commandEncoder setBytes:collapsed.stridesA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:collapsed.shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];

            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= collapsed.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[cdims-1] * x_multiplier, collapsed.shape[cdims-2], acc);
        }

        if (!use_tgr) {
            _threadsPerThreadgroup = threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup);
        }

        [commandEncoder setComputePipelineState:pipeline];
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
        return;
    }

    dispatch_type(type, buffer, [&](auto *in_data) {
        using T = std::decay_t<decltype(*in_data)>;
        int32_t* out_data = (int32_t*)output.buffer;
        size_t total_out = output.total_size;

        for (size_t gid = 0; gid < total_out; gid++) {
            size_t AxisOffset = 0;
            size_t remaining = gid;
            for (size_t i = 0; i < cdims; i++) {
                AxisOffset += (remaining / collapsed.stridesA[i]) * collapsed.stridesB[i];
                remaining %= collapsed.stridesA[i];
            }
            T current_max = dtype_lowest<T>();
            int32_t current_argmax = 0;
            for (size_t i = 0; i < noOfOpp; i++) {
                T val = in_data[AxisOffset + i * reduce_axis_stride];
                if (val > current_max) {
                    current_max = val;
                    current_argmax = (int32_t)i;
                }
            }
            out_data[gid] = current_argmax;
        }
    });
}

matrix matrix::argmin(int axis, bool keepdims) const {
    if (dims == 0) {
        return matrix::zeros({}, dtype::Int32);
    }
    int outputDims = keepdims ? dims : dims - 1;
    matrix output(outputDims, dtype::Int32);
    
    if (axis < 0) axis += dims;
    
    if (keepdims) {
        memcpy(output.shape(), shape(), output.dims * sizeof(size_m));
        output.shape()[axis] = 1;
    } else {
        if (axis > 0) {
            memcpy(output.shape(), shape(), axis * sizeof(size_m));
        }
        if (axis < dims - 1) {
            memcpy(output.shape() + axis, shape() + axis + 1, (output.dims - axis) * sizeof(size_m));
        }
    }
    
    output.calcStrides();
    output.total_size = output.accumul(0, output.dims);
    
    ArgMinPrimitive* prim = new ArgMinPrimitive(const_cast<matrix&>(*this), axis, keepdims);
    prim->collapsed_dims = collapse_dims_reduce(shape(), output.strides(), strides(), dims, axis, false, !keepdims, UINT32_MAX);
    prim->has_collapsed_dims = true;
    output.tape = prim;
    
    return output;
}

void matrix::argmin(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device) const {
    if (exec_device == ExecutionDevice::AUTO) {
        exec_device = total_size > 10 ? ExecutionDevice::METAL : ExecutionDevice::CPU;
    }

    size_m reduce_axis_stride = strides()[axis];
    size_m noOfOpp = shape()[axis];
    
    ArgMinPrimitive* primit = static_cast<ArgMinPrimitive*>(output.tape);
    
    CollapsedDims_2 collapsed;
    uint32_t cdims;
    if (primit->has_collapsed_dims) {
        collapsed = primit->collapsed_dims;
        cdims = collapsed.out_dims;
    } else {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }
    
    if (cdims == 0) {
        cdims = 1;
        collapsed.stridesA[0] = 1;
        collapsed.stridesB[0] = 1;
        collapsed.shape[0] = 1;
    }

    if (exec_device == ExecutionDevice::METAL) {
        bool use_tgr = (noOfOpp > 256);
        int kernel_idx = cdims >= 4 ? 3 : cdims - 1;
        if (use_tgr) {
            kernel_idx += 4; // TGR kernels are at offset +4
        }

        if (!GlobalGPUManager.ArgMinInit[(int)type][kernel_idx]) {
            GlobalGPUManager.initArgMin_nd((int)type, kernel_idx);
        }
        id<MTLComputePipelineState> pipeline = GlobalGPUManager.ArgMinComputeState_nd[(int)type][kernel_idx];

        id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
        id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getCommandEncoder();

        setBufferOrBytes(commandEncoder, output, 0);
        setBufferOrBytes(commandEncoder, *this, 1);

        [commandEncoder setBytes:&reduce_axis_stride length: sizeof(size_m) atIndex:2];
        [commandEncoder setBytes:&noOfOpp length: sizeof(size_m) atIndex:3];

        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
        auto _dispatchExecutionSize = MTLSizeMake(1, 1, 1);

        // TGR: one threadgroup per output, as wide as the axis can keep busy (at least 4 elements a
        // thread, up to 1024 threads), always whole 32-lane simdgroups so every shuffle lane is live.
        NSUInteger x_multiplier = 1;
        if (use_tgr) {
            NSUInteger width = std::min<NSUInteger>(1024, pipeline.maxTotalThreadsPerThreadgroup) / 32 * 32;
            while (width > 32 && width * 4 > noOfOpp) {
                width = std::max<NSUInteger>(32, width / 2 / 32 * 32);
            }
            x_multiplier = width;
            _threadsPerThreadgroup = MTLSizeMake(width, 1, 1);
        }

        if (cdims == 1) {
            [commandEncoder setBytes:&collapsed.stridesA[0] length:sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:&collapsed.stridesB[0] length:sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[0] * x_multiplier, 1, 1);
        } else if (cdims == 2) {
            [commandEncoder setBytes:collapsed.stridesA length:2 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:2 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[1] * x_multiplier, collapsed.shape[0], 1);
        } else if (cdims == 3) {
            [commandEncoder setBytes:collapsed.stridesA length:3 * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:3 * sizeof(size_m) atIndex:5];
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[2] * x_multiplier, collapsed.shape[1], collapsed.shape[0]);
        } else {
            [commandEncoder setBytes:collapsed.stridesA length:cdims * sizeof(size_m) atIndex:4];
            [commandEncoder setBytes:collapsed.stridesB length:cdims * sizeof(size_m) atIndex:5];
            [commandEncoder setBytes:collapsed.shape length:cdims * sizeof(size_m) atIndex:6];
            [commandEncoder setBytes:&cdims length:sizeof(uint32_t) atIndex:7];

            size_m acc = 1;
            for (int i = 0; i < cdims-2; i++) { acc *= collapsed.shape[i]; }
            _dispatchExecutionSize = MTLSizeMake(collapsed.shape[cdims-1] * x_multiplier, collapsed.shape[cdims-2], acc);
        }

        if (!use_tgr) {
            _threadsPerThreadgroup = threadgroup_for_grid(_dispatchExecutionSize, pipeline.maxTotalThreadsPerThreadgroup);
        }

        [commandEncoder setComputePipelineState:pipeline];
        [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
        return;
    }

    dispatch_type(type, buffer, [&](auto *in_data) {
        using T = std::decay_t<decltype(*in_data)>;
        int32_t* out_data = (int32_t*)output.buffer;
        size_t total_out = output.total_size;
        
        for (size_t gid = 0; gid < total_out; gid++) {
            size_t AxisOffset = 0;
            size_t remaining = gid;
            for (size_t i = 0; i < cdims; i++) {
                AxisOffset += (remaining / collapsed.stridesA[i]) * collapsed.stridesB[i];
                remaining %= collapsed.stridesA[i];
            }
            T current_min = dtype_max<T>();
            int32_t current_argmin = 0;
            for (size_t i = 0; i < noOfOpp; i++) {
                T val = in_data[AxisOffset + i * reduce_axis_stride];
                if (val < current_min) {
                    current_min = val;
                    current_argmin = (int32_t)i;
                }
            }
            out_data[gid] = current_argmin;
        }
    });
}
