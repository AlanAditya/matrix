//
// Created by Aditya Dudeja on 06/06/26.
//

#ifndef WORLDOF3D_MATRIX_H
#define WORLDOF3D_MATRIX_H

#import <iostream>
@import Utils;
@import GPUManager;
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <arm_fp16.h>
#include <arm_bf16.h>
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>
#include <iomanip>
#include <sstream>
#include <type_traits>
#include <vector>
#include <concepts>
#include <functional>
#include "complex.h"
#if TARGET_OS_IPHONE
#import <UIKit/UIKit.h>
#endif

using R = AxisRange;
using r = Range;
enum class dtype: uint8_t {
    Float = 0,
    Float16 = 1,
    UInt8 = 2,
    Int32 = 3,
    Int16 = 4,
    UInt32 = 5,
    UInt16 = 6,
    // The codes are baked into the Metal kernel names (e.g. "CopyInplaceGPU_<dst>_<src>_<dims>") and
    // index the GPU pipeline tables: append new types, never renumber.
    Bool = 7,
    Int8 = 8,
    Complex64 = 9,
    BFloat16 = 10,
    Int64 = 11,
    UInt64 = 12
};
constexpr int kNumDtypes = 13;
static_assert(kNumDtypes == GPUManager::kGPUDtypeSlots, "GPU pipeline tables need one slot per dtype");

template <dtype code> struct type_from_dtype;

template <> struct type_from_dtype<dtype::Float> {
    using type = float;
};
template <> struct type_from_dtype<dtype::Float16> {
    using type = float16_t;
};
template <> struct type_from_dtype<dtype::UInt8> {
    using type = uint8_t;
};
template <> struct type_from_dtype<dtype::Int32> {
    using type = int;
};
template <> struct type_from_dtype<dtype::Int16> {
    using type = int16_t;
};
template <> struct type_from_dtype<dtype::UInt32> {
    using type = uint32_t;
};
template <> struct type_from_dtype<dtype::UInt16> {
    using type = uint16_t;
};
template <> struct type_from_dtype<dtype::Bool> {
    using type = bool;
};
template <> struct type_from_dtype<dtype::Int8> {
    using type = int8_t;
};
template <> struct type_from_dtype<dtype::Complex64> {
    using type = complex64;
};
template <> struct type_from_dtype<dtype::BFloat16> {
    using type = bfloat16_t;
};
template <> struct type_from_dtype<dtype::Int64> {
    using type = int64_t;
};
template <> struct type_from_dtype<dtype::UInt64> {
    using type = uint64_t;
};

template <typename T> dtype dtype_from_type();

template <> constexpr inline dtype dtype_from_type<float>() {
    return dtype::Float;
}
template <> constexpr inline dtype dtype_from_type<float16_t>() {
    return dtype::Float16;
}
template <> constexpr inline dtype dtype_from_type<uint8_t>() {
    return dtype::UInt8;
}
template <> constexpr inline dtype dtype_from_type<int>() {
    return dtype::Int32;
}
template <> constexpr inline dtype dtype_from_type<int16_t>() {
    return dtype::Int16;
}
template <> constexpr inline dtype dtype_from_type<uint32_t>() {
    return dtype::UInt32;
}
template <> constexpr inline dtype dtype_from_type<uint16_t>() {
    return dtype::UInt16;
}
template <> constexpr inline dtype dtype_from_type<bool>() {
    return dtype::Bool;
}
template <> constexpr inline dtype dtype_from_type<int8_t>() {
    return dtype::Int8;
}
template <> constexpr inline dtype dtype_from_type<complex64>() {
    return dtype::Complex64;
}
template <> constexpr inline dtype dtype_from_type<bfloat16_t>() {
    return dtype::BFloat16;
}
template <> constexpr inline dtype dtype_from_type<int64_t>() {
    return dtype::Int64;
}
template <> constexpr inline dtype dtype_from_type<uint64_t>() {
    return dtype::UInt64;
}

constexpr size_t dtype_size(dtype d) {
    static constexpr size_t sizes[] = {
        sizeof(float),     // 0: Float
        sizeof(float16_t), // 1: Float16
        sizeof(uint8_t),   // 2: UInt8
        sizeof(int32_t),   // 3: Int32
        sizeof(int16_t),   // 4: Int16
        sizeof(uint32_t),  // 5: UInt32
        sizeof(uint16_t),  // 6: UInt16
        sizeof(bool),      // 7: Bool
        sizeof(int8_t),    // 8: Int8
        sizeof(complex64), // 9: Complex64
        sizeof(bfloat16_t),// 10: BFloat16
        sizeof(int64_t),   // 11: Int64
        sizeof(uint64_t)   // 12: UInt64
    };
    static_assert(sizeof(sizes) / sizeof(sizes[0]) == kNumDtypes);
    return sizes[static_cast<size_t>(d)];
}

constexpr bool is_complex(dtype d) { return d == dtype::Complex64; }
constexpr bool is_floating(dtype d) { return d == dtype::Float || d == dtype::Float16 || d == dtype::BFloat16; }
constexpr bool is_integral(dtype d) { return !is_floating(d) && !is_complex(d) && d != dtype::Bool; }
constexpr bool is_unsigned(dtype d) {
    return d == dtype::UInt8 || d == dtype::UInt16 || d == dtype::UInt32 || d == dtype::UInt64;
}
//            Float             Float16           UInt8             Int32             Int16             UInt32            UInt16            Bool              Int8              Complex64         BFloat16          Int64             UInt64
constexpr dtype type_rules[kNumDtypes][kNumDtypes] = {
/*Float    */ { dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Complex64, dtype::Float,     dtype::Float,     dtype::Float },
/*Float16  */ { dtype::Float,     dtype::Float16,   dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float16,   dtype::Float,     dtype::Complex64, dtype::Float,     dtype::Float,     dtype::Float },
/*UInt8    */ { dtype::Float,     dtype::Float,     dtype::UInt8,     dtype::Int32,     dtype::Int16,     dtype::UInt32,    dtype::UInt16,    dtype::UInt8,     dtype::Int16,     dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::UInt64 },
/*Int32    */ { dtype::Float,     dtype::Float,     dtype::Int32,     dtype::Int32,     dtype::Int32,     dtype::Int32,     dtype::Int32,     dtype::Int32,     dtype::Int32,     dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::Float },
/*Int16    */ { dtype::Float,     dtype::Float,     dtype::Int16,     dtype::Int32,     dtype::Int16,     dtype::Int32,     dtype::Int32,     dtype::Int16,     dtype::Int16,     dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::Float },
/*UInt32   */ { dtype::Float,     dtype::Float,     dtype::UInt32,    dtype::Int32,     dtype::Int32,     dtype::UInt32,    dtype::UInt32,    dtype::UInt32,    dtype::Int32,     dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::UInt64 },
/*UInt16   */ { dtype::Float,     dtype::Float,     dtype::UInt16,    dtype::Int32,     dtype::Int32,     dtype::UInt32,    dtype::UInt16,    dtype::UInt16,    dtype::Int32,     dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::UInt64 },
/*Bool     */ { dtype::Float,     dtype::Float16,   dtype::UInt8,     dtype::Int32,     dtype::Int16,     dtype::UInt32,    dtype::UInt16,    dtype::Bool,      dtype::Int8,      dtype::Complex64, dtype::BFloat16,  dtype::Int64,     dtype::UInt64 },
/*Int8     */ { dtype::Float,     dtype::Float,     dtype::Int16,     dtype::Int32,     dtype::Int16,     dtype::Int32,     dtype::Int32,     dtype::Int8,      dtype::Int8,      dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::Float },
/*Complex64*/ { dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64, dtype::Complex64 },
/*BFloat16 */ { dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::Float,     dtype::BFloat16,  dtype::Float,     dtype::Complex64, dtype::BFloat16,  dtype::Float,     dtype::Float },
/*Int64    */ { dtype::Float,     dtype::Float,     dtype::Int64,     dtype::Int64,     dtype::Int64,     dtype::Int64,     dtype::Int64,     dtype::Int64,     dtype::Int64,     dtype::Complex64, dtype::Float,     dtype::Int64,     dtype::Float },
/*UInt64   */ { dtype::Float,     dtype::Float,     dtype::UInt64,    dtype::Float,     dtype::Float,     dtype::UInt64,    dtype::UInt64,    dtype::UInt64,    dtype::Float,     dtype::Complex64, dtype::Float,     dtype::Float,     dtype::UInt64 },
};

dtype promote_types(dtype a, dtype b);

struct SharedArrayDescriptor {
    std::atomic<uint32_t> refCount;
    inline size_m* shape() {
        return reinterpret_cast<size_m *>(this + 1);
    }
    inline size_m* strides(int dims) {
        return shape() + dims;
    }
    inline SharedArrayDescriptor* retain() {
        refCount.fetch_add(1, std::memory_order_relaxed);
        return this;
    }
    static SharedArrayDescriptor *create(uint32_t dims) {
        size_t total_bytes =
        sizeof(SharedArrayDescriptor) + (dims * 2 * sizeof(size_m));
        void *mem = ::operator new(total_bytes);
        SharedArrayDescriptor *shared = new (mem) SharedArrayDescriptor();
        shared->refCount.store(1, std::memory_order_relaxed);
        return shared;
    }
    void release();
};

//struct BroadcastDescriptor {
//  inline size_m *shape();
//  inline size_m *strides(int dims);
//
//  static BroadcastDescriptor *create(int dims) {
//    size_t bytes = sizeof(BroadcastDescriptor) + 2 * dims * sizeof(size_m);
//    void *mem = ::operator new(bytes);
//    return new (mem) BroadcastDescriptor();
//  }
//
//  static void destroy(BroadcastDescriptor *p) {
//    p->~BroadcastDescriptor();
//    ::operator delete(p);
//  }
//};

struct alignas(size_m) BroadcastDescriptor {
    inline size_m *shape();
    inline size_m *strides(int dims);
    static BroadcastDescriptor *create(int dims) {
        size_t bytes = sizeof(BroadcastDescriptor) + 2 * dims * sizeof(size_m);
        void *mem = ::operator new(bytes, std::align_val_t{alignof(BroadcastDescriptor)});
        return new (mem) BroadcastDescriptor();
    }
    
    static void destroy(BroadcastDescriptor *p) {
        p->~BroadcastDescriptor();
        ::operator delete(p, std::align_val_t{alignof(BroadcastDescriptor)});
    }
};

static constexpr int SBO_MAX_DIMS = 3;
union array_descriptor {
    size_m inline_buffer[SBO_MAX_DIMS * 2]; // For dims <= 3
    SharedArrayDescriptor *shared_arr_desc; // For dims > 3
    void retain(int dims) {
        if (dims > SBO_MAX_DIMS)
            shared_arr_desc->retain();
    }

    void release(int dims) {
        if (dims > SBO_MAX_DIMS)
            shared_arr_desc->release();
    }
};

void broadcast_shapes(const array_descriptor &arr_desc1, const array_descriptor &arr_desc2, array_descriptor &out_shape, BroadcastDescriptor *new_desc1, BroadcastDescriptor *new_desc2, int dim1, int dim2);
void broadcast_shapes_matmul(const array_descriptor &arr_desc1,
                             const array_descriptor &arr_desc2,
                             array_descriptor &out_shape,
                             BroadcastDescriptor *new_desc1,
                             BroadcastDescriptor *new_desc2, int dim1, int dim2);
// static_cast between element types. Clang won't cast __fp16 <-> __bf16 directly, so that pair goes
// through float. complex64 as in numpy / MLX astype (and Copy.metal's copy_cast): a real value becomes
// (v, 0); complex to real keeps the real part, and to bool tests both parts.
template <typename Dst, typename Src>
inline Dst dtype_cast(Src v) {
    constexpr bool half_pair = (std::is_same_v<Src, float16_t> && std::is_same_v<Dst, bfloat16_t>) ||
                               (std::is_same_v<Src, bfloat16_t> && std::is_same_v<Dst, float16_t>);
    if constexpr (std::is_same_v<Src, complex64>) {
        if constexpr (std::is_same_v<Dst, complex64>) return v;
        else if constexpr (std::is_same_v<Dst, bool>) return v.re() != 0.0f || v.im() != 0.0f;
        else return dtype_cast<Dst>(v.re());
    }
    else if constexpr (std::is_same_v<Dst, complex64>) return complex64(dtype_cast<float>(v));
    else if constexpr (half_pair) return static_cast<Dst>(static_cast<float>(v));
    else return static_cast<Dst>(v);
}

// std::numeric_limits<T>::lowest() / max(). Clang doesn't specialize numeric_limits for __fp16 and
// __bf16, so for those two both return 0; these give their real finite extremes (±65504, ±0x1.fep127).
template <typename T>
inline T dtype_lowest() {
    if constexpr (std::is_same_v<T, float16_t>) return static_cast<T>(-65504.0f);
    else if constexpr (std::is_same_v<T, bfloat16_t>) return static_cast<T>(-0x1.fep127f);
    else return std::numeric_limits<T>::lowest();
}
template <typename T>
inline T dtype_max() {
    if constexpr (std::is_same_v<T, float16_t>) return static_cast<T>(65504.0f);
    else if constexpr (std::is_same_v<T, bfloat16_t>) return static_cast<T>(0x1.fep127f);
    else return std::numeric_limits<T>::max();
}

template <typename Func>
inline void dispatch_type(dtype type, void *buffer, Func &&function_to_run) {
    if (!buffer)
        return;
    
    switch (type) {
        case dtype::Float:
            function_to_run(static_cast<float *>(buffer));
            break;
        case dtype::Float16:
            function_to_run(static_cast<float16_t *>(buffer));
            break;
        case dtype::Int32:
            function_to_run(static_cast<int32_t *>(buffer));
            break;
        case dtype::UInt32:
            function_to_run(static_cast<uint32_t *>(buffer));
            break;
        case dtype::UInt8:
            function_to_run(static_cast<uint8_t *>(buffer));
            break;
        case dtype::Int16:
            function_to_run(static_cast<int16_t *>(buffer));
            break;
        case dtype::UInt16:
            function_to_run(static_cast<uint16_t *>(buffer));
            break;
        case dtype::Bool:
            function_to_run(static_cast<bool *>(buffer));
            break;
        case dtype::Int8:
            function_to_run(static_cast<int8_t *>(buffer));
            break;
        case dtype::BFloat16:
            function_to_run(static_cast<bfloat16_t *>(buffer));
            break;
        case dtype::Int64:
            function_to_run(static_cast<int64_t *>(buffer));
            break;
        case dtype::UInt64:
            function_to_run(static_cast<uint64_t *>(buffer));
            break;
        // Complex64 stays out on purpose: every lambda passed here is compiled for each case, and most
        // of them (comparisons, casts to float, min/max) have no complex meaning. Ops that work on
        // complex dispatch through dispatch_any_type, so any other op gets this error instead of a wrong answer.
        case dtype::Complex64:
            throw std::runtime_error("Complex64 is not supported by this op");
        default:
            throw std::runtime_error("Unsupported dtype during dispatch");
    }
}

// dispatch_type for ops that only ever see Float or Float16: they promote their input with
// promote_types(type, Float16) first (sin, cos, tan, tanh, exp, log, sqrt). The lambda is compiled
// for those two types only, instead of once per dtype.
template <typename Func>
inline void dispatch_float_type(dtype type, void *buffer, Func &&function_to_run) {
    if (!buffer)
        return;

    switch (type) {
        case dtype::Float:
            function_to_run(static_cast<float *>(buffer));
            break;
        case dtype::Float16:
            function_to_run(static_cast<float16_t *>(buffer));
            break;
        default:
            throw std::runtime_error("dispatch_float_type: expected a Float or Float16 matrix");
    }
}

// dispatch_type plus Complex64, for ops where complex math is meaningful (arithmetic, cross, casts).
template <typename Func>
inline void dispatch_any_type(dtype type, void *buffer, Func &&function_to_run) {
    if (type != dtype::Complex64) return dispatch_type(type, buffer, function_to_run);
    if (buffer) function_to_run(static_cast<complex64 *>(buffer));
}

// dispatch_type for ops that only move elements and never look at their value (pad, take, scatter
// SET): the lambda gets an unsigned integer pointer of the element's size, so it's compiled 4 times
// instead of once per dtype, and every dtype (Complex64 too) moves bit for bit. These pointers read
// and write buffers that hold floats, bools, complex64, ..., so the 2/4/8-byte carriers are may_alias
// structs (uint8_t already may alias anything): on a typedef the attribute is lost as soon as a
// template deduces the type, and the accesses go back to plain integer type-based aliasing.
using dtype_bits8 = uint8_t;
struct __attribute__((may_alias)) dtype_bits16 { uint16_t v; };
struct __attribute__((may_alias)) dtype_bits32 { uint32_t v; };
struct __attribute__((may_alias)) dtype_bits64 { uint64_t v; };

template <typename Func>
inline void dispatch_size(dtype type, void *buffer, Func &&function_to_run) {
    if (!buffer)
        return;

    switch (dtype_size(type)) {
        case 1:
            function_to_run(static_cast<dtype_bits8 *>(buffer));
            break;
        case 2:
            function_to_run(static_cast<dtype_bits16 *>(buffer));
            break;
        case 4:
            function_to_run(static_cast<dtype_bits32 *>(buffer));
            break;
        case 8:
            function_to_run(static_cast<dtype_bits64 *>(buffer));
            break;
        default:
            throw std::runtime_error("dispatch_size: unsupported element size");
    }
}

// dispatch_type for index arrays (take, scatter): the 8 integer dtypes, read as their own type (as
// MLX does). Not by size: the same bits are a different index signed or unsigned (0xC8 is 200 as
// UInt8, -56 as Int8).
template <typename Func>
inline void dispatch_int_type(dtype type, void *buffer, Func &&function_to_run) {
    if (!buffer)
        return;

    switch (type) {
        case dtype::UInt8:  function_to_run(static_cast<uint8_t *>(buffer)); break;
        case dtype::UInt16: function_to_run(static_cast<uint16_t *>(buffer)); break;
        case dtype::UInt32: function_to_run(static_cast<uint32_t *>(buffer)); break;
        case dtype::UInt64: function_to_run(static_cast<uint64_t *>(buffer)); break;
        case dtype::Int8:   function_to_run(static_cast<int8_t *>(buffer)); break;
        case dtype::Int16:  function_to_run(static_cast<int16_t *>(buffer)); break;
        case dtype::Int32:  function_to_run(static_cast<int32_t *>(buffer)); break;
        case dtype::Int64:  function_to_run(static_cast<int64_t *>(buffer)); break;
        default:
            throw std::runtime_error("dispatch_int_type: expected an integer dtype");
    }
}

// Detect if a type is an initializer_list
template <typename T> struct is_init_list : std::false_type {};
template <typename T>
struct is_init_list<std::initializer_list<T>> : std::true_type {};

// Count the depth of the nested initializer lists (Compile-time)
template <typename T> struct init_list_depth {
    static constexpr int value = 0;
};
template <typename T> struct init_list_depth<std::initializer_list<T>> {
    static constexpr int value = 1 + init_list_depth<T>::value;
};

// Find the lowest-level base type (e.g., float, int) (Compile-time)
template <typename T> struct init_list_base {
    using type = T;
};
template <typename T> struct init_list_base<std::initializer_list<T>> {
    using type = typename init_list_base<T>::type;
};

#include <atomic>

inline std::atomic<uint64_t> global_epoch{1};

class Primitive;
class StackPrimitive;
struct ScalarArg;
struct GpuFunc;
struct data {
    void *buffer = nullptr;
    id<MTLBuffer> metalBuffer = nil;
    std::atomic<uint32_t> *refCount = nil;
    data(){}
    static data allocate(size_t num_elements, dtype type) {
        data d;
        d.buffer = new uint8_t[num_elements * dtype_size(type)];
        d.metalBuffer = [GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:d.buffer length:num_elements * dtype_size(type) options:MTLResourceStorageModeShared deallocator:^(void *_Nonnull pointer, NSUInteger length){
        }];
        d.refCount = new std::atomic<uint32_t>(1);
        return d;
    }
    static data just_allocate(size_t num_elements, dtype type) {
        data d;
        d.buffer = new uint8_t[num_elements * dtype_size(type)];
        return d;
    }
    data(const data& other) {
        buffer = other.buffer;
        
    }
    ~data() {
        if (refCount) {
            // if has refcount meaning it is a realised node and realised nodes must have a buffer
            if (refCount->fetch_sub(1) == 1) {
                delete [] (uint8_t*)buffer;
            }
        } else {
            // if it doesnt have a refcount meaning its either a unrealised node or a leaf node without refcount
            // NON_OWNERSHIP Flag support is done by matrix
            if (buffer) {
                delete [] (uint8_t*)buffer;
            }
        }
    }
};
template <typename T> inline dtype scalar_operand_type(T scalar, dtype m);

class matrix {
public:
    array_descriptor array_desc;
    
    void *buffer = nullptr;
    size_t total_size;
    id<MTLBuffer> metalBuffer = nil;
    std::atomic<uint32_t> *refCount = nil;
    Primitive *tape = nullptr;
    
    uint32_t dims = 0;
    uint8_t flags = 0;
    dtype type;
    
    template <typename Type>
    matrix(std::initializer_list<Type> list) {
        total_size = list.size();
        shape()[0] = (size_m)list.size();
        buffer = new Type[total_size];
        memcpy(buffer, list.begin(), sizeof(Type) * list.size());
        strides()[0] = 1;
        type = dtype_from_type<Type>();
        dims = 1;
        if (total_size > 10) {
            buildMetalBuffer();
        }
    }
    
    template <typename Type>
    static matrix of(std::initializer_list<Type> list) {
        matrix output(1, dtype_from_type<Type>());
        output.total_size = list.size();
        output.shape()[0] = (size_m)list.size();
        output.buffer = new Type[output.total_size];
        memcpy(output.buffer, list.begin(), sizeof(Type) * list.size());
        output.strides()[0] = 1;
        if (output.total_size > 10) {
            output.buildMetalBuffer();
        }
        return output;
    }
    
    template <typename Type>
    static matrix of(std::initializer_list<std::initializer_list<Type>> list) {
        matrix output(2, dtype_from_type<Type>());
        output.setup_from_list<2, Type>(list);
        if (output.total_size > 10) {
            output.buildMetalBuffer();
        }
        return output;
    }
    
    inline simd_float4x4& SIMD_MAT(int i) {
        eval();
        if (i >= shape()[0]) {
            throw std::invalid_argument(
                std::format("matrix: Index {} out of bounds for the axis shape {}", i, shape()[0])
            );
        }
        return *(simd_float4x4*)((uint8_t*)buffer + i * sizeof(simd_float4x4));
    }
    
    matrix(uint32_t rank, size_t total_size_inp, dtype type_inp);
    
    // Default constructor for empty declarations
    matrix() : matrix((uint32_t)1, (size_t)0, dtype::Float) {}

    matrix(uint32_t rank, dtype type_inp);
    
    // MARK: // --- Unified Initialization Logic ---
    template <int Dims, typename BaseType, typename NestedList>
    void setup_from_list(const NestedList &list) {
        this->dims = Dims;
        
        type = dtype_from_type<BaseType>();
        
        // 2. Trigger SBO logic if dimensions exceed threshold
        if (this->dims > SBO_MAX_DIMS) {
            array_desc.shared_arr_desc = SharedArrayDescriptor::create(this->dims);
        }
        
        // 3. Extract the shape dynamically
        extract_shape(this->shape(), list, 0);
        
        // 4. Calculate strides and total size
        this->total_size = 1;
        for (int i = 0; i < this->dims; ++i) {
            this->total_size *= this->shape()[i];
        }
        
        size_m current_stride = 1;
        for (int i = this->dims - 1; i >= 0; --i) {
            this->strides()[i] = current_stride;
            current_stride *= this->shape()[i];
        }
        
        // 5. Allocate raw memory
        this->buffer = new uint8_t[this->total_size * sizeof(BaseType)];
        
        // 6. Flatten and copy data
        BaseType *raw_ptr = static_cast<BaseType *>(this->buffer);
        size_m offset = 0;
        copy_data(raw_ptr, list, offset);
    }

    // --- Recursive Helpers (from previous step) ---
    template <typename ListType>
    void extract_shape(size_m *shape_arr,
                               const std::initializer_list<ListType> &list,
                               int current_dim) {
        shape_arr[current_dim] = static_cast<size_m>(list.size());
        if constexpr (is_init_list<ListType>::value) {
            if (list.size() > 0) {
                extract_shape(shape_arr, *list.begin(), current_dim + 1);
            }
        }
    }

    template <typename ListType, typename BaseType>
    void copy_data(BaseType *dest,
                           const std::initializer_list<ListType> &list,
                           size_m &offset) {
        if constexpr (is_init_list<ListType>::value) {
            for (const auto &sub_list : list) {
                copy_data(dest, sub_list, offset);
            }
        } else {
            for (const auto &item : list) {
                dest[offset++] = item;
            }
        }
    }
    
    template <typename Type>
    matrix(std::initializer_list<std::initializer_list<Type>> list) {
        setup_from_list<2, Type>(list);
    }
    template <typename Type>
    matrix(
           std::initializer_list<std::initializer_list<std::initializer_list<Type>>>
           list) {
        setup_from_list<3, Type>(list);
    }
    template <typename Type>
    matrix(std::initializer_list<std::initializer_list<
           std::initializer_list<std::initializer_list<Type>>>>
           list) {
        setup_from_list<4, Type>(list);
    }
    
    
    template <typename T>
    static matrix scalar(T val, dtype type = dtype_from_type<T>()) {
        if constexpr (std::is_same_v<T, complex64>) {
            if (type != dtype::Complex64)
                throw std::invalid_argument("matrix::scalar: a complex64 value needs dtype::Complex64");
        }
        matrix s(0, type);
        s.total_size = 1;
        s.flags = 0;
        s.buffer = new uint8_t[dtype_size(type)];

        dispatch_any_type(type, s.buffer, [&](auto* typed_buffer) {
            using BufT = std::decay_t<decltype(*typed_buffer)>;
            *typed_buffer = dtype_cast<BufT>(val);
        });
        s.begin_refcount();
        return s;
    }
    
    inline size_m* shape() {
        return dims <= SBO_MAX_DIMS ? array_desc.inline_buffer : array_desc.shared_arr_desc->shape();
    }
    inline size_m* strides() {
        return dims <= SBO_MAX_DIMS ? array_desc.inline_buffer + SBO_MAX_DIMS : array_desc.shared_arr_desc->strides(dims);
    }

    inline const size_m* shape() const {
        return dims <= SBO_MAX_DIMS ? array_desc.inline_buffer : array_desc.shared_arr_desc->shape();
    }

    inline const size_m* strides() const {
        return dims <= SBO_MAX_DIMS ? array_desc.inline_buffer + SBO_MAX_DIMS : array_desc.shared_arr_desc->strides(dims);
    }

    inline void buildMetalBuffer() {
        metalBuffer = [GlobalGPUManager.metalDevice newBufferWithBytesNoCopy:buffer length:effectiveBufferSize() * dtype_size(type) options:MTLResourceStorageModeShared deallocator:^(void *_Nonnull pointer, NSUInteger length){
        }];
    }
    inline void detach_shape() {
        if (dims > SBO_MAX_DIMS) {
            auto old_desc = array_desc.shared_arr_desc;
            if (old_desc->refCount.load(std::memory_order_acquire) == 1)
                return; // already exclusive
            array_desc.shared_arr_desc = SharedArrayDescriptor::create(dims);
            memcpy(shape(), old_desc->shape(), dims * sizeof(size_m));
            memcpy(strides(), old_desc->strides(dims), dims * sizeof(size_m));
            
            old_desc->release();
        }
    }
    void shareBuffer(matrix &mat) const;
    
    void calcStrides();
    
    size_t accumul(uint32_t start, uint32_t end) const;
    size_t effectiveBufferSize() const;
    
    static matrix withShape(std::initializer_list<size_m> shape, dtype type) {
        matrix output(shape.size(), type);
        memcpy(output.shape(), shape.begin(), output.dims * sizeof(size_m));
        output.calcStrides();
        output.total_size = output.accumul(0, output.dims);
        output.buffer = new uint8_t[output.total_size * dtype_size(type)];
        if (output.total_size > 10) {
            output.buildMetalBuffer();
        }
        return output;
    }
    
    void print() const;
    __attribute__((used)) void printShape(bool verbose = true) const {
        if (verbose == true) { std::cout << "Shape is [ "; }
        const size_m* shape_ptr = shape();
        for (int i=0; i<dims; i++) {
            std::cout << shape_ptr[i] << ", ";
        }
        if (verbose == true) { std::cout << "]\n"; }
        
    }
    
    __attribute__((used)) void printStrides(bool verbose = true) const {
        if (verbose == true) { std::cout << "Strides are [ "; }
        const size_m* stride_ptr = strides();
        for (int i=0; i<dims; i++) {
            std::cout << stride_ptr[i] << ", ";
        }
        if (verbose == true) { std::cout << "]\n"; }
        
    }
    
    friend void setBufferOrBytes(id<MTLComputeCommandEncoder> commandEncoder, const matrix &tensor, NSUInteger index);
    
    // Lazy generators: no data/GPU work happens here. Each attaches a GeneratorPrimitive
    // (defined in primitives.cpp, not visible from this header) as its tape, so the buffer
    // is only allocated and filled on the first .eval()/.eval_cpu()/.eval_metal(). Defined
    // out-of-line in Matrix.mm, the file that includes primitives.cpp.
    static matrix zeros(std::initializer_list<size_m> shapeI, dtype type = dtype::Float);
    static matrix zeros(const std::vector<size_m>& shapeI, dtype type = dtype::Float);

    // Lazy, half-open range. Integer output casts start/step before generating, like MLX.
    static matrix arange(double start, double stop, double step = 1, dtype type = dtype::Float);
    static matrix arange(double stop, dtype type = dtype::Float) { return arange(0, stop, 1, type); }
    static matrix full(const std::vector<size_m>& shape, const matrix& value, dtype type = dtype::Float);
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix full(const std::vector<size_m>& shape, T value, dtype type = dtype::Float) {
        return full(shape, matrix::scalar(value, type), type);
    }

    static matrix ones(std::initializer_list<size_m> shapeI, dtype type = dtype::Float);

    static matrix gaussian(std::initializer_list<size_m> shapeI, float std_dev = 1.0f, bool normalize = true, dtype type = dtype::Float);

    // Classic improved-Perlin (Ken Perlin, 2002): every axis of shapeI (up to 3) is a real
    // spatial axis of one coherent noise field, so cells correlate along every axis the same
    // way - not a 1D noise field reshaped into more dimensions. `scale` is how many lattice
    // cells span each axis; `octaves`/`persistence`/`lacunarity` layer in fractal (fBm) detail.
    // Always Float output (like gaussian()) - there's only an f32 GPU kernel, so a type
    // parameter here would let eval_metal() write raw float bits into a differently-typed buffer.
    static matrix perlin(std::initializer_list<size_m> shapeI, float scale = 5.0f, int octaves = 1, float persistence = 0.5f, float lacunarity = 2.0f);
    // Same noise, but any parameter can be a tracked 1-element matrix instead of a constant
    // (see ScalarArg below): e.g. perlin({512,512}, scale_slider, 4, 0.5f, 2.0f). Tracked
    // parameters become inputs of the generator node, so bumping their version re-runs the
    // noise on the next pass. Float parameters need a Float matrix, `octaves` an Int32 one.
    static matrix perlin(std::initializer_list<size_m> shapeI, const ScalarArg& scale, const ScalarArg& octaves, const ScalarArg& persistence, const ScalarArg& lacunarity);

    static matrix randint(int low, int high, std::initializer_list<size_m> shapeI, dtype type = dtype::Int32);

    // LEGACY: PCG-based backend, for benchmarking against randint() (Threefry). Phase out next iteration.
    static matrix randint_legacy(int low, int high, std::initializer_list<size_m> shapeI, dtype type = dtype::Int32) {
        matrix output((uint32_t)shapeI.size(), type);
        memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
        output.calcStrides();
        output.total_size = output.accumul(0, output.dims);
        output.buffer = new uint8_t[output.total_size * dtype_size(type)];

        uint32_t seed = (uint32_t)std::rand();

        if (output.total_size > 10) {
            output.buildMetalBuffer();
            id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
            id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getNewCommandEncoder();
            int typeCode = (int)type;
            uint size = output.total_size;
            if (!GlobalGPUManager.RandintInit_Legacy[typeCode]) {
                GlobalGPUManager.initRandint_Legacy(typeCode);
            }
            [commandEncoder setComputePipelineState:GlobalGPUManager.RandintComputeState_Legacy[typeCode]];
            setBufferOrBytes(commandEncoder, output, 0);
            [commandEncoder setBytes:&size length:sizeof(uint) atIndex:1];
            [commandEncoder setBytes:&seed length:sizeof(uint) atIndex:2];

            int l = low; int h = high;
            [commandEncoder setBytes:&l length:sizeof(int) atIndex:3];
            [commandEncoder setBytes:&h length:sizeof(int) atIndex:4];

            auto _dispatchExecutionSize = MTLSizeMake(size, 1, 1);
            auto _threadsPerThreadgroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
            [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
            GlobalGPUManager.endCommandEncoding();
            GlobalGPUManager.commitCommandBuffer();
            [commandBuffer waitUntilCompleted];
            GlobalGPUManager.setCommandBuffer(nil);
        } else {
            dispatch_type(type, output.buffer, [&](auto* data) {
                for (size_t i = 0; i < output.total_size; i++) {
                    data[i] = low + (std::rand() % (high - low));
                }
            });
        }
        return output;
    }

    static matrix rand(std::initializer_list<size_m> shapeI, dtype type = dtype::Float);

    // LEGACY: PCG-based backend, for benchmarking against rand() (Threefry). Phase out next iteration.
    static matrix rand_legacy(std::initializer_list<size_m> shapeI, dtype type = dtype::Float) {
        matrix output((uint32_t)shapeI.size(), type);
        memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
        output.calcStrides();
        output.total_size = output.accumul(0, output.dims);
        output.buffer = new uint8_t[output.total_size * dtype_size(type)];

        uint32_t seed = (uint32_t)std::rand();

        if (output.total_size > 10) {
            output.buildMetalBuffer();
            id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
            id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getNewCommandEncoder();
            int typeCode = (int)type;
            uint size = output.total_size;
            if (!GlobalGPUManager.RandInit_Legacy[typeCode]) {
                GlobalGPUManager.initRand_Legacy(typeCode);
            }
            [commandEncoder setComputePipelineState:GlobalGPUManager.RandComputeState_Legacy[typeCode]];
            setBufferOrBytes(commandEncoder, output, 0);
            [commandEncoder setBytes:&size length:sizeof(uint) atIndex:1];
            [commandEncoder setBytes:&seed length:sizeof(uint) atIndex:2];

            auto _dispatchExecutionSize = MTLSizeMake(size, 1, 1);
            auto _threadsPerThreadgroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
            [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
            GlobalGPUManager.endCommandEncoding();
            GlobalGPUManager.commitCommandBuffer();
            [commandBuffer waitUntilCompleted];
            GlobalGPUManager.setCommandBuffer(nil);
        } else {
            dispatch_type(type, output.buffer, [&](auto* data) {
                for (size_t i = 0; i < output.total_size; i++) {
                    data[i] = (float)std::rand() / RAND_MAX;
                }
            });
        }
        return output;
    }

    static matrix randn(std::initializer_list<size_m> shapeI, dtype type = dtype::Float);

    // LEGACY: PCG-based backend, for benchmarking against randn() (Threefry). Phase out next iteration.
    static matrix randn_legacy(std::initializer_list<size_m> shapeI, dtype type = dtype::Float) {
        matrix output((uint32_t)shapeI.size(), type);
        memcpy(output.shape(), shapeI.begin(), output.dims * sizeof(size_m));
        output.calcStrides();
        output.total_size = output.accumul(0, output.dims);
        output.buffer = new uint8_t[output.total_size * dtype_size(type)];

        uint32_t seed = (uint32_t)std::rand();

        if (output.total_size > 10) {
            output.buildMetalBuffer();
            id<MTLCommandBuffer> commandBuffer = GlobalGPUManager.getCommandBuffer();
            id<MTLComputeCommandEncoder> commandEncoder = GlobalGPUManager.getNewCommandEncoder();
            int typeCode = (int)type;
            uint size = output.total_size;
            if (!GlobalGPUManager.RandnInit_Legacy[typeCode]) {
                GlobalGPUManager.initRandn_Legacy(typeCode);
            }
            [commandEncoder setComputePipelineState:GlobalGPUManager.RandnComputeState_Legacy[typeCode]];
            setBufferOrBytes(commandEncoder, output, 0);
            [commandEncoder setBytes:&size length:sizeof(uint) atIndex:1];
            [commandEncoder setBytes:&seed length:sizeof(uint) atIndex:2];

            auto _dispatchExecutionSize = MTLSizeMake(size, 1, 1);
            auto _threadsPerThreadgroup = MTLSizeMake((size < 256 ? size : 256), 1, 1);
            [commandEncoder dispatchThreads:_dispatchExecutionSize threadsPerThreadgroup:_threadsPerThreadgroup];
            GlobalGPUManager.endCommandEncoding();
            GlobalGPUManager.commitCommandBuffer();
            [commandBuffer waitUntilCompleted];
            GlobalGPUManager.setCommandBuffer(nil);
        } else {
            dispatch_type(type, output.buffer, [&](auto* data) {
                for (size_t i = 0; i < output.total_size; i += 2) {
                    float u1 = (float)std::rand() / RAND_MAX;
                    float u2 = (float)std::rand() / RAND_MAX;
                    float z0 = std::sqrt(-2.0f * std::log(u1 + 1e-7f)) * std::cos(2.0f * (float)M_PI * u2);
                    data[i] = z0;
                    if (i + 1 < output.total_size) {
                        float z1 = std::sqrt(-2.0f * std::log(u1 + 1e-7f)) * std::sin(2.0f * (float)M_PI * u2);
                        data[i+1] = z1;
                    }
                }
            });
        }
        return output;
    }

    
    static matrix eye(uint m, uint n, int k, dtype type = dtype::Float);
    static matrix eye(uint m, dtype type = dtype::Float);
    
    static matrix leaf(std::initializer_list<size_m> shape, dtype type = dtype::Float);
    static matrix leaf(const std::vector<size_m>& shape, dtype type = dtype::Float);
    void make_leaf();
    // A 1-element leaf holding `value`: the tracked scalar a UI slider (or anything else)
    // writes into in place. After writing, call mark_changed() so the graph re-runs.
    static matrix leaf_scalar(float value, dtype type = dtype::Float);
    // A lazy graph node whose value is computed by host code: for algorithms that aren't graph
    // ops (e.g. RANSAC, which loops on the CPU and dispatches its own Metal work). `fn(out, ins)`
    // fills `out` (already allocated with `shape`/`type`) from the evaluated `inputs`, and re-runs
    // whenever an input's version changes - so its parameters can be leaf_scalar() sliders passed
    // in as inputs. On the Metal path the GPU work queued for the inputs in this pass is finished
    // first, so `fn` can read their memory on the host. The output has no gradient.
    static matrix host_op(const std::vector<size_m>& shape, dtype type,
                          std::function<void(matrix& out, std::vector<matrix>& ins)> fn,
                          const std::vector<matrix>& inputs);
    // A custom Metal kernel (from gpu_func) as a lazy graph node. It's encoded into the pass's
    // own command buffer like any built-in op: no flush, nothing read on the host. Binding
    // layout and limits are on GpuFunc. GPU only: running it on the CPU path throws.
    static matrix host_op(const std::vector<size_m>& shape, dtype type, const GpuFunc& kernel,
                          const std::vector<matrix>& inputs);
    // Tell the graph this node's data changed in place: bumps its version to ++global_epoch
    // (so every consumer's invalidate_pass sees it) and clears `evaluated` (so a generator
    // re-runs its fill). Call it on the thread that owns the graph. Throws if there's no tape.
    void mark_changed();
    
    matrix ones() const;
    matrix zeros() const;

    static matrix stack(const std::vector<matrix>& mats, int axis);

    static void stack(const std::vector<matrix>& mats, matrix& output, int axis = 0, ExecutionDevice exec_device = ExecutionDevice::AUTO);

    // A Complex64 matrix from real and imaginary parts of the same shape (jax.lax.complex). Any real
    // dtype is cast to float on the way in.
    static matrix complex(const matrix& re, const matrix& im);
    static void complex_backend(matrix& output, ExecutionDevice exec_device);
    // Float views of a Complex64 matrix's real / imaginary parts (no copy, like a slice).
    static matrix real(const matrix& z);
    static matrix imag(const matrix& z);
    matrix pad(std::initializer_list<std::pair<size_m, size_m>> padding_range, const matrix& value) const;
    
    // Backend: encodes the padding into padded_mat (already allocated, its tape is its PaddingPrimitive).
    // Only PaddingPrimitive calls it; graph code uses the frontends.
    void pad_backend(std::vector<size_m>& padding_range, matrix& padded_mat, const matrix& value, ExecutionDevice exec_device = ExecutionDevice::AUTO);
    matrix pad(int left, int right, int axis, const matrix& val) const;
    matrix pad(const std::vector<size_m>& padding_range, const matrix& value) const;
    matrix pad_range_normalised(const std::vector<size_m>& padding_range, const size_m* target_shape, const matrix& value) const;
    
    matrix broadcast_toV2(size_m* broadcasted_shape, int broadcasted_dim) const;
    matrix broadcast_toV2(std::initializer_list<size_m> inp_broadcasted_shape) const;
    matrix broadcast_to_impl(const size_m* broadcasted_shape, int broadcasted_dim) const;
    
    // matrix.h
    template <typename... Args> requires (std::convertible_to<Args, size_m> && ...)
    matrix reshape(Args... newShape);
    
    void reshape_eval(matrix& output, array_descriptor reshape_desc, size_t reshape_dims, ExecutionDevice execDev = ExecutionDevice::AUTO);
    matrix reshape(array_descriptor reshape_desc, size_t reshape_dims);
    matrix reshape(const std::vector<size_m>& new_shape) const;   // for a shape built at runtime, any rank
    matrix unsqueeze(int axis) const;
    matrix unsqueeze(uint32_t* axes, uint32_t num_axes) const;
    matrix unsqueeze(const std::vector<int>& axes) const;
    matrix unsqueeze(int insertion_axis, int num) const;
    matrix squeeze(int axis) const;
    matrix squeeze() const;
    
    matrix astype(dtype type, bool make_contig = false) const;
    void astype(matrix output, dtype type, EvalType eval_type = EvalType::EVAL_AUTO, ExecutionDevice execDev = ExecutionDevice::AUTO) const;
    
    static std::pair<matrix, matrix> meshgrid(const matrix& x, const matrix& y, bool sparse = false);
    static std::tuple<matrix, matrix, matrix> meshgrid(const matrix& x, const matrix& y, const matrix& z, bool sparse = false);
    
    static matrix concat(const std::vector<matrix>& mats, int axis=0);
    static void concat(const std::vector<matrix>& mats, matrix& output, int axis, ExecutionDevice exec_device);

    static matrix repeating(std::initializer_list<size_m> shapeI, const matrix &pattern) {

        matrix output(pattern.dims + shapeI.size(), pattern.type);
        
        memcpy(output.shape(), shapeI.begin(), shapeI.size() * sizeof(size_m));
        memcpy(output.shape() + shapeI.size(), pattern.shape(),
               pattern.dims * sizeof(size_m));
        output.calcStrides();
        output.total_size = output.accumul(0, output.dims);
        output.buffer = new uint8_t[output.total_size * dtype_size(pattern.type)];
        PatternFill(output.buffer, pattern.buffer,
                    pattern.total_size * dtype_size(pattern.type),
                    output.accumul(0, shapeI.size()));
        if (output.total_size > 10 || pattern.metalBuffer)
            output.buildMetalBuffer();
        return output;
    }
    
    static matrix repeatingGPU(std::initializer_list<size_m> shapeI,
                               const matrix &pattern) {

        matrix output(pattern.dims + shapeI.size(), pattern.type);
        matrix patternView(pattern.dims + shapeI.size(), pattern.type);
        
        pattern.shareBuffer(patternView);
        memcpy(patternView.shape(), shapeI.begin(), shapeI.size() * sizeof(size_m));
        memcpy(patternView.shape() + shapeI.size(), pattern.shape(),
               pattern.dims * sizeof(size_m));
        memset(patternView.strides(), 0, shapeI.size() * sizeof(size_m));
        memcpy(patternView.strides() + shapeI.size(), pattern.strides(),
               pattern.dims * sizeof(size_m));
        patternView.total_size = patternView.accumul(0, patternView.dims);
        patternView.metalBuffer = pattern.metalBuffer;
        patternView.flags |= NON_CONTIGUOUS_FLAG;
        
        memcpy(output.shape(), patternView.shape(),
               patternView.dims * sizeof(size_m));
        output.calcStrides();
        output.total_size = patternView.total_size;
        output.buffer = new uint8_t[output.total_size * dtype_size(pattern.type)];
        output.buildMetalBuffer();
        
        copyGPUinplace(output, patternView, 0);
        return output;
    }
    
    static matrix fromImage(std::string path_str = std::string("/Users/adityadude/Documents/TUSHU.HEIC"), CFDictionaryRef *meta_out = nullptr) {
#if !TARGET_OS_IPHONE
    CFStringRef path = CFStringCreateWithCString(NULL, path_str.c_str(),
                                                    kCFStringEncodingUTF8);
    CFURLRef url =
    CFURLCreateWithFileSystemPath(NULL, path, kCFURLPOSIXPathStyle, false);
    CGImageSourceRef source = nullptr;
    CGImageRef cgImage = nullptr;
    for (int i = 0; i < 3; i++) {
        if (source) CFRelease(source);   // the failed attempt's
        source = CGImageSourceCreateWithURL(url, NULL);
        if (!source) continue;
        cgImage = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        if (cgImage) {
            break;
        }
    }
    CFRelease(url);
    CFRelease(path);
    if (meta_out && source)
        *meta_out = CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr);
    if (source) CFRelease(source);       // cgImage and the properties hold their own references
#endif

#if TARGET_OS_IPHONE
    UIImage *image = [UIImage imageNamed:@"IMG_1278"];
    // image.CGImage isn't ours; retain it so the CGImageRelease below balances
    CGImageRef cgImage = CGImageRetain(image.CGImage);
#endif
    

    
    if (!cgImage) {
        std::cerr << "Failed to create CGImage" << std::endl;
    }
    size_t Imgwidth = CGImageGetWidth(cgImage);
    size_t Imgheight = CGImageGetHeight(cgImage);
    CGBitmapInfo bitmapInfo = CGImageGetBitmapInfo(cgImage);
    bool isFloat = (bitmapInfo & kCGBitmapFloatComponents) != 0;
    if (isFloat) {
        size_t bytesPerRow = 4 * sizeof(float) * Imgwidth;
        float *data = static_cast<float *>(malloc(bytesPerRow * Imgheight));
        
        CGColorSpaceRef space =
        CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
        CGContextRef ctx = CGBitmapContextCreate(
                                                    data, Imgwidth, Imgheight, 32, bytesPerRow, space,
                                                    kCGBitmapFloatComponents | kCGImageAlphaPremultipliedLast);
        CGColorSpaceRelease(space);
        CGContextDrawImage(ctx, CGRectMake(0, 0, Imgwidth, Imgheight), cgImage);
        CGContextRelease(ctx);
        CGImageRelease(cgImage);
        
        matrix result(3, dtype::Float);
        result.buffer = data;
        result.shape()[0] = Imgheight;
        result.shape()[1] = Imgwidth;
        result.shape()[2] = 4;
        result.calcStrides();
        result.total_size = Imgwidth * Imgheight * 4;
        result.buildMetalBuffer(); // MTLPixelFormatRGBA32Float
        return result;
    }
    std::cout << "Img of Width: " << Imgwidth << "and Height: " << Imgheight
    << "Loaded \n";
    size_t bytesPerRow = 4 * Imgwidth;
    void *data = malloc(bytesPerRow * Imgheight);
    CGContextRef context = CGBitmapContextCreate(
                                                    data, Imgwidth, Imgheight, 8, bytesPerRow,
                                                    CGImageGetColorSpace(cgImage),
                                                    kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGContextDrawImage(context, CGRectMake(0, 0, Imgwidth, Imgheight), cgImage);
    CGContextRelease(context);
    CGImageRelease(cgImage);
    
    uint8_t *pixelData = static_cast<uint8_t *>(data);
    
    matrix result(3, dtype::UInt8);
    result.buffer = pixelData;
    result.shape()[0] = Imgheight;
    result.shape()[1] = Imgwidth;
    result.shape()[2] = 4;
    result.calcStrides();
    result.total_size = Imgwidth * Imgheight * 4;
    result.buildMetalBuffer();
    return result;
}
    
    matrix slice(std::initializer_list<std::optional<std::pair<size_m, size_m>>>
                 slice_range) const;
    matrix slice(std::initializer_list<R> slice_range) const;
    matrix slice(R slice_range, int slice_axis) const;
    matrix slice(array_descriptor slice_range, std::vector<size_m>& slice_indices, const std::vector<size_m>& unsqueeze_axis, size_t offset) const;

    matrix slice_assign(std::initializer_list<std::optional<std::pair<size_m, size_m>>> slice_range, const matrix& rhs);
    matrix slice_assign(std::initializer_list<R> slice_range, const matrix& rhs);
    matrix slice_assign(R slice_range, int slice_axis, const matrix& rhs);
    matrix slice_assign(array_descriptor slice_range, std::vector<size_m>& slice_indices, size_t offset, const matrix& rhs);

    matrix take(const matrix& index, int axis) const;
    // take's backends, one per device: TakePrimitive::eval_cpu / eval_metal call them directly.
    void take_backend_cpu(const matrix& index, matrix& output, int axis) const;
    void take_backend_gpu(const matrix& index, matrix& output, int axis) const;
    

    // Inverse of take: returns a copy of dst where each update is combined (mode) into the
    // slot along `axis` that its index names. updates broadcasts to take(dst, indices, axis)'s
    // shape and is cast to dst's dtype. See .agents/MatrixAPI.md.
    static matrix scatter(const matrix& dst, const matrix& indices, const matrix& updates, int axis, ScatterMode mode = ScatterMode::SET);
    // scatter's backends: ScatterPrimitive::eval_metal calls scatter_backend_gpu; eval_cpu copies dst into
    // out (copyCPUinplace), then calls its mode's CPU backend.
    static void scatter_backend_gpu(matrix& output);
    static void scatter_set_cpu(matrix& output);
    static void scatter_add_cpu(matrix& output);
    static void scatter_prod_cpu(matrix& output);
    static void scatter_max_cpu(matrix& output);
    static void scatter_min_cpu(matrix& output);

    
    inline void set_array_desc(const array_descriptor& new_array_desc);
    inline void set_array_desc(const array_descriptor& new_array_desc, uint32_t new_dims);
    matrix transpose(std::initializer_list<size_m> new_axis_order) const;
    matrix transpose(const std::vector<size_m>& new_axis_order) const;
    matrix transpose(array_descriptor transpose_desc) const;
    matrix T() const;
    // MLX/JAX-style axis permutes, built on transpose (a view). Negative axes count from the end.
    // swapaxes exchanges two axes; moveaxis moves one axis to `destination` and shifts the rest.
    matrix swapaxes(int axis1, int axis2) const;
    matrix moveaxis(int source, int destination) const;
    static matrix swapaxes(const matrix& a, int axis1, int axis2) { return a.swapaxes(axis1, axis2); }
    static matrix moveaxis(const matrix& a, int source, int destination) { return a.moveaxis(source, destination); }
    
    matrix broadcast_to(const size_m *target_shape, int target_dims) const;
    void SumNoRed(matrix& output, int axis, EvalType eval_type = EvalType::EVAL_AUTO);
    void sum_legacy(matrix& output, int axis,  bool keepdims = false, EvalType eval_type = EvalType::EVAL_AUTO);

    matrix insert_break(std::function<void(matrix&)> lambda, ExecutionDevice exec_device = ExecutionDevice::METAL) const;

    matrix sum_legacy(int axis,  bool keepdims = false);
    matrix sum(int axis, bool keepdims = false) const ;
    void sum(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device = ExecutionDevice::AUTO);
    matrix sum(int start, int end, bool keepdims = false) const;
    matrix sum() const; // global sum
    
    matrix mean(int axis, bool keepdims = false) const;
    matrix mean(int start, int end, bool keepdims = false) const;
    matrix mean() const; // global mean

    matrix rms(int axis, bool keepdims = false) const;
    matrix rms(int start, int end, bool keepdims = false) const;
    matrix rms() const; // global rms

    matrix norm(int axis, bool keepdims = false) const;
    matrix norm(int start, int end, bool keepdims = false) const;
    matrix norm() const; // global L2 norm
    static matrix norm(const matrix& x, int axis, bool keepdims = false) { return x.norm(axis, keepdims); }
    static matrix norm(const matrix& x, int start, int end, bool keepdims = false) { return x.norm(start, end, keepdims); }
    static matrix norm(const matrix& x) { return x.norm(); }

    matrix argmax(int axis, bool keepdims = false) const;
    void argmax(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device = ExecutionDevice::AUTO) const;
    matrix argmin(int axis, bool keepdims = false) const;
    void argmin(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device = ExecutionDevice::AUTO) const;

    matrix max(int axis, bool keepdims = false) const;
    void max(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device = ExecutionDevice::AUTO);
    matrix max(int start, int end, bool keepdims = false) const;
    matrix max() const; // global max

    matrix min(int axis, bool keepdims = false) const;
    void min(matrix& output, int axis, bool keepdims, ExecutionDevice exec_device = ExecutionDevice::AUTO);
    matrix min(int start, int end, bool keepdims = false) const;
    matrix min() const; // global min
    void unbrodcast(matrix& output, matrix& target);
    matrix unbroadcast_shape(const size_m* target_shape, int target_dims) const;
    
    matrix operator[](AxisRange range);
    matrix operator[](AxisRange range1, AxisRange range2);
    matrix operator[](AxisRange range1, AxisRange range2, AxisRange range3);
    matrix operator[](const matrix& idx, int axis = 0);
    
    // Compound assignment on lvalues
    matrix& operator+=(const matrix& other) &;
    matrix& operator-=(const matrix& other) &;
    matrix& operator*=(const matrix& other) &;
    matrix& operator/=(const matrix& other) &;

    // Compound assignment on temporaries
    void operator+=(const matrix& other) &&;
    void operator-=(const matrix& other) &&;
    void operator*=(const matrix& other) &&;

    // Copy assignment
    void operator=(const matrix& other) &&;
    
    void CopyToTexture(id<MTLTexture> texture,
                       Execution exec = Execution::EncodeAndExecute);
    id<MTLTexture> ToMTLTexture(Execution exec = Execution::EncodeAndExecute);
    
    void save_as_image(std::string path, ImgType img_type);

    // Writes N matrices into one uncompressed .npz (a plain ZIP of .npy entries,
    // named "arr_0.npy", "arr_1.npy", ... to match numpy's np.savez default naming).
    // Static because there's no natural "this" - it's an I/O sink over a list of
    // already-existing matrices, not a graph-building op, so it doesn't belong in
    // the frontend/primitive/backend op pipeline described in AddingNewOps.md.
    static void save_as_npz(std::vector<matrix> input, std::string file_path);

    // Eagerly loads the "vertex" element of a .ply file (ascii, binary_little_endian
    // or binary_big_endian). Each inner list of `groups` names PLY properties
    // (exact header names) and becomes one [N, group.size()] matrix, columns in
    // the requested order: {{"x","y","z"}, {"red","green","blue","alpha"}} gives
    // [N,3] Float and [N,4] UInt8. Only requested properties are decoded.
    // No casting ever happens - the dtype is the source's. Throws
    // std::runtime_error if a property is missing, is a list, has a type with
    // no dtype (char/int8, int64/uint64, double/float64 - these are skipped fine
    // when not requested), or if one group mixes types.
    static std::vector<matrix> pointsFromPLY(const std::string& path, const std::vector<std::vector<std::string>>& groups);

//    static auto jit_gpu(std::function<matrix(matrix&)> func, matrix& sample) {
//        matrix output = func(sample);
//        output.compile_metal();
//        std::cout << [sample.metalBuffer contents] << "\n";
//        return [&sample, output](matrix& input) mutable -> matrix {
//            memcpy(sample.buffer, input.buffer, sample.effectiveBufferSize() * (dtype_size(input.type)));
//            std::cout << [sample.metalBuffer contents] << "\n";
//            output.execute_metal();
//            output.clear_trace_checks();
//            return output;
//        };
//    }
    // LEGACY: broken and scheduled for removal; defined in legacy.mm. Use jit_graph_gpu /
    // grad_graph_gpu. See .agents/MemoryManagement.md §8.4.
    static std::function<matrix(matrix&)> jit_gpu(std::function<matrix(matrix&)> func, matrix& sample);
    static std::function<matrix(matrix)> grad_gpu(std::function<matrix(matrix)> func, matrix sample);
    static matrix build_grad_graph(matrix& output_node, matrix& sample_input_node);
    static std::function<matrix(const matrix&)> jit_graph_gpu(std::function<matrix(matrix)> func, matrix sample);
    static std::function<matrix(matrix)> grad_graph_gpu(std::function<matrix(matrix)> func, matrix sample);
    
    static std::function<std::vector<matrix>(const std::vector<matrix>&)> multi_jit_graph_gpu(std::function<std::vector<matrix>(std::vector<matrix>)> func, const std::vector<matrix>& sample_inputs);
    static std::function<std::vector<matrix>(std::vector<matrix>)> grad_graph_gpu(std::function<std::vector<matrix>(std::vector<matrix>)> func, const std::vector<matrix>& sample_inputs);
    // Like mx.value_and_grad: returns a function that, given the parameters, gives the loss and
    // its gradient w.r.t. each parameter (a graph rebuilt on each call, nothing compiled).
    //     auto [loss, grads] = matrix::value_and_grad(loss_fn)(params);
    static std::function<std::pair<matrix, std::vector<matrix>>(const std::vector<matrix>&)> value_and_grad(std::function<matrix(std::vector<matrix>)> fn);
    static std::function<std::pair<matrix, matrix>(const matrix&)> value_and_grad(std::function<matrix(matrix)> fn);
    // Both throw, like MLX, if fn returns more than one element.
    // Like mx.grad: value_and_grad without the value.
    //     std::vector<matrix> grads = matrix::grad(loss_fn)(params);
    static std::function<std::vector<matrix>(const std::vector<matrix>&)> grad(std::function<matrix(std::vector<matrix>)> fn);
    static std::function<matrix(const matrix&)> grad(std::function<matrix(matrix)> fn);
    // Sum of the pure second derivatives of fn over the parameters in argnums (all when empty;
    // negative counts from the end, -1 = last):
    //     matrix lap = matrix::laplacian(f, {0, 1, 2})({x, y, z, t});   // d2f/dx2 + d2f/dy2 + d2f/dz2
    // fn returns one element (for a batch of independent points, return their sum: the result is
    // then per point). Each variable is its own parameter: within one parameter the elements must
    // be independent (a batch), since their second derivatives are summed over its elements; x, y, z
    // packed into one [3] parameter would give Hessian row sums, not the Laplacian.
    // value_and_grad / grad / laplacian refcount the matrices they are handed, so their copies
    // share buffers and build_grad_graph can find them (a braced list {x, y} holds copies of x, y).
    static std::function<matrix(const std::vector<matrix>&)> laplacian(std::function<matrix(std::vector<matrix>)> fn, std::vector<int> argnums = {});
    static std::vector<matrix> build_grad_graph(std::vector<matrix>& output_nodes, std::vector<matrix>& sample_input_nodes);
    // Add this inside the matrix class
    matrix dot(const matrix& b, bool transposeB = false);

    // And these will be our backends
    void dot_cpu(matrix& b_transposed, matrix& result);
    void batched_dot_cpu(matrix& b_transposed, matrix& result);
    void dot_gpu(matrix& b_transposed, matrix& result);
    void batched_dot_gpu(matrix& b_transposed, matrix& result);
    
    static matrix linespace(const matrix& a, const matrix& b, size_t no_of_points);

    template <typename Type>
    static matrix linespace(Type start, Type end, size_t no_of_points, dtype type = dtype_from_type<Type>()) {
        matrix result(1, no_of_points, type);
        result.shape()[0] = no_of_points;
        result.calcStrides();
        // Always step in double, never in Type: for an integral Type (e.g. building
        // a nearest-neighbor sample grid), (end-start)/(no_of_points-1) done in
        // integer arithmetic truncates to 0 whenever no_of_points-1 > end-start
        // (i.e. upsampling), collapsing every sample to `start`.
        double step = (no_of_points > 1)
            ? (static_cast<double>(end) - static_cast<double>(start)) / static_cast<double>(no_of_points - 1)
            : 0.0;

        dispatch_type(type, result.buffer, [&](auto* typed_buffer) {
            using BufT = std::decay_t<decltype(*typed_buffer)>;
            for (size_t i = 0; i < no_of_points; i++) {
                double value = static_cast<double>(start) + static_cast<double>(i) * step;
                if constexpr (std::is_integral_v<BufT>) {
                    typed_buffer[i] = static_cast<BufT>(std::llround(value));
                } else {
                    typed_buffer[i] = static_cast<BufT>(value);
                }
            }
        });
        
        return result;
    }
    
    static void copyGPUinplace(matrix &outMat, const matrix& inMat, int offset,
                               Execution exec = Execution::EncodeAndExecute);
    static void copyGPUinplaceTypeCasted(matrix &outMat, const matrix &inMat, int offset,
                                         Execution exec = Execution::EncodeAndExecute);
    
    static void copyCPUinplace(matrix &outMat, const matrix &inMat, int offset) {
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
    
    static void copyCPUinplaceTypeCasted(matrix &outMat, const matrix &inMat,
                                         int offset) {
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
    
    
    void begin_refcount();
    void update_from_trace();

    int brodcast_shapes(const array_descriptor &shape1,
                        const array_descriptor &shape2, int dims1, int dims2,
                        array_descriptor &outShape);
    matrix flatten(int start_dim = 0, int end_dim = -1) const;
    
    void add( matrix &other, matrix &result,
             EvalType evalType = EvalType::EVAL_AUTO)   ;
    void multiply(const matrix &other, matrix &result,
                  EvalType evalType = EvalType::EVAL_AUTO) const;
    void subtract(const matrix &other, matrix &result,
                  EvalType evalType = EvalType::EVAL_AUTO) const;
    void divide(const matrix &other, matrix &result,
                EvalType evalType = EvalType::EVAL_AUTO) const;
    
    void add_cpu_brodcasted( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void multiply_cpu_brodcasted( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void subtract_cpu_brodcasted( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void divide_cpu_brodcasted(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);

    void add_gpu_brodcasted(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void multiply_gpu_brodcasted(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void subtract_gpu_brodcasted(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void divide_gpu_brodcasted(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    
    void add_cpu(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void multiply_cpu(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void subtract_cpu(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    void divide_cpu(matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO);
    
    void add_gpu( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO) ;
    void multiply_gpu( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO) ;
    void subtract_gpu( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO) ;
    void divide_gpu( matrix &other, matrix &result, EvalType evalType = EvalType::EVAL_AUTO) ;
    
    static matrix cross(const matrix& a, const matrix& b, int axis = -1);
    void cross_impl(matrix &other, matrix &result);
    void cross_cpu_brodcasted(matrix& other, matrix& result);
    void cross_gpu_brodcasted(matrix& other, matrix& result);
    static matrix sin(const matrix& input);
    void sin(matrix& output, ExecutionDevice exec_device);

    static matrix cos(const matrix& input);
    void cos(matrix& output, ExecutionDevice exec_device);

    static matrix tan(const matrix& input);
    void tan(matrix& output, ExecutionDevice exec_device);
    static matrix tanh(const matrix& input);
    void tanh(matrix& output, ExecutionDevice exec_device);
    
    static matrix sqrt(const matrix& input);
    void sqrt(matrix& output, ExecutionDevice exec_device);

    static matrix exp(const matrix& input);
    void exp(matrix& output, ExecutionDevice exec_device);

    static matrix abs(const matrix& input);
    static matrix log(const matrix& input);
    
    matrix clamp(double min_val, double max_val) const;
    void clamp(matrix& output, double min_val, double max_val, ExecutionDevice exec_device) const;
    
    static matrix max(const matrix& a, const matrix& b);
    void max(const matrix& other, matrix& output, ExecutionDevice exec_device) const;
    // Broadcasted elementwise a == b as 1/0 in the promoted dtype (a mask that multiplies
    // straight into other tensors). No gradient. See .agents/MatrixAPI.md.
    static matrix equal(const matrix& a, const matrix& b);
    static void equal_backend(matrix& output, ExecutionDevice exec_device);

    // Real-valued pointwise ops; all inputs broadcast. Angles are Float, masks are Bool.
    static matrix arctan2(const matrix& a, const matrix& b);
    static matrix arcsin(const matrix& x);
    static matrix floor(const matrix& x);
    static matrix greater(const matrix& a, const matrix& b);
    static matrix less(const matrix& a, const matrix& b);
    static matrix logical_and(const matrix& a, const matrix& b);
    static matrix where(const matrix& cond, const matrix& a, const matrix& b);
    static void arctan2_backend_cpu(matrix& output);
    static void arctan2_backend_gpu(matrix& output);
    static void arcsin_backend_cpu(matrix& output);
    static void arcsin_backend_gpu(matrix& output);
    static void floor_backend_cpu(matrix& output);
    static void floor_backend_gpu(matrix& output);
    static void greater_backend_cpu(matrix& output);
    static void greater_backend_gpu(matrix& output);
    static void less_backend_cpu(matrix& output);
    static void less_backend_gpu(matrix& output);
    static void logical_and_backend_cpu(matrix& output);
    static void logical_and_backend_gpu(matrix& output);
    static void where_backend_cpu(matrix& output);
    static void where_backend_gpu(matrix& output);
    static void arange_backend_cpu(matrix& output);
    static void arange_backend_gpu(matrix& output);
    static void full_backend_cpu(matrix& output);
    static void full_backend_gpu(matrix& output);
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix greater(const matrix& a, T b) { return greater(a, matrix::scalar(b, scalar_operand_type(b, a.type))); }
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix less(const matrix& a, T b) { return less(a, matrix::scalar(b, scalar_operand_type(b, a.type))); }
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix where(const matrix& cond, const matrix& a, T b) { return where(cond, a, matrix::scalar(b, scalar_operand_type(b, a.type))); }
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix where(const matrix& cond, T a, const matrix& b) { return where(cond, matrix::scalar(a, scalar_operand_type(a, b.type)), b); }
    // Broadcasted elementwise binomial coefficient nCr ("n choose r") in the promoted dtype.
    // Inputs are truncated to integers; r < 0, n < 0 or r > n give 0. Integer dtypes are exact
    // and saturate at the dtype's max; Float/Float16 use the multiplicative formula in float
    // (exact while the products stay below 2^24). No gradient. See .agents/MatrixAPI.md.
    static matrix C(const matrix& n, const matrix& r);
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix C(const matrix& n, T r) { return C(n, matrix::scalar(r, n.type)); }
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    static matrix C(T n, const matrix& r) { return C(matrix::scalar(n, r.type), r); }
    static void C_backend(matrix& output, ExecutionDevice exec_device);
    static matrix min(const matrix& a, const matrix& b);
    void min(const matrix& other, matrix& output, ExecutionDevice exec_device) const;

    // Argument order mirrors MLX's conv_general(input, weight, stride, padding, kernel_dilation, input_dilation, groups, flip).
    // kernel_dilation = gaps between kernel taps, input_dilation = zeros between input samples,
    // flip = true convolution (kernel read back to front) instead of cross-correlation.
    // An empty vector means the default for every spatial axis (stride/dilations 1, padding 0).
    // Padding may be negative (crops the dilated input), which the conv VJP needs.
    static matrix conv(const matrix& input, const matrix& kernel, const std::vector<int>& stride = {}, const std::vector<int>& padding = {}, const std::vector<int>& kernel_dilation = {}, const std::vector<int>& input_dilation = {}, int groups = 1, bool flip = false);
    
    // Complex64 spectrum of a real or Complex64 signal along `axis` (same shape as the signal), like
    // np.fft.fft. dft(dft(img, 1), 0) is the 2-D DFT. O(N^2) per axis: it builds [..., N, N] terms.
    static matrix dft(const matrix& signal, int axis = -1);
    
    // Asymmetric padding, as MLX's padding=(lows, highs): all low sides, then all high sides.
    // A struct (not std::pair) so a symmetric {1, 1} can't also convert to it: conv(x, w, {1, 1}, {{0, 0}, {1, 1}}).
    // In 1D spell it out, ConvPadding{{0}, {1}}, since {{0}, {1}} is also a valid std::vector<int>.
    // Kernels only use the low side; the high side only grows the output shape.
    struct ConvPadding {
        std::vector<int> lo, hi;
        ConvPadding(const std::vector<int>& lo, const std::vector<int>& hi) : lo(lo), hi(hi) {}
    };
    static matrix conv(const matrix& input, const matrix& kernel, const std::vector<int>& stride, const ConvPadding& padding, const std::vector<int>& kernel_dilation = {}, const std::vector<int>& input_dilation = {}, int groups = 1, bool flip = false);

    // Mirror MLX's conv1d/2d/3d(input, weight, stride, padding, dilation, groups); input_dilation and
    // flip (MLX only has them on conv_general) come after groups so MLX-style calls port positionally.
    static matrix conv1d(const matrix& input, const matrix& kernel, int stride = 1, int padding = 0, int dilation = 1, int groups = 1, int input_dilation = 1, bool flip = false);
    static matrix conv2d(const matrix& input, const matrix& kernel, int stride_h = 1, int stride_w = 1, int pad_h = 0, int pad_w = 0, int dilation_h = 1, int dilation_w = 1, int groups = 1, int input_dilation_h = 1, int input_dilation_w = 1, bool flip = false);
    static matrix conv3d(const matrix& input, const matrix& kernel, int stride_d = 1, int stride_h = 1, int stride_w = 1, int pad_d = 0, int pad_h = 0, int pad_w = 0, int dilation_d = 1, int dilation_h = 1, int dilation_w = 1, int groups = 1, int input_dilation_d = 1, int input_dilation_h = 1, int input_dilation_w = 1, bool flip = false);

    // useAccelerateCPU opts the CPU tail path into Accelerate/vImage when the tail
    // shape qualifies (leading_rank==2, tail_size in {1,4}, Float/UInt8, packed rows --
    // see resample_try_vimage_tail() in Matrix.mm). Off by default: vImage uses its
    // own resampling convention, not this file's align-corners math, so it's a real
    // numeric behavior change, not just a speed one -- opt in deliberately.
    // A 0-D (scalar) input is a special case: it has no rank to preserve and no
    // spatial content to interpolate, so `new_shape` may be any rank and the result
    // is just that scalar broadcast to it (zero-copy view; mode/useAccelerateCPU
    // are ignored). Every other input rank keeps new_shape.size() == input.dims.
    static matrix resample(const matrix& input, const std::vector<size_m>& new_shape, ResampleMode mode, bool useAccelerateCPU = false);
    void resample(matrix& output, ExecutionDevice exec_device);
    // General (no identity tail) backends, split by device -- see Matrix.mm.
    void resample_backend_cpu(matrix& output);
    void resample_backend_gpu(matrix& output);
    // Identity-tail backends: used when a maximal trailing run of axes is untouched
    // and contiguously packed (e.g. an image's [H,W,C] channel block). See Matrix.mm.
    void resample_tail_backend_cpu(matrix& output, uint32_t leading_rank, size_m tail_size, size_m in_tail_stride, size_m out_tail_stride);
    void resample_tail_backend_gpu(matrix& output, uint32_t leading_rank, size_m tail_size, size_m in_tail_stride, size_m out_tail_stride);

    void abs(matrix& output, ExecutionDevice exec_device);
    void log(matrix& output, ExecutionDevice exec_device);
    void conv1d_gpu(const matrix& kernel, matrix& output);
    void conv2d_gpu(const matrix& kernel, matrix& output);
    void conv3d_gpu(const matrix& kernel, matrix& output);
    void conv_gpu(const matrix& kernel, matrix& output);
    void conv1d_cpu(const matrix& kernel, matrix& output) const;
    void conv2d_cpu(const matrix& kernel, matrix& output) const;
    void conv3d_cpu(const matrix& kernel, matrix& output) const;
    void conv_cpu(const matrix& kernel, matrix& output) const;

    
    void eval_metal();
    void eval_cpu();
    void eval();
    static constexpr size_t GPU_EXECUTION_THRESHOLD = 10;

    // Several at once, like mx.eval: matrix::eval(params, optimizer.state, loss). Each argument is
    // a matrix or a std::vector<matrix>. Only evaluates; the graphs stay attached (see detach).
    template <typename... Args> static void eval(Args&... args) { (eval_each(args), ...); }
    // Drops each matrix's graph (releaseTape) and keeps its data, so the next step doesn't hold
    // on to this step's graph. Call after eval. Same argument forms as eval.
    template <typename... Args> static void detach(Args&... args) { (detach_each(args), ...); }
    static void eval_each(matrix& m) { m.eval_metal(); }
    static void eval_each(std::vector<matrix>& ms) { for (auto& m : ms) m.eval_metal(); }
    static void detach_each(matrix& m) { m.releaseTape(); }
    static void detach_each(std::vector<matrix>& ms) { for (auto& m : ms) m.releaseTape(); }

    void ensure_evaluated() const;

    template<typename T, typename... Args>
    inline T& at(Args... args) {
        constexpr size_t N = sizeof...(args);
        if (this->dims != N) {
            throw std::runtime_error("Matrix rank mismatch in at().");
        }
        if (this->type != dtype_from_type<T>() && !std::is_same_v<T, simd_float3> && !std::is_same_v<T, simd_float2> && !std::is_same_v<T, simd_float4> && !std::is_same_v<T, simd_float4>) {
            throw std::runtime_error("Type mismatch in at().");
        }
        
        ensure_evaluated();
        
        size_t offset = 0;
        if constexpr (N > 0) {
            size_m indices[N] = { static_cast<size_m>(args)... };
            const size_m* str = this->strides();
            const size_m* shp = this->shape();
            
            for (size_t d = 0; d < N; ++d) {
                if (indices[d] >= shp[d]) {
                    throw std::out_of_range(
                        "at(): index " + std::to_string(indices[d]) +
                        " out of bounds for dimension " + std::to_string(d) +
                        " with shape " + std::to_string(shp[d])
                    );
                }
                offset += indices[d] * str[d];
            }
        }
        return reinterpret_cast<T*>(this->buffer)[offset];
    }
    void compile_cpu();
    void compile_metal();
    void execute_cpu();
    void execute_metal();
    void clear_trace_checks();
    
    void releaseBuffer();
    void releaseTape();
    void destroyInstance();
    
    // bfloat16_t is listed on its own: libc++ doesn't count __bf16 as arithmetic.
    template <typename Type,
    typename = std::enable_if_t<std::is_arithmetic<Type>::value || std::is_same_v<Type, bfloat16_t>>>
    matrix &operator=(Type value);
    
    matrix(const matrix &other);
    matrix(matrix &&other) noexcept;
    matrix &operator=(matrix &&other) &;
    matrix &operator=(const matrix &other) &;
    
    ~matrix();
};
matrix operator+(const matrix &a, const matrix &b);
matrix operator-(const matrix &a, const matrix &b);
matrix operator*(const matrix &a, const matrix &b);
matrix operator/(const matrix &a, const matrix &b);
// Elementwise comparisons return a lazy, broadcasted Bool matrix.
inline matrix operator>(const matrix& a, const matrix& b) { return matrix::greater(a, b); }
inline matrix operator<(const matrix& a, const matrix& b) { return matrix::less(a, b); }

// The dtype a C++ scalar takes next to a matrix of dtype m (MLX's "weak" Python scalars): it
// adopts m's dtype, so uint8 * 2 stays uint8 and half * 0.5f stays Float16. Unlike a plain cast,
// it never loses the value:
//   - a float scalar next to an integer matrix is Float (int32 * 0.5f is Float, not * 0), as MLX;
//   - an int that doesn't fit m (-1 or 300 next to uint8, 70000 next to int16) takes the
//     narrowest of Int32 / UInt32 / Int64 / UInt64 that holds it, and promote_types settles the
//     result. MLX throws here instead; we only throw when nothing fits;
//   - a scalar beyond Float16's range (+-65504) next to Float16 is Float, not inf. BFloat16 has
//     Float's range, so any scalar stays BFloat16;
//   - a bool scalar is the weakest type and adopts m as it is; next to a Complex64 matrix any
//     scalar is Complex64.
template <typename T>
inline bool scalar_fits(T v, int64_t lo, int64_t hi) {
    if constexpr (std::is_floating_point_v<T>) return v >= (T)lo && v <= (T)hi;
    else if constexpr (std::is_signed_v<T>) return (int64_t)v >= lo && (int64_t)v <= hi;
    else return (uint64_t)v <= (uint64_t)hi;   // lo <= 0 for every dtype
}

template <typename T>
inline dtype scalar_operand_type(T scalar, dtype m) {
    static_assert(std::is_arithmetic_v<T>, "matrix op with a non-arithmetic scalar");
    if (m == dtype::Float || m == dtype::BFloat16 || m == dtype::Complex64) return m;
    if constexpr (std::is_same_v<T, bool>) return m;
    if (m == dtype::Float16) return scalar_fits(scalar, -65504, 65504) ? m : dtype::Float;
    if constexpr (std::is_floating_point_v<T>) {
        return dtype::Float;
    } else {
        auto fits = [&](dtype d) {
            switch (d) {
                case dtype::UInt8:  return scalar_fits(scalar, 0, UINT8_MAX);
                case dtype::UInt16: return scalar_fits(scalar, 0, UINT16_MAX);
                case dtype::UInt32: return scalar_fits(scalar, 0, UINT32_MAX);
                case dtype::Int16:  return scalar_fits(scalar, INT16_MIN, INT16_MAX);
                case dtype::Int32:  return scalar_fits(scalar, INT32_MIN, INT32_MAX);
                case dtype::Int8:   return scalar_fits(scalar, INT8_MIN, INT8_MAX);
                case dtype::Int64:  return scalar_fits(scalar, INT64_MIN, INT64_MAX);
                case dtype::UInt64:
                    if constexpr (std::is_signed_v<T>) return scalar >= 0;
                    else return true;
                default:            return false;
            }
        };
        if (fits(m)) return m;
        if (fits(dtype::Int32)) return dtype::Int32;
        // Too big for Int32 but not negative: UInt32 keeps it, unless m is signed (Int32 wins the promotion and would wrap it).
        bool m_unsigned = is_unsigned(m);
        if (m_unsigned && fits(dtype::UInt32)) return dtype::UInt32;
        // Same again one size up: Int64, or UInt64 next to an unsigned matrix when it's past Int64.
        if (m != dtype::UInt64 && fits(dtype::Int64)) return dtype::Int64;
        if (m_unsigned && fits(dtype::UInt64)) return dtype::UInt64;
        throw std::overflow_error("matrix op: scalar " + std::to_string(scalar) + " doesn't fit any dtype it could promote to");
    }
}

// matrix + scalar, scalar + matrix
template <typename T>
matrix operator+(const matrix& m, T scalar) { return m + matrix::scalar(scalar, scalar_operand_type(scalar, m.type)); }
template <typename T>
matrix operator+(T scalar, const matrix& m) { return matrix::scalar(scalar, scalar_operand_type(scalar, m.type)) + m; }
// matrix - scalar, scalar - matrix
template <typename T>
matrix operator-(const matrix& m, T scalar) { return m - matrix::scalar(scalar, scalar_operand_type(scalar, m.type)); }
template <typename T>
matrix operator-(T scalar, const matrix& m) { return matrix::scalar(scalar, scalar_operand_type(scalar, m.type)) - m; }
// matrix * scalar, scalar * matrix
template <typename T>
matrix operator*(const matrix& m, T scalar) { return m * matrix::scalar(scalar, scalar_operand_type(scalar, m.type)); }
template <typename T>
matrix operator*(T scalar, const matrix& m) { return matrix::scalar(scalar, scalar_operand_type(scalar, m.type)) * m; }
// matrix / scalar, scalar / matrix
template <typename T>
matrix operator/(const matrix& m, T scalar) { return m / matrix::scalar(scalar, scalar_operand_type(scalar, m.type)); }
template <typename T>
matrix operator/(T scalar, const matrix& m) { return matrix::scalar(scalar, scalar_operand_type(scalar, m.type)) / m; }

// Elementwise comparisons with weak scalar promotion, matching arithmetic operators.
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
matrix operator>(const matrix& m, T scalar) { return matrix::greater(m, scalar); }
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
matrix operator>(T scalar, const matrix& m) { return matrix::greater(matrix::scalar(scalar, scalar_operand_type(scalar, m.type)), m); }
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
matrix operator<(const matrix& m, T scalar) { return matrix::less(m, scalar); }
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
matrix operator<(T scalar, const matrix& m) { return matrix::less(matrix::scalar(scalar, scalar_operand_type(scalar, m.type)), m); }

bool compare_shapes(const matrix &a, const matrix &b);

// A generator parameter that's either a plain constant or a tracked 1-element matrix
// (typically a leaf_scalar() driven by a slider). Constants are baked into the generator's
// closure exactly like before; tracked ones become graph inputs of the generator node.
// Implicit from float/double/int/matrix, so call sites just mix them:
//     matrix::perlin({512, 512}, scale_leaf, 4, persistence_leaf, 2.0f);
struct ScalarArg {
    matrix tracked;
    float constant = 0.0f;
    bool is_tracked = false;
    ScalarArg(float v) : constant(v) {}
    ScalarArg(double v) : constant((float)v) {}
    ScalarArg(int v) : constant((float)v) {}
    ScalarArg(const matrix& m) : tracked(m), is_tracked(true) {}
};

// A ScalarArg parameter of a matrix::host_op. At build time, track() adds a tracked arg to the
// op's input list (so a change re-runs the op); inside the op, value() reads it on the host, in
// any dtype. Constants stay constants.
//     std::vector<matrix> inputs = {points};
//     HostArg dist = HostArg::track(distance_threshold, inputs);
//     matrix::host_op(shape, type, [dist](matrix& out, std::vector<matrix>& ins) { float d = dist.value(ins); ... }, inputs);
struct HostArg {
    int input = -1;
    float constant = 0.0f;

    static HostArg track(const ScalarArg& arg, std::vector<matrix>& inputs) {
        HostArg a;
        if (!arg.is_tracked) { a.constant = arg.constant; return a; }
        if (arg.tracked.total_size != 1) throw std::invalid_argument("HostArg: a tracked parameter must have exactly 1 element");
        a.input = (int)inputs.size();
        inputs.push_back(arg.tracked);
        return a;
    }
    float value(const std::vector<matrix>& ins) const {
        if (input < 0) return constant;
        float v = 0.0f;
        dispatch_type(ins[input].type, ins[input].buffer, [&](auto* data) { v = static_cast<float>(*data); });
        return v;
    }
};

// The grid a gpu_func kernel is dispatched over, one thread per cell (dispatchThreads).
// Unset axes are 1, so {N} and {W, H} work too.
struct DispatchGrid {
    size_m x = 1, y = 1, z = 1;
};

// A custom Metal kernel for matrix::host_op. Every tensor is bound as a block of 4 slots:
//     4b + 0: buffer    4b + 1: shape (size_m*)    4b + 2: strides (size_m*, elements)    4b + 3: dims (uint)
// The output is block 0 and inputs[i] is block i + 1, so at most 6 inputs fit Metal's 31
// buffer slots. A rank-0 tensor binds shape and strides as {1}. Declare the blocks in the
// kernel with TENSOR_ARG (ComputeShaders/Utils.h):
//     kernel void my_kernel(TENSOR_ARG(out, float, 0), TENSOR_ARG(x, const float, 1), uint2 gid [[thread_position_in_grid]])
//     matrix y = matrix::host_op({H, W}, dtype::Float, gpu_func("my_kernel", {W, H, 1}), {x});
struct GpuFunc {
    std::string name;
    DispatchGrid grid;
};

// Registers `name`'s compute state (GPUManager::create_custom) and returns the kernel for
// host_op. Throws if the default Metal library has no such kernel or an axis of `grid` is 0.
GpuFunc gpu_func(const std::string& name, DispatchGrid grid);

#endif // WORLDOF3D_MATRIX_H
