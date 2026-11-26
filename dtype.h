//
//  dtype.h
//  WorldOf3D
//
//  The matrix type system: the dtype codes, dtype <-> C++ type, sizes, promotion, element casts
//  and the dtype dispatch helpers. promote_types is defined in dtype.cpp, which Matrix.mm includes.
//

#pragma once

#include <arm_bf16.h>
#include <arm_fp16.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include "complex.h"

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

// Output dtype of the float-valued unary ops (sin, cos, tan, tanh, exp, log, sqrt): BFloat16 keeps its
// dtype, the rest promote with Float16 (ints -> Float, Bool -> Float16, Float / Float16 / Complex64 stay).
constexpr dtype at_least_float(dtype t) {
    return t == dtype::BFloat16 ? t : type_rules[static_cast<int>(t)][static_cast<int>(dtype::Float16)];
}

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

// Elementary functions for the float dtypes. std:: has no __bf16 overloads (the calls are ambiguous),
// so these are exact matches that go through float and round once; everything else is std::'s.
namespace elem {
using std::sin, std::cos, std::tan, std::tanh, std::exp, std::log, std::sqrt;
inline bfloat16_t sin(bfloat16_t x) { return static_cast<bfloat16_t>(std::sin(static_cast<float>(x))); }
inline bfloat16_t cos(bfloat16_t x) { return static_cast<bfloat16_t>(std::cos(static_cast<float>(x))); }
inline bfloat16_t tan(bfloat16_t x) { return static_cast<bfloat16_t>(std::tan(static_cast<float>(x))); }
inline bfloat16_t tanh(bfloat16_t x) { return static_cast<bfloat16_t>(std::tanh(static_cast<float>(x))); }
inline bfloat16_t exp(bfloat16_t x) { return static_cast<bfloat16_t>(std::exp(static_cast<float>(x))); }
inline bfloat16_t log(bfloat16_t x) { return static_cast<bfloat16_t>(std::log(static_cast<float>(x))); }
inline bfloat16_t sqrt(bfloat16_t x) { return static_cast<bfloat16_t>(std::sqrt(static_cast<float>(x))); }
}

// dispatch_type for the float-valued unary ops (sin, cos, tan, tanh, exp, log, sqrt), whose input is
// already at_least_float(type). The lambda is compiled for Float, Float16 and BFloat16 only.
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
        case dtype::BFloat16:
            function_to_run(static_cast<bfloat16_t *>(buffer));
            break;
        default:
            throw std::runtime_error("dispatch_float_type: expected a Float, Float16 or BFloat16 matrix");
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
