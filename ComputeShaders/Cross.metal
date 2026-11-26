#include <metal_stdlib>
#include "Utils.h"
using namespace metal;

// Multiply / subtract on T, as MLX builds linalg::cross: metal::cross only takes float / half vectors.
// cross_case: bit 0 if a is a 3-vector, bit 1 if b is (else 2); a size-2 side's terms drop out, as in
// MLX. A function constant, so each pipeline compiles only its own case: no branch per thread.
// vs: a's, b's and r's vector-axis strides.
constant int cross_case [[function_constant(0)]];

template <typename T>
inline void cross3(device T* r, device const T* a, device const T* b, constant size_m* vs) {
    const size_m va = vs[0], vb = vs[1], vr = vs[2];
    const T a0 = a[0], a1 = a[va], b0 = b[0], b1 = b[vb];
    if (cross_case == 3) {
        r[0]  = T(a1 * b[2*vb] - a[2*va] * b1);
        r[vr] = T(a[2*va] * b0 - a0 * b[2*vb]);
    } else if (cross_case == 1) {
        r[0]  = T(T(0) - a[2*va] * b1);
        r[vr] = T(a[2*va] * b0);
    } else if (cross_case == 2) {
        r[0]  = T(a1 * b[2*vb]);
        r[vr] = T(T(0) - a0 * b[2*vb]);
    } else {
        r[0] = r[vr] = T(0);
    }
    r[2*vr] = T(a0 * b1 - a1 * b0);
}

// 1D Kernel
template <typename T>
kernel void BrodcastedCrossGPU_1Dgg(
    device T* result [[buffer(0)]], 
    device const T* A [[buffer(1)]], 
    device const T* B [[buffer(2)]], 
    constant size_m& strideR [[buffer(3)]], 
    constant size_m& strideA [[buffer(4)]], 
    constant size_m& strideB [[buffer(5)]], 
    constant size_m* vstride [[buffer(9)]], 
    uint gid [[thread_position_in_grid]]) 
{
    size_t GindexA = gid * strideA;
    size_t GindexB = gid * strideB;
    size_t GindexR = gid * strideR;
    
    cross3(result + GindexR, A + GindexA, B + GindexB, vstride);
}

// 2D Kernel
template <typename T>
kernel void BrodcastedCrossGPU_2Dgg(
    device T* result [[buffer(0)]], 
    device const T* A [[buffer(1)]], 
    device const T* B [[buffer(2)]], 
    constant size_m* strideR [[buffer(3)]], 
    constant size_m* strideA [[buffer(4)]], 
    constant size_m* strideB [[buffer(5)]], 
    constant size_m* vstride [[buffer(9)]], 
    uint2 gid [[thread_position_in_grid]]) 
{
    // grid is (shape[1], shape[0]): x walks the inner collapsed dim
    size_t GindexA = gid.y * strideA[0] + gid.x * strideA[1];
    size_t GindexB = gid.y * strideB[0] + gid.x * strideB[1];
    size_t GindexR = gid.y * strideR[0] + gid.x * strideR[1];
    
    cross3(result + GindexR, A + GindexA, B + GindexB, vstride);
}

// 3D Kernel
template <typename T>
kernel void BrodcastedCrossGPU_3Dgg(
    device T* result [[buffer(0)]], 
    device const T* A [[buffer(1)]], 
    device const T* B [[buffer(2)]], 
    constant size_m* strideR [[buffer(3)]], 
    constant size_m* strideA [[buffer(4)]], 
    constant size_m* strideB [[buffer(5)]], 
    constant size_m* vstride [[buffer(9)]], 
    uint3 gid [[thread_position_in_grid]]) 
{
    // grid is (shape[2], shape[1], shape[0]): x walks the innermost collapsed dim
    size_t GindexA = gid.z * strideA[0] + gid.y * strideA[1] + gid.x * strideA[2];
    size_t GindexB = gid.z * strideB[0] + gid.y * strideB[1] + gid.x * strideB[2];
    size_t GindexR = gid.z * strideR[0] + gid.y * strideR[1] + gid.x * strideR[2];
    
    cross3(result + GindexR, A + GindexA, B + GindexB, vstride);
}

// ND Kernel
template <typename T>
kernel void BrodcastedCrossGPU_NDgg(
    device T* result [[buffer(0)]], 
    device const T* A [[buffer(1)]], 
    device const T* B [[buffer(2)]], 
    constant size_m* strideR [[buffer(3)]], 
    constant size_m* strideA [[buffer(4)]], 
    constant size_m* strideB [[buffer(5)]], 
    constant int& dims [[buffer(6)]], 
    constant size_m* shape [[buffer(7)]], 
    constant size_m* vstride [[buffer(9)]], 
    uint3 gid [[thread_position_in_grid]]) 
{
    // grid is (shape[dims-1], shape[dims-2], the rest folded): only gid.z is split over the leading dims
    size_t GindexA = gid.x * strideA[dims-1] + gid.y * strideA[dims-2];
    size_t GindexB = gid.x * strideB[dims-1] + gid.y * strideB[dims-2];
    size_t GindexR = gid.x * strideR[dims-1] + gid.y * strideR[dims-2];
    size_m rem = gid.z;
    for (int i = dims - 3; i >= 0; i--) {
        size_m idx = rem % shape[i];
        GindexA += idx * strideA[i];
        GindexB += idx * strideB[i];
        GindexR += idx * strideR[i];
        rem /= shape[i];
    }
    
    cross3(result + GindexR, A + GindexA, B + GindexB, vstride);
}

#define INSTANTIATE_FROM_TYPE(src_idx, type) \
    instantiate_kernel("BrodcastedCrossGPU_" #src_idx "_0", BrodcastedCrossGPU_1Dgg, type); \
    instantiate_kernel("BrodcastedCrossGPU_" #src_idx "_1", BrodcastedCrossGPU_2Dgg, type); \
    instantiate_kernel("BrodcastedCrossGPU_" #src_idx "_2", BrodcastedCrossGPU_3Dgg, type); \
    instantiate_kernel("BrodcastedCrossGPU_" #src_idx "_3", BrodcastedCrossGPU_NDgg, type); \

INSTANTIATE_FROM_TYPE(0, float);
INSTANTIATE_FROM_TYPE(1, half);
INSTANTIATE_FROM_TYPE(2, uint8_t);
INSTANTIATE_FROM_TYPE(3, int);
INSTANTIATE_FROM_TYPE(4, int16_t);
INSTANTIATE_FROM_TYPE(5, uint32_t);
INSTANTIATE_FROM_TYPE(6, uint16_t);
INSTANTIATE_FROM_TYPE(7, bool);
INSTANTIATE_FROM_TYPE(8, int8_t);
INSTANTIATE_FROM_TYPE(9, complex64);
INSTANTIATE_FROM_TYPE(10, bfloat);
INSTANTIATE_FROM_TYPE(11, int64_t);
INSTANTIATE_FROM_TYPE(12, uint64_t);
