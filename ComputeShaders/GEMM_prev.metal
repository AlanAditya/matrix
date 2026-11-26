//
//  GEMM_prev.metal
//  AdityaIntelligenceProMax
//
//  Prev version of the GEMM kernels (Fable V2 table, split-K, GEMV with six parameter buffers), kept for comparison
//  with the new version in GEMM.metal. Host names carry "Prev"; host side is matrix::gemm_prev.
//  The namespace keeps the shared helper and template names from clashing with GEMM.metal in one metallib.
//

#include <metal_stdlib>
#include "Utils.h"

using namespace metal;

namespace gemm_prev {

// Prev version (Fable V2): C[N x M] = A[N x K] * B[K x M], strided, for Apple Silicon (simdgroup_matrix).
// Buffers: 0:C 1:A 2:B 3:N 4:K 5:M (constant int&) 6:sa 7:sb 8:sc (constant uint*, {row, col} strides in elements).
//
// DISPATCH (one dispatchThreadgroups call; 64-bit host arithmetic for N * M):
//   tile                  = N * M < 262144 ? 32 : 64
//   threadsPerThreadgroup = (128, 1, 1)
//   tilesM = (M + tile - 1) / tile, tilesN = (N + tile - 1) / tile
//   swz                   = tilesN >= 8 ? 3 : 0
//   threadgroups          = (tilesM << swz, (tilesN + (1 << swz) - 1) >> swz, 1)
//   The grid does not depend on K or on the strides.
//
// Design (changes from v1 marked *)
//   * 4 simdgroups (128 threads) per threadgroup, two tile sizes from one template, picked by output area:
//       N * M >= 2^18: 64x64 C tile, each simdgroup owns 32x32 (4x4 accumulators)
//       N * M <  2^18: 32x32 C tile, each simdgroup owns 16x16 (2x2 accumulators), so small outputs
//                      still spread over enough threadgroups to fill the GPU
//     16 accumulators per simdgroup need 8 threadgroup loads per 16 multiplies instead of v1's 12. Every
//     fragment loop is force-unrolled, otherwise the accumulator array lands in memory (5x slower).
//   * Transposed views (unit row stride) are loaded 4-wide down the contiguous axis and scattered into
//     the fixed tile layout on the threadgroup store, so the multiply loop is the same for every view.
//   * Edge tiles and the ragged K tail decide 4-wide vs checked gather per thread and per chunk, on
//     loads and on the C store, so only chunks that straddle an edge take the scalar path.
//   - Swizzled grid: x = (column tile << 3) | (row tile & 7), y = row tile >> 3, so dispatch
//     neighbours walk 8 row tiles of one column tile and reuse its B tile while hot.
//   * With fewer than 8 row tiles the grid is plain (x = column tile, y = row tile), so tiny shapes
//     do not launch empty threadgroups.
//   - Float accumulators; A/B tiles stay in T in threadgroup memory (mixed-precision multiply).
//   - Register-staged, double-buffered global loads with one threadgroup barrier per K-tile.
//   - Results are staged per simdgroup in threadgroup memory and written as contiguous row runs.
//   - Threadgroup memory is 16 KB; going past 20 KB costs 5-16% on this GPU.

#define FV2_UNROLL _Pragma("clang loop unroll(full)")

// Four elements of an operand starting at (o, k), k on the K axis and o on the other one, running along K
// (alongk) or along o; zero outside [0, no) x [0, nk). X + base is the first element.
template <typename T>
inline vec<T, 4> fv2_load4(device const T* X, uint base, uint o, uint k, uint no, uint nk, uint so, uint sk, bool alongk) {
    const uint step = alongk ? sk : so;
    if (step == 1 && (alongk ? o : o + 3) < no && (alongk ? k + 3 : k) < nk)
        return vec<T, 4>(*(device const packed_vec<T, 4>*)(X + base));
    vec<T, 4> v;
    FV2_UNROLL for (uint u = 0; u < 4; u++) {
        const bool in = (alongk ? o : o + u) < no && (alongk ? k + u : k) < nk;
        const T x = X[in ? base + u * step : 0u];
        v[u] = in ? x : T(0);
    }
    return v;
}

template <typename T>
inline void fv2_put4(threadgroup T* p, vec<T, 4> v, uint step) {
    if (step == 1) *(threadgroup vec<T, 4>*)p = v;
    else FV2_UNROLL for (uint u = 0; u < 4; u++) p[u * step] = v[u];
}

// One C tile at (row0, col0), computed by SY x SX simdgroups of P x Q accumulators each.
// TA / TB: A / B is a transposed view (unit row stride), so its chunks run along N / M instead of K.
// AL: the host guarantees N % TN == M % TM == K % TK == 0, unit stride along every chunk axis and
// sc[1] == 1, so no load or store is bounds-checked.
// U is the output type: T for the GEMM, float for split-K partials.
template <typename T, typename U, uint SY, uint SX, uint P, uint Q, uint TK, bool TA, bool TB, bool AL>
inline void fv2_tile(device U* C, device const T* A, device const T* B, uint n, uint kk, uint m,
                     constant size_m* sa, constant size_m* sb, uint sc0, uint sc1, threadgroup float* smem,
                     uint row0, uint col0, uint lid, uint sig, uint lane) {
    constexpr uint TN = SY * P * 8, TM = SX * Q * 8, NT = SX * SY * 32;
    constexpr uint ASZ = TN * TK, BSZ = TK * TM, BUF = ASZ + BSZ, EA = ASZ / 4 / NT, EB = BSZ / 4 / NT;
    if (row0 >= n || col0 >= m) return;
    const uint sa0 = sa[0], sa1 = sa[1], sb0 = sb[0], sb1 = sb[1];
    // Chunks run along the unit-stride axis: K for a row-major A or a transposed B.
    constexpr bool ak = !TA, bk = TB;
    const uint ktiles = (kk + TK - 1) / TK;
    // K-tiles that every thread can load 4-wide and unchecked.
    const uint kfast = AL || (row0 + TN <= n && col0 + TM <= m && (ak ? sa1 : sa0) == 1 && (bk ? sb0 : sb1) == 1) ? kk / TK : 0;
    threadgroup T* tiles = (threadgroup T*)smem;

    // Chunk e of this thread: element (o, k) of the tile, its offset in the source and in the tile
    // (A tile is [n][k], B tile is [k][m]).
    uint ao[EA], akk[EA], ab[EA], at[EA], bo[EB], bkk[EB], bb[EB], bt[EB];
    FV2_UNROLL for (uint e = 0; e < EA; e++) {
        const uint i = lid + e * NT;
        const uint o = ak ? i / (TK / 4) : (i % (TN / 4)) * 4, k = ak ? (i % (TK / 4)) * 4 : i / (TN / 4);
        ao[e] = row0 + o; akk[e] = k; ab[e] = (row0 + o) * sa0 + k * sa1; at[e] = o * TK + k;
    }
    FV2_UNROLL for (uint e = 0; e < EB; e++) {
        const uint i = lid + e * NT;
        const uint o = bk ? i / (TK / 4) : (i % (TM / 4)) * 4, k = bk ? (i % (TK / 4)) * 4 : i / (TM / 4);
        bo[e] = col0 + o; bkk[e] = k; bb[e] = k * sb0 + (col0 + o) * sb1; bt[e] = ASZ + k * TM + o;
    }
    const uint as = ak ? 1 : TK, bs = bk ? TM : 1;

    simdgroup_matrix<float, 8, 8> acc[P][Q];
    FV2_UNROLL for (uint p = 0; p < P; p++)
        FV2_UNROLL for (uint q = 0; q < Q; q++) acc[p][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    vec<T, 4> va[EA], vb[EB];
    if constexpr (AL) {
        FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = vec<T, 4>(*(device const packed_vec<T, 4>*)(A + ab[e]));
        FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = vec<T, 4>(*(device const packed_vec<T, 4>*)(B + bb[e]));
    } else {
        FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = fv2_load4<T>(A, ab[e], ao[e], akk[e], n, kk, sa0, sa1, ak);
        FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = fv2_load4<T>(B, bb[e], bo[e], bkk[e], m, kk, sb1, sb0, bk);
    }
    FV2_UNROLL for (uint e = 0; e < EA; e++) fv2_put4<T>(tiles + at[e], va[e], as);
    FV2_UNROLL for (uint e = 0; e < EB; e++) fv2_put4<T>(tiles + bt[e], vb[e], bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sx = sig % SX, sy = sig / SX;
    uint cur = 0;
    for (uint t = 0; t < ktiles; t++) {
        const uint k0 = (t + 1) * TK;
        const bool more = t + 1 < ktiles;
        // The next K-tile's global loads are in flight during the multiply.
        device const T* An = A + k0 * sa1;
        device const T* Bn = B + k0 * sb0;
        if (t + 1 < kfast) {
            FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = vec<T, 4>(*(device const packed_vec<T, 4>*)(An + ab[e]));
            FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = vec<T, 4>(*(device const packed_vec<T, 4>*)(Bn + bb[e]));
        } else if (more) {
            FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = fv2_load4<T>(An, ab[e], ao[e], k0 + akk[e], n, kk, sa0, sa1, ak);
            FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = fv2_load4<T>(Bn, bb[e], bo[e], k0 + bkk[e], m, kk, sb1, sb0, bk);
        }
        threadgroup const T* At = tiles + cur * BUF + sy * P * 8 * TK;
        threadgroup const T* Bt = tiles + cur * BUF + ASZ + sx * Q * 8;
        FV2_UNROLL for (uint j = 0; j < TK; j += 8) {
            simdgroup_matrix<T, 8, 8> a[P], b;
            FV2_UNROLL for (uint p = 0; p < P; p++) simdgroup_load(a[p], At + p * 8 * TK + j, TK);
            FV2_UNROLL for (uint q = 0; q < Q; q++) {
                simdgroup_load(b, Bt + j * TM + q * 8, TM);
                FV2_UNROLL for (uint p = 0; p < P; p++) simdgroup_multiply_accumulate(acc[p][q], a[p], b, acc[p][q]);
            }
        }
        if (more) {
            threadgroup T* nb = tiles + (cur ^ 1) * BUF;
            FV2_UNROLL for (uint e = 0; e < EA; e++) fv2_put4<T>(nb + at[e], va[e], as);
            FV2_UNROLL for (uint e = 0; e < EB; e++) fv2_put4<T>(nb + bt[e], vb[e], bs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1;
    }

    // The last barrier retired every tile read, so smem is free to hold the output blocks.
    // Each simdgroup stages its block, then every thread writes W contiguous elements of one row.
    constexpr uint BW = Q * 8, W = 2 * P * Q;
    threadgroup float* stage = smem + sig * (P * 8 * BW);
    FV2_UNROLL for (uint p = 0; p < P; p++)
        FV2_UNROLL for (uint q = 0; q < Q; q++) simdgroup_store(acc[p][q], stage + p * 8 * BW + q * 8, BW);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = row0 + sy * P * 8 + lane * W / BW, c = col0 + sx * BW + lane * W % BW;
    if (!AL && r >= n) return;
    FV2_UNROLL for (uint u = 0; u < W; u += 4) {
        const float4 v = *(threadgroup const float4*)(stage + lane * W + u);
        if (AL || (sc1 == 1 && c + u + 3 < m)) *(device packed_vec<U, 4>*)(C + r * sc0 + c + u) = vec<U, 4>(v);
        else FV2_UNROLL for (uint x = 0; x < 4; x++)
            if (c + u + x < m) C[r * sc0 + (c + u + x) * sc1] = U(v[x]);
    }
}

// CFG picks the tile config of the dispatch table (host mirror: kGemmConfigs in matrix::gemm):
//   0: 32x32 tile, 1 simdgroup (32 threads), 4x4 accumulators, TK 8
//   1: 32x32 tile, 4 simdgroups (128 threads), 2x2 accumulators each, TK 16
//   2: 64x64 tile, 4 simdgroups (128 threads), 4x4 accumulators each, TK 16
template <typename T, uint CFG, bool TA, bool TB, bool AL>
[[kernel]] void fable_v2_gemm(device T* C [[buffer(0)]], device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                              constant int& N [[buffer(3)]], constant int& K [[buffer(4)]], constant int& M [[buffer(5)]],
                              constant size_m* sa [[buffer(6)]], constant size_m* sb [[buffer(7)]], constant size_m* sc [[buffer(8)]],
                              uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                              uint sig [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SY = CFG == 0 ? 1 : 2, SX = SY, P = CFG == 1 ? 2 : 4, Q = P, TK = CFG == 0 ? 8 : 16;
    constexpr uint TN = SY * P * 8, TM = SX * Q * 8;
    // Two [A tile | B tile] buffers of T during the K loop, then the float output blocks; sized per config,
    // since declaring more threadgroup memory than a config uses costs occupancy.
    constexpr uint KLOOP = 2 * (TN * TK + TK * TM) * sizeof(T) / sizeof(float);
    threadgroup float smem[KLOOP > TN * TM ? KLOOP : TN * TM];
    const uint n = N, m = M;
    const uint swz = n > 7 * TN ? 3 : 0;   // fewer than 8 row tiles: plain grid, no empty threadgroups
    const uint row0 = ((tgp.y << swz) | (tgp.x & ((1u << swz) - 1))) * TN, col0 = (tgp.x >> swz) * TM;
    fv2_tile<T, T, SY, SX, P, Q, TK, TA, TB, AL>(C, A, B, n, K, m, sa, sb, sc[0], sc[1], smem, row0, col0, lid, sig, lane);
}

// Fable split-K and GEMV: companions to fable_v2_gemm in the dispatch table, for C[N x M] = A[N x K] * B[K x M], strided.
// Buffers: 0:C 1:A 2:B 3:N 4:K 5:M (constant int&) 6:sa 7:sb 8:sc (constant uint*, {row, col} strides in elements).
// Split-K only: 9: float scratch of S * N * M floats (contents ignored), 10: KC (constant uint&, K elements per split).
//
// DISPATCH (64-bit host arithmetic; serial compute encoder; both kernels need 32-wide simdgroups)
// GEMV, GemmGemvGPU_<id>: one dispatch, when min(N, M) <= 4 && (K >= 128 || max(N, M) >= 16384).
//   al = N >= M, L = max(N, M), s = min(N, M), (xo, xk) = al ? (sa[0], sa[1]) : (sb[1], sb[0])
//   dot    = xk == 1 || xo != 1                      (the matrix is contiguous along K; else along the output)
//   lpr    = clamp(pow2ceil(ceil(K / 32)), 1, 32)    (dot: lanes sharing one output's K)
//   groups = dot ? ceil(L * lpr / 32) : ceil(L / 16)
//   target = dot ? 2048 / sizeof(T) : (1024 / sizeof(T)) * min(s, 2)
//   SG     = clamp(ceil(target / groups), 1, min(dot ? (lpr == 32 ? 32 : 1) : 8, ceil(K / 128)))
//   threadgroups (groups, 1, 1), threadsPerThreadgroup (32 * SG, 1, 1)
// Split-K, two dispatches, when min(N, M) > 4 && tiles <= 256 && K >= max(512, 8 * tiles),
// tiles = ceil(N / 32) * ceil(M / 32).
//   S0 = clamp(ceil(512 / tiles), 1, K / clamp(K / 16, 64, 256)), KC = roundup16(ceil(K / S0)), S = ceil(K / KC)
//   1. GemmSplitKGPU_<id>_<TA><TB>: threadgroups (ceil(M / 32), ceil(N / 32), S), threadsPerThreadgroup (128, 1, 1)
//   2. GemmSplitKReduceGPU_<id>: threadgroups (ceil(N * M / 256), 1, 1),       threadsPerThreadgroup (256, 1, 1)
//   Same bindings for both; the serial encoder orders them. (A concurrent encoder would need a buffer-scope
//   memory barrier between them and a scratch buffer per multiply in flight.)
// Deterministic: every sum has a fixed order (split order in the reduce, fixed shuffle trees in GEMV); no atomics.

// Split-K pass 1: threadgroup (x, y, z) computes the 32x32 C tile (y, x) over the K range [z * KC, (z + 1) * KC)
// into the float partial P[z][N][M].
template <typename T, bool TA, bool TB>
[[kernel]] void fable_splitk(device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                             constant int& N [[buffer(3)]], constant int& K [[buffer(4)]], constant int& M [[buffer(5)]],
                             constant size_m* sa [[buffer(6)]], constant size_m* sb [[buffer(7)]],
                             device float* P [[buffer(9)]], constant uint& KC [[buffer(10)]],
                             uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                             uint sig [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Two [A tile | B tile] buffers of T, then the float output blocks; no larger than that needs.
    threadgroup float smem[512 * sizeof(T)];
    const uint n = N, m = M, k0 = tgp.z * KC;
    fv2_tile<T, float, 2, 2, 2, 2, 16, TA, TB, false>(P + tgp.z * n * m, A + k0 * sa[1], B + k0 * sb[0], n, min(KC, uint(K) - k0), m,
                                       sa, sb, m, 1, smem, tgp.y * 32, tgp.x * 32, lid, sig, lane);
}

// Split-K pass 2: thread i sums element i of every partial in split order and casts to T.
template <typename T>
[[kernel]] void fable_splitk_reduce(device T* C [[buffer(0)]], constant int& N [[buffer(3)]], constant int& K [[buffer(4)]],
                                    constant int& M [[buffer(5)]], constant size_m* sc [[buffer(8)]],
                                    device const float* P [[buffer(9)]], constant uint& KC [[buffer(10)]],
                                    uint i [[thread_position_in_grid]]) {
    const uint m = M, nm = uint(N) * m, splits = (uint(K) + KC - 1) / KC;
    if (i >= nm) return;
    float s = 0;
    for (uint z = 0; z < splits; z++) s += P[z * nm + i];
    C[(i / m) * sc[0] + (i % m) * sc[1]] = T(s);
}

// Four elements `step` apart, the first `valid` of them in bounds (the rest read as zero).
template <typename T>
inline float4 fsg_load4(device const T* p, uint step, uint valid) {
    if (step == 1 && valid == 4) return float4(*(device const packed_vec<T, 4>*)p);
    float4 v = 0;
    FV2_UNROLL for (uint u = 0; u < 4; u++)
        if (u < valid) v[u] = float(p[u * step]);
    return v;
}

// One 4-wide chunk of X along K against the s vectors.
//   cols: acc[j] += X[k .. k + 4) * V[k .. k + 4, j]
//   rows (V's rows are contiguous): acc[u] += X[k + u] * V[k + u, 0 .. 4); wide when 4 elements of each row are readable.
template <typename T>
inline void fsg_dot4(thread float4* acc, device const T* x, device const T* v, uint xk, uint vk, uint vj, uint s,
                     uint valid, bool rows, bool wide) {
    const float4 xv = fsg_load4<T>(x, xk, valid);
    FV2_UNROLL for (uint i = 0; i < 4; i++)
        if (rows) {
            if (i < valid) acc[i] += xv[i] * fsg_load4<T>(v + i * vk, 1, wide ? 4 : s);
        } else if (i < s) acc[i] += xv * fsg_load4<T>(v + i * vj, vk, valid);
}

// GEMV: the matrix X is A when N >= M, else B; the other operand holds s = min(N, M) <= 4 vectors and the
// output has L = max(N, M) long-axis elements o. The SG simdgroups of a threadgroup split K.
//   dot  (X contiguous along K): lanes interleave 4-wide chunks of one output's K; 32 / lpr outputs per simdgroup.
//   axpy (X contiguous along o): one threadgroup per 16 o; the lanes interleave rows k, 16 elements each.
template <typename T>
[[kernel]] void fable_gemv(device T* C [[buffer(0)]], device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                           constant int& N [[buffer(3)]], constant int& K [[buffer(4)]], constant int& M [[buffer(5)]],
                           constant size_m* sa [[buffer(6)]], constant size_m* sb [[buffer(7)]], constant size_m* sc [[buffer(8)]],
                           uint tg [[threadgroup_position_in_grid]], uint sig [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint SG [[simdgroups_per_threadgroup]]) {
    threadgroup float4 smem[128];   // [simdgroup][vector][4 chunks]; going past 4 KB halves the read bandwidth
    const uint n = N, m = M, kk = K;
    const bool al = n >= m;
    device const T* X = al ? A : B;
    device const T* V = al ? B : A;
    const uint L = al ? n : m, s = al ? m : n;
    const uint xo = al ? sa[0] : sb[1], xk = al ? sa[1] : sb[0], vk = al ? sb[0] : sa[1], vj = al ? sb[1] : sa[0];
    const uint co = al ? sc[0] : sc[1], cj = al ? sc[1] : sc[0];
    if (xk == 1 || xo != 1) {
        // lpr lanes interleave one row's K; a short K puts 32 / lpr rows in each simdgroup.
        const uint lpr = clamp(1u << (32 - clz((kk + 31) / 32 - 1)), 1u, 32u), row = (tg * 32 + lane) / lpr;
        const uint kseg = (kk + SG * lpr * 4 - 1) / (SG * lpr * 4) * (lpr * 4), kend = row < L ? min(kk, (sig + 1) * kseg) : 0;
        const bool rows = s > 1 && vj == 1 && vk != 1;
        const uint kwide = min(kend, rows && s < 4 ? kk - 1 : kk);   // the last row of V has nothing after it
        device const T* x = X + row * xo;
        float4 acc[4] = {float4(0), float4(0), float4(0), float4(0)};
        uint k = sig * kseg + lane % lpr * 4;
        for (; k + 4 <= kwide; k += lpr * 4) fsg_dot4<T>(acc, x + k * xk, V + k * vk, xk, vk, vj, s, 4, rows, true);
        if (k < kend) fsg_dot4<T>(acc, x + k * xk, V + k * vk, xk, vk, vj, s, min(4u, kend - k), rows, false);
        float4 r;
        FV2_UNROLL for (uint j = 0; j < 4; j++)
            r[j] = rows ? (acc[0][j] + acc[1][j]) + (acc[2][j] + acc[3][j]) : (acc[j].x + acc[j].y) + (acc[j].z + acc[j].w);
        FV2_UNROLL for (ushort b = 1; b < 32; b <<= 1)
            if (b < lpr) r += simd_shuffle_xor(r, b);
        const uint slot = lane / lpr, per = 32 / lpr;
        if (lane % lpr == 0) smem[sig * per + slot] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sig != 0 || lane % lpr != 0 || row >= L) return;
        float4 t = 0;
        for (uint g = 0; g < SG; g++) t += smem[g * per + slot];
        FV2_UNROLL for (uint j = 0; j < 4; j++)
            if (j < s) C[row * co + j * cj] = T(t[j]);
    } else {
        // Lane l takes vector l % sp of row slot l / sp. A thread holds 4 accumulators and 8 loaded chunks:
        // a larger register footprint (more vectors per lane) costs more than reading each row once per vector.
        const uint sp = s == 3 ? 4 : s, rows = 32 / sp, j = lane % sp;
        const uint o = tg * 16, kseg = (kk + SG * rows - 1) / (SG * rows) * rows, kend = min(kk, (sig + 1) * kseg);
        uint valid[4];
        float4 acc[4];
        FV2_UNROLL for (uint w = 0; w < 4; w++) {
            valid[w] = min(4u, max(L, o + w * 4) - (o + w * 4));
            acc[w] = 0;
        }
        // Two rows per iteration, so their cache misses overlap.
        if (j < s) for (uint k = sig * kseg + lane / sp; k < kend; k += 2 * rows) {
            float4 xv[2][4];
            FV2_UNROLL for (uint u = 0; u < 2; u++)
                FV2_UNROLL for (uint w = 0; w < 4; w++)
                    xv[u][w] = fsg_load4<T>(X + min(k + u * rows, kend - 1) * xk + o + w * 4, 1, valid[w]);
            FV2_UNROLL for (uint u = 0; u < 2; u++) {
                const float v = k + u * rows < kend ? float(V[(k + u * rows) * vk + j * vj]) : 0.0f;
                FV2_UNROLL for (uint w = 0; w < 4; w++) acc[w] += xv[u][w] * v;
            }
        }
        FV2_UNROLL for (uint w = 0; w < 4; w++) {
            FV2_UNROLL for (ushort b = 1; b < 32; b <<= 1)
                if (b >= sp) acc[w] += simd_shuffle_xor(acc[w], b);
            if (lane < s) smem[(sig * s + lane) * 4 + w] = acc[w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sig != 0 || lane >= s * 4) return;
        const uint w = lane % 4, c = o + w * 4;
        float4 r = 0;
        for (uint g = 0; g < SG; g++) r += smem[(g * s + lane / 4) * 4 + w];
        if (co == 1 && valid[w] == 4) *(device packed_vec<T, 4>*)(C + c + lane / 4 * cj) = vec<T, 4>(r);
        else FV2_UNROLL for (uint u = 0; u < 4; u++)
            if (u < valid[w]) C[(c + u) * co + lane / 4 * cj] = T(r[u]);
    }
}

// Host name GemmPrevGPU_<dtype>_<cfg><TA><TB><AL>, e.g. GemmPrevGPU_0_2101 = float, 64x64, A transposed, aligned.
#define FV2_INST(T, TC, CFG, TA, TB, AL) \
    instantiate_kernel("GemmPrevGPU_" #TC "_" #CFG #TA #TB #AL, fable_v2_gemm, T, CFG, TA, TB, AL)
#define FV2_INST_AL(T, TC, CFG, TA, TB) FV2_INST(T, TC, CFG, TA, TB, 0) FV2_INST(T, TC, CFG, TA, TB, 1)
#define FV2_INST_CFG(T, TC, CFG) \
    FV2_INST_AL(T, TC, CFG, 0, 0) FV2_INST_AL(T, TC, CFG, 0, 1) FV2_INST_AL(T, TC, CFG, 1, 0) FV2_INST_AL(T, TC, CFG, 1, 1)
#define FV2_INST_TYPE(T, TC) FV2_INST_CFG(T, TC, 0) FV2_INST_CFG(T, TC, 1) FV2_INST_CFG(T, TC, 2)
FV2_INST_TYPE(float, 0)
FV2_INST_TYPE(half, 1)
FV2_INST_TYPE(bfloat, 10)

// Split-K pass 1 GemmPrevSplitKGPU_<dtype>_<TA><TB>, its reduce GemmPrevSplitKReduceGPU_<dtype>, GEMV GemmPrevGemvGPU_<dtype>.
#define FSG_INST(T, TC) \
    instantiate_kernel("GemmPrevSplitKGPU_" #TC "_00", fable_splitk, T, false, false) \
    instantiate_kernel("GemmPrevSplitKGPU_" #TC "_01", fable_splitk, T, false, true) \
    instantiate_kernel("GemmPrevSplitKGPU_" #TC "_10", fable_splitk, T, true, false) \
    instantiate_kernel("GemmPrevSplitKGPU_" #TC "_11", fable_splitk, T, true, true) \
    instantiate_kernel("GemmPrevSplitKReduceGPU_" #TC, fable_splitk_reduce, T) \
    instantiate_kernel("GemmPrevGemvGPU_" #TC, fable_gemv, T)
FSG_INST(float, 0)
FSG_INST(half, 1)
FSG_INST(bfloat, 10)

} // namespace gemm_prev
