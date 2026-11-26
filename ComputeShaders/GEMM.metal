//
//  GEMM.metal
//  AdityaIntelligenceProMax
//
//  Created by Aditya Dudeja on 30/10/26.
//

#include <metal_stdlib>
#include "Utils.h"

using namespace metal;

/* old kernels: col_tiled_matmul (GemmGPU_* before Fable V2), v8_matmul
//constant constexpr ushort TileM = 64;
//constant constexpr ushort TileN = 32;
//constant constexpr ushort TileK = 32;
//
//constant constexpr ushort SimdSx = 2;
//constant constexpr ushort SimdSy = 2;
//
//constant constexpr ushort MatProdSx = TileM / (SimdSx * 8);
//constant constexpr ushort MatProdSy = TileN / (SimdSy * 8);
//
//struct GEMM_param {
//    int M;
//    int N;
//    int K;
//};
//
//[[kernel]] void gemm_(device float* C [[buffer(0)]], device const float* A [[buffer(1)]], device const float* B [[buffer(2)]], constant GEMM_param& param [[buffer(3)]], threadgroup float* tb,
//                 uint2 group [[thread_position_in_grid]], ushort simdId [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]]) {
//    uint tileRow = group.y * TileM;
//    uint tileCol = group.x * TileN;
//    uint sx = simdId % SimdSx;
//    uint sy = simdId / SimdSx;
//    
//    uint simdRow = tileRow + sx * MatProdSx * 8;
//    ushort simdColInTile = sy * MatProdSy * 8;
//    
//    simdgroup_float8x8 acc[MatProdSx][MatProdSy];
//    
//    for (uint16_t i = 0; i < MatProdSx; i++)
//        for (uint16_t j = 0; j < MatProdSy; j++)
//            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
//    
//    
//    
//    
//}


[[kernel]] void naive_matmul(device float* C, device float* A, device float* B, constant int& N, constant int& K, constant int& M, constant size_m* sa,
                             constant size_m* sb, constant size_m* sc, uint2 gid [[thread_position_in_grid]]) {
    
    float acc = 0;
    for (int i = 0; i < K; i++) {
        acc += A[gid.y * sa[0] + i * sa[1]] * B[i * sb[0] + gid.x * sb[1]];
    }
    C[gid.y * sc[0] + gid.x * sc[1]] = acc;
}


constant constexpr int SimdSx = 2;
constant constexpr int SimdSy = 4;

constant constexpr int TILE_K = 32; // chunk of column of B to read of
constant constexpr int R = 8 * SimdSx; // number of elemnts along a col of C one thread is responisble for
constant constexpr int S = 8 * SimdSy; // number of elemnts along a row of C one thread is responisble for

constant constexpr int TILE_N = 64; // no of rows a thread group is responsible for
constant constexpr int TILE_M = 64; // no of rows a thread group is responsible for

constant constexpr int P = TILE_N / (SimdSy * 8);
constant constexpr int Q = TILE_M / (SimdSx * 8);

constant constexpr int THREADS_PER_THREAD_GROUP = SimdSx * SimdSy * 32;

template <typename T>
[[kernel]] void col_tiled_matmul(device T* C [[buffer(0)]], device T* A [[buffer(1)]], device T* B [[buffer(2)]], constant int& N [[buffer(3)]], constant int& K [[buffer(4)]], constant int& M [[buffer(5)]], constant size_m* sa [[buffer(6)]],
                                 constant size_m* sb [[buffer(7)]], constant size_m* sc [[buffer(8)]], uint2 tid [[threadgroup_position_in_grid]], uint2 tig [[thread_position_in_threadgroup]], uint sig [[simdgroup_index_in_threadgroup]], uint sis [[thread_index_in_simdgroup]]  ) {
    
    threadgroup T B_col_tile[TILE_K][TILE_M];
    threadgroup T A_col_tile[TILE_N][TILE_K];
    uint sx = sig % SimdSx;
    uint sy = sig / SimdSx;
    
    simdgroup_matrix<T, 8> acc[P][Q];
    for (uint16_t i = 0; i < P; i++)
        for (uint16_t j = 0; j < Q; j++)
            acc[i][j] = make_filled_simdgroup_matrix<T, 8, 8>(0);
    
    for (int k = 0; k < K; k += TILE_K) {
        for (int i = tig.x; i < TILE_K * TILE_M; i+=THREADS_PER_THREAD_GROUP ) {
            int col = i % TILE_M;
            int row = i / TILE_M;
            
            if ((k + row) >= K || (TILE_M*tid.x + col) >= M) B_col_tile[row][col] = 0;
            else B_col_tile[row][col] = B[(k + row) * sb[0] + (TILE_M*tid.x + col) * sb[1]];
        }
        
        for (int i = tig.x; i < TILE_K * TILE_N; i+= THREADS_PER_THREAD_GROUP) {
            int col = i % TILE_K;
            int row = i / TILE_K;
            
            if ((k + col) >= K || (TILE_N * tid.y + row) >= N) A_col_tile[row][col] = 0;
            else A_col_tile[row][col] = A[(TILE_N * tid.y + row) * sa[0] + (k+col) * sa[1]];
        }
        
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<T, 8> a[P];
        simdgroup_matrix<T, 8> b[Q];
        
        // Cshape [SimdSy, P, 8, SimdSx, Q, 8];
        // index [Sy, p, 0, Sx, q, 0]
        
        // Atile shape = [SimdSy, P, 8, TileK/8, 8]
        // Btile shape = [TileK/8, 8, SimdSx, Q, 8]
        
        for (int j = 0; j < TILE_K / 8; j++) {
            for (int p = 0; p < P; p+=1) {
                simdgroup_load(a[p], &(A_col_tile[sy * P * 8 + p*8][8 * j]), TILE_K);
            }
            for (int q = 0; q < Q; q+=1) {
                simdgroup_load(b[q], &(B_col_tile[8 * j][sx*Q*8+ q*8 + 0]), TILE_M);
                
            }
            for (int p = 0; p < P; p+=1) {
                for (int q = 0; q < Q; q+=1) {
                    simdgroup_multiply_accumulate(acc[p][q], a[p], b[q], acc[p][q]);
                }
            }
        }
        
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    threadgroup T stage[SimdSx * SimdSy][8][8];
    
    for (int p = 0; p < P; p++) {
        for (int q = 0; q < Q; q++) {
            uint row = TILE_N * tid.y + (sy*P + p) * 8;
            uint col = TILE_M * tid.x + (sx*Q + q) * 8;
            if (row+8 <= N && col+8 <= M) {
                simdgroup_store(acc[p][q], C + row * sc[0] + col * sc[1], sc[0]);
            } else {
                simdgroup_store(acc[p][q], &stage[sig][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = sis; i < 64; i+=32) {
                    int c = i % 8;
                    int r = i / 8;
                    if (row+r < N && col+c < M)
                    C[(row+r) * sc[0] + (col+c) * sc[1]] = stage[sig][r][c];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// v8: v7 with 8 simdgroups x 8 fragments (2x4 simdgroups on the 64x64 tile), K-tiles of 16,
// global loads staged through registers and double-buffered (one barrier per K-tile), and
// 4-wide loads without bounds checks on full interior tiles with unit column stride.
namespace v8 {
constant constexpr int SX = 2, SY = 4;
constant constexpr int TN = 64, TM = 64, TK = 16;
constant constexpr int P = TN / (SY * 8), Q = TM / (SX * 8);
constant constexpr int THREADS = SX * SY * 32;
constant constexpr int ASZ = TN * TK, BSZ = TK * TM;
}

// Thread lid owns 4-element chunks lid, lid + THREADS, ... of a tile with COLS columns.
// Both paths use the same element order, so one store serves both.
template <typename T, int COLS, int E>
inline void v8_load(thread T* v, device const T* X, int r0, int c0, int nr, int nc,
                    size_m s0, size_m s1, uint lid, bool fast) {
    for (int t = 0; t < E / 4; t++) {
        const int i = lid + t * v8::THREADS, r = i / (COLS / 4), c = (i % (COLS / 4)) * 4;
        if (fast) {
            const vec<T, 4> x = vec<T, 4>(*(device const packed_vec<T, 4>*)(X + (r0 + r) * s0 + c0 + c));
            for (int u = 0; u < 4; u++) v[4 * t + u] = x[u];
        } else {
            for (int u = 0; u < 4; u++) {
                const int gr = r0 + r, gc = c0 + c + u;
                v[4 * t + u] = (gr < nr && gc < nc) ? X[gr * s0 + gc * s1] : T(0);
            }
        }
    }
}

template <typename T, int COLS, int E>
inline void v8_store(threadgroup T* tile, thread const T* v, uint lid) {
    for (int t = 0; t < E / 4; t++) {
        const int i = lid + t * v8::THREADS, r = i / (COLS / 4), c = (i % (COLS / 4)) * 4;
        *(threadgroup vec<T, 4>*)(tile + r * COLS + c) = vec<T, 4>(v[4 * t], v[4 * t + 1], v[4 * t + 2], v[4 * t + 3]);
    }
}

template <typename T>
[[kernel]] void v8_matmul(device T* C [[buffer(0)]], device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                          constant int& N [[buffer(3)]], constant int& K [[buffer(4)]], constant int& M [[buffer(5)]],
                          constant size_m* sa [[buffer(6)]], constant size_m* sb [[buffer(7)]], constant size_m* sc [[buffer(8)]],
                          uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                          uint sig [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int SX = v8::SX, TN = v8::TN, TM = v8::TM, TK = v8::TK, P = v8::P, Q = v8::Q;
    constexpr int ASZ = v8::ASZ, BSZ = v8::BSZ;
    constexpr int EA = ASZ / v8::THREADS, EB = BSZ / v8::THREADS;
    threadgroup T smem[2 * (ASZ + BSZ)];   // two [A tile | B tile] buffers; the edge stage reuses it at the end

    const uint sx = sig % SX, sy = sig / SX;
    const int row0 = tgp.y * TN, col0 = tgp.x * TM;
    const bool full_tile = sa[1] == 1 && sb[1] == 1 && row0 + TN <= N && col0 + TM <= M;

    simdgroup_matrix<T, 8> acc[P][Q];
    for (int p = 0; p < P; p++)
        for (int q = 0; q < Q; q++)
            acc[p][q] = make_filled_simdgroup_matrix<T, 8, 8>(0);

    T va[EA], vb[EB];
    bool fast = full_tile && TK <= K;
    v8_load<T, TK, EA>(va, A, row0, 0, N, K, sa[0], sa[1], lid, fast);
    v8_load<T, TM, EB>(vb, B, 0, col0, K, M, sb[0], sb[1], lid, fast);
    v8_store<T, TK, EA>(smem, va, lid);
    v8_store<T, TM, EB>(smem + ASZ, vb, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur = 0;
    for (int k = 0; k < K; k += TK) {
        const bool more = k + TK < K;
        if (more) {   // next K-tile's global loads are in flight while this one is multiplied
            fast = full_tile && k + 2 * TK <= K;
            v8_load<T, TK, EA>(va, A, row0, k + TK, N, K, sa[0], sa[1], lid, fast);
            v8_load<T, TM, EB>(vb, B, k + TK, col0, K, M, sb[0], sb[1], lid, fast);
        }
        threadgroup const T* At = smem + cur * (ASZ + BSZ);
        threadgroup const T* Bt = At + ASZ;
        for (int j = 0; j < TK / 8; j++) {
            simdgroup_matrix<T, 8> a[P], b[Q];
            for (int p = 0; p < P; p++) simdgroup_load(a[p], At + (sy * P + p) * 8 * TK + j * 8, TK);
            for (int q = 0; q < Q; q++) simdgroup_load(b[q], Bt + j * 8 * TM + (sx * Q + q) * 8, TM);
            for (int p = 0; p < P; p++)
                for (int q = 0; q < Q; q++)
                    simdgroup_multiply_accumulate(acc[p][q], a[p], b[q], acc[p][q]);
        }
        if (more) {
            v8_store<T, TK, EA>(smem + (cur ^ 1) * (ASZ + BSZ), va, lid);
            v8_store<T, TM, EB>(smem + (cur ^ 1) * (ASZ + BSZ) + ASZ, vb, lid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1;
    }

    threadgroup T* stage = smem + sig * 64;
    for (int p = 0; p < P; p++) {
        for (int q = 0; q < Q; q++) {
            const uint row = row0 + (sy * P + p) * 8;
            const uint col = col0 + (sx * Q + q) * 8;
            if (row + 8 <= (uint)N && col + 8 <= (uint)M) {
                simdgroup_store(acc[p][q], C + row * sc[0] + col * sc[1], sc[0]);
            } else {
                simdgroup_store(acc[p][q], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < 64; i += 32) {
                    const uint r = i / 8, c = i % 8;
                    if (row + r < (uint)N && col + c < (uint)M)
                        C[(row + r) * sc[0] + (col + c) * sc[1]] = stage[i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
*/

// New version (Fable V4): C[N x M] = A[N x K] * B[K x M], strided, for Apple Silicon (simdgroup_matrix).
// Buffers: 0:C 1:A 2:B 3:GemmParams (shape and {row, col} strides in elements).
//
// DISPATCH (one dispatchThreadgroups call; 64-bit host arithmetic), kernel GemmGPU_<dtype>_<cfg><TA><TB><AL>:
//   tiles = ceil(N / 32) * ceil(M / 32), es = sizeof(T)
//   cfg   = tiles <= (es == 2 ? 576 : 400) ? 1 : (es == 2 || tiles <= 2304 || K < 256) ? 2 : 0
//   threadsPerThreadgroup = cfg 0: 32, cfg 1: 128, cfg 2: 64;  TK = cfg 0: 8, else es == 4 ? 16 : 32
//   TA = sa[1] != 1 && sa[0] == 1, TB = sb[1] != 1 && sb[0] == 1
//   AL = N % 32 == 0 && M % 32 == 0 && K % TK == 0 && sc[1] == 1 && (TA || sa[1] == 1) && (TB || sb[1] == 1)
//        && (es == 4 || ((TA || (sa[0] even && A's byte offset % 4 == 0)) && (TB || (sb[0] even && B's byte offset % 4 == 0))))
//   swz = ceil(N / 32) >= 8 ? 3 : 0
//   threadgroups = (ceil(M / 32) << swz, (ceil(N / 32) + (1 << swz) - 1) >> swz, 1)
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
// V3 (changes from V2)
//   * Aligned kernels move an untransposed operand device -> threadgroup as raw 16-byte words (8 halves per
//     load), which halves the load and store count for half and bfloat.
//   * A tile hanging over the bottom or right edge slides back inside the matrix and stores only its own
//     rows and columns, so ragged N and M load like interior tiles; only the K tail is bounds-checked.
//   * Table: cfg 2 is now 32x32 with 2 simdgroups of 4x2 accumulators; K-tiles are 32 for 2-byte types.
//   * One parameter buffer (GemmParams) instead of six, and *FCGPU_* twins that take the parameters as function
//     constants: every thread loads its parameters, which cost 0.4 us (one buffer) to 0.8 us (constants) per dispatch.

#define FV2_UNROLL _Pragma("clang loop unroll(full)")

// Buffer 3 of every kernel below: the shape, the {row, col} strides of A, B and C in elements, and split-K's K elements
// per split (0 elsewhere). One buffer instead of six: every thread loads these, and each extra bound buffer costs.
struct GemmParams { uint n, k, m, sa0, sa1, sb0, sb1, sc0, sc1, kc; };

// Shape specialisation, the *FCGPU_* twins of the kernels: function constants 0..9 = the GemmParams fields, set when
// the pipeline is built, so no thread loads anything (about 0.4 us per dispatch on top of the single buffer). A
// function that reads function constants can only be built through newFunctionWithName:constantValues:, so the plain
// kernels do not touch them.
constant uint fc_n [[function_constant(0)]];
constant uint fc_k [[function_constant(1)]];
constant uint fc_m [[function_constant(2)]];
constant uint fc_sa0 [[function_constant(3)]];
constant uint fc_sa1 [[function_constant(4)]];
constant uint fc_sb0 [[function_constant(5)]];
constant uint fc_sb1 [[function_constant(6)]];
constant uint fc_sc0 [[function_constant(7)]];
constant uint fc_sc1 [[function_constant(8)]];
constant uint fc_kc [[function_constant(9)]];

template <bool FC>
inline GemmParams gemm_params(constant GemmParams& p) {
    if constexpr (FC) return GemmParams{fc_n, fc_k, fc_m, fc_sa0, fc_sa1, fc_sb0, fc_sb1, fc_sc0, fc_sc1, fc_kc};
    else return p;
}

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

// A chunk held in registers between its device load and its threadgroup store: four elements, or, when RAW,
// one 16-byte word (16 / sizeof(T) elements) that is never converted.
template <typename T, bool RAW> struct fv2_chunk { typedef vec<T, 4> type; };
template <typename T> struct fv2_chunk<T, true> { typedef uint4 type; };

template <typename T, bool RAW>
inline typename fv2_chunk<T, RAW>::type fv2_get(device const T* p) {
    if constexpr (RAW) return *(device const packed_uint4*)p;
    else return vec<T, 4>(*(device const packed_vec<T, 4>*)p);
}

// A raw chunk always lands contiguous (step 1); a 4-element chunk of a transposed operand scatters.
template <typename T, bool RAW>
inline void fv2_put(threadgroup T* p, typename fv2_chunk<T, RAW>::type v, uint step) {
    if constexpr (RAW) *(threadgroup uint4*)p = v;
    else if (step == 1) *(threadgroup vec<T, 4>*)p = v;
    else FV2_UNROLL for (uint u = 0; u < 4; u++) p[u * step] = v[u];
}

// One C tile at (orow, ocol), computed by SY x SX simdgroups of P x Q accumulators each.
// TA / TB: A / B is a transposed view (unit row stride), so its chunks run along N / M instead of K.
// AL: the host guarantees N % TN == M % TM == K % TK == 0, unit stride along every chunk axis, sc[1] == 1 and,
// for 2-byte types, 4-byte-aligned chunks (see DISPATCH), so no load or store is bounds-checked.
// U is the output type: T for the GEMM, float for split-K partials.
template <typename T, typename U, uint SY, uint SX, uint P, uint Q, uint TK, bool TA, bool TB, bool AL>
inline void fv2_tile(device U* C, device const T* A, device const T* B, uint n, uint kk, uint m,
                     uint sa0, uint sa1, uint sb0, uint sb1, uint sc0, uint sc1, threadgroup float* smem,
                     uint orow, uint ocol, uint lid, uint sig, uint lane) {
    // Chunks run along the unit-stride axis: K for a row-major A or a transposed B.
    constexpr bool ak = !TA, bk = TB;
    // An aligned chunk that lands contiguous in the tile moves as one raw 16-byte word.
    constexpr bool RA = AL && ak, RB = AL && !bk;
    constexpr uint CA = RA ? 16 / sizeof(T) : 4, CB = RB ? 16 / sizeof(T) : 4;
    constexpr uint TN = SY * P * 8, TM = SX * Q * 8, NT = SX * SY * 32;
    constexpr uint ASZ = TN * TK, BSZ = TK * TM, BUF = ASZ + BSZ, EA = ASZ / CA / NT, EB = BSZ / CB / NT;
    static_assert(EA * CA * NT == ASZ && EB * CB * NT == BSZ && EA > 0 && EB > 0, "tile does not split into whole chunks per thread");
    if (orow >= n || ocol >= m) return;
    // An edge tile slides back inside the matrix: it recomputes part of its neighbour but stores only its own
    // rows and columns, so it loads like an interior tile. A matrix smaller than a tile takes checked loads.
    const bool fits = AL || (n >= TN && m >= TM);
    const uint row0 = fits ? min(orow, n - TN) : orow, col0 = fits ? min(ocol, m - TM) : ocol;
    const uint ktiles = (kk + TK - 1) / TK;
    // K-tiles that every thread can load 4-wide and unchecked.
    const uint kfast = AL || (fits && (ak ? sa1 : sa0) == 1 && (bk ? sb0 : sb1) == 1) ? kk / TK : 0;
    threadgroup T* tiles = (threadgroup T*)smem;

    // Chunk e of this thread: element (o, k) of the tile, its offset in the source and in the tile
    // (A tile is [n][k], B tile is [k][m]).
    uint ao[EA], akk[EA], ab[EA], at[EA], bo[EB], bkk[EB], bb[EB], bt[EB];
    FV2_UNROLL for (uint e = 0; e < EA; e++) {
        const uint i = lid + e * NT;
        const uint o = ak ? i / (TK / CA) : (i % (TN / CA)) * CA, k = ak ? (i % (TK / CA)) * CA : i / (TN / CA);
        ao[e] = row0 + o; akk[e] = k; ab[e] = (row0 + o) * sa0 + k * sa1; at[e] = o * TK + k;
    }
    FV2_UNROLL for (uint e = 0; e < EB; e++) {
        const uint i = lid + e * NT;
        const uint o = bk ? i / (TK / CB) : (i % (TM / CB)) * CB, k = bk ? (i % (TK / CB)) * CB : i / (TM / CB);
        bo[e] = col0 + o; bkk[e] = k; bb[e] = k * sb0 + (col0 + o) * sb1; bt[e] = ASZ + k * TM + o;
    }
    const uint as = ak ? 1 : TK, bs = bk ? TM : 1;

    simdgroup_matrix<float, 8, 8> acc[P][Q];
    FV2_UNROLL for (uint p = 0; p < P; p++)
        FV2_UNROLL for (uint q = 0; q < Q; q++) acc[p][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    typename fv2_chunk<T, RA>::type va[EA];
    typename fv2_chunk<T, RB>::type vb[EB];
    if constexpr (AL) {
        FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = fv2_get<T, RA>(A + ab[e]);
        FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = fv2_get<T, RB>(B + bb[e]);
    } else {
        FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = fv2_load4<T>(A, ab[e], ao[e], akk[e], n, kk, sa0, sa1, ak);
        FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = fv2_load4<T>(B, bb[e], bo[e], bkk[e], m, kk, sb1, sb0, bk);
    }
    FV2_UNROLL for (uint e = 0; e < EA; e++) fv2_put<T, RA>(tiles + at[e], va[e], as);
    FV2_UNROLL for (uint e = 0; e < EB; e++) fv2_put<T, RB>(tiles + bt[e], vb[e], bs);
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
            FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = fv2_get<T, RA>(An + ab[e]);
            FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = fv2_get<T, RB>(Bn + bb[e]);
        } else if (more) {
            if constexpr (!AL) {
                FV2_UNROLL for (uint e = 0; e < EA; e++) va[e] = fv2_load4<T>(An, ab[e], ao[e], k0 + akk[e], n, kk, sa0, sa1, ak);
                FV2_UNROLL for (uint e = 0; e < EB; e++) vb[e] = fv2_load4<T>(Bn, bb[e], bo[e], k0 + bkk[e], m, kk, sb1, sb0, bk);
            }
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
            FV2_UNROLL for (uint e = 0; e < EA; e++) fv2_put<T, RA>(nb + at[e], va[e], as);
            FV2_UNROLL for (uint e = 0; e < EB; e++) fv2_put<T, RB>(nb + bt[e], vb[e], bs);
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
    // A slid tile owns rows from orow and columns from ocol; an unslid one stops at the matrix edge.
    if (!AL && (r < orow || r >= n)) return;
    FV2_UNROLL for (uint u = 0; u < W; u += 4) {
        const float4 v = *(threadgroup const float4*)(stage + lane * W + u);
        if (AL || (sc1 == 1 && c + u >= ocol && c + u + 3 < m)) *(device packed_vec<U, 4>*)(C + r * sc0 + c + u) = vec<U, 4>(v);
        else FV2_UNROLL for (uint x = 0; x < 4; x++)
            if (c + u + x >= ocol && c + u + x < m) C[r * sc0 + (c + u + x) * sc1] = U(v[x]);
    }
}

// CFG picks the tile config of the dispatch table (host mirror: kGemmConfigs in matrix::gemm):
//   0: 32x32 tile, 1 simdgroup (32 threads), 4x4 accumulators, TK 8
//   1: 32x32 tile, 4 simdgroups (128 threads), 2x2 accumulators each, TK 16 (float) / 32 (half, bfloat)
//   2: 32x32 tile, 2 simdgroups (64 threads), 4x2 accumulators each, TK 16 (float) / 32 (half, bfloat)
template <typename T, uint CFG, bool TA, bool TB, bool AL, bool FC>
[[kernel]] void fable_v2_gemm(device T* C [[buffer(0)]], device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                              constant GemmParams& gp [[buffer(3)]],
                              uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                              uint sig [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SY = CFG == 1 ? 2 : 1, SX = CFG == 0 ? 1 : 2, P = CFG == 1 ? 2 : 4, Q = CFG == 0 ? 4 : 2;
    constexpr uint TK = CFG == 0 ? 8 : sizeof(T) == 2 ? 32 : 16;
    constexpr uint TN = SY * P * 8, TM = SX * Q * 8;
    // Two [A tile | B tile] buffers of T during the K loop, then the float output blocks; sized per config,
    // since declaring more threadgroup memory than a config uses costs occupancy.
    constexpr uint KLOOP = 2 * (TN * TK + TK * TM) * sizeof(T) / sizeof(float);
    threadgroup float smem[KLOOP > TN * TM ? KLOOP : TN * TM];
    const GemmParams g = gemm_params<FC>(gp);
    const uint swz = g.n > 7 * TN ? 3 : 0;   // fewer than 8 row tiles: plain grid, no empty threadgroups
    const uint row0 = ((tgp.y << swz) | (tgp.x & ((1u << swz) - 1))) * TN, col0 = (tgp.x >> swz) * TM;
    fv2_tile<T, T, SY, SX, P, Q, TK, TA, TB, AL>(C, A, B, g.n, g.k, g.m, g.sa0, g.sa1, g.sb0, g.sb1, g.sc0, g.sc1, smem, row0, col0, lid, sig, lane);
}

// Fable split-K and GEMV: companions to fable_v2_gemm in the dispatch table, for C[N x M] = A[N x K] * B[K x M], strided.
// Buffers: 0:C 1:A 2:B 3:GemmParams. Split-K only: 9: float scratch of S * N * M floats (contents ignored), and
// GemmParams.kc = KC, the K elements per split.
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
// GEMV with one contiguous vector, GemmGemv1GPU_<id>: same condition and s == 1 && xk == 1 && vk == 1
// (vk = al ? sb[0] : sa[1]); takes precedence over GemmGemvGPU.
//   W      = 32 / sizeof(T)                         (elements per chunk)
//   hi = pow2ceil(ceil(K / W)), lo = pow2ceil(ceil(K / (4 * W))), tl = pow2floor(8192 / pow2ceil(ceil(L / 2))) (0 -> 1)
//   lpr    = min(max(min(hi, tl), lo), 32),  groups = ceil(ceil(L / 2) * lpr / 32)
//   SG     = clamp(ceil(512 / groups), 1, lpr == 32 ? clamp(K / (128 * W), 1, 32) : 1)
//   kernel = SG > 1 ? GemmGemv1SplitGPU_<id> : GemmGemv1GPU_<id>
//   threadgroups (groups, 1, 1), threadsPerThreadgroup (32 * SG, 1, 1)
// GEMV with one vector and the matrix contiguous along the output, GemmGemvAxpyGPU_<id>: same condition and
// s == 1 && xo == 1 && L >= 64 (after GemmGemv1GPU, before GemmGemvGPU).
//   LR     = 2-byte types: L >= 4096 ? 4 : L >= 1024 ? 2 : 1;  float: L >= 4096 && K >= 2048 ? 4 : L >= 2048 ? 2 : 1
//   groups = ceil(L / (16 * LR))
//   SG     = pow2floor(clamp(ceil((16384 / sizeof(T)) * LR / (2 * L)), 1, min(max(K * LR / 512, 1), 16)))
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
template <typename T, bool TA, bool TB, bool FC>
[[kernel]] void fable_splitk(device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                             constant GemmParams& gp [[buffer(3)]], device float* P [[buffer(9)]],
                             uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                             uint sig [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Two [A tile | B tile] buffers of T, then the float output blocks; no larger than that needs.
    threadgroup float smem[512 * sizeof(T)];
    const GemmParams g = gemm_params<FC>(gp);
    const uint k0 = tgp.z * g.kc;
    fv2_tile<T, float, 2, 2, 2, 2, 16, TA, TB, false>(P + tgp.z * g.n * g.m, A + k0 * g.sa1, B + k0 * g.sb0, g.n, min(g.kc, g.k - k0), g.m,
                                       g.sa0, g.sa1, g.sb0, g.sb1, g.m, 1, smem, tgp.y * 32, tgp.x * 32, lid, sig, lane);
}

// Split-K pass 2: thread i sums element i of every partial in split order and casts to T.
template <typename T, bool FC>
[[kernel]] void fable_splitk_reduce(device T* C [[buffer(0)]], constant GemmParams& gp [[buffer(3)]], device const float* P [[buffer(9)]],
                                    uint i [[thread_position_in_grid]]) {
    const GemmParams g = gemm_params<FC>(gp);
    const uint nm = g.n * g.m, splits = (g.k + g.kc - 1) / g.kc;
    if (i >= nm) return;
    float s = 0;
    for (uint z = 0; z < splits; z++) s += P[z * nm + i];
    C[(i / g.m) * g.sc0 + (i % g.m) * g.sc1] = T(s);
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
                           constant GemmParams& gp [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], uint sig [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint SG [[simdgroups_per_threadgroup]]) {
    threadgroup float4 smem[128];   // [simdgroup][vector][4 chunks]; going past 4 KB halves the read bandwidth
    const GemmParams g = gp;
    const uint n = g.n, m = g.m, kk = g.k;
    const bool al = n >= m;
    device const T* X = al ? A : B;
    device const T* V = al ? B : A;
    const uint L = al ? n : m, s = al ? m : n;
    const uint xo = al ? g.sa0 : g.sb1, xk = al ? g.sa1 : g.sb0, vk = al ? g.sb0 : g.sa1, vj = al ? g.sb1 : g.sa0;
    const uint co = al ? g.sc0 : g.sc1, cj = al ? g.sc1 : g.sc0;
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

// GEMV, one contiguous vector against a matrix contiguous along K (A[N x K] * x[K], or x[K]^T * B with B a
// transposed view). fable_gemv decides its layout per iteration; here it is fixed, so the loop is plain 4-wide
// multiply-adds. A lane takes 32-byte chunks of K for two adjacent outputs, so the vector chunk is loaded once
// per two rows; lpr lanes interleave one row pair's K, 32 / lpr pairs per simdgroup. SPLIT (lpr == 32 only): the SG
// simdgroups of a threadgroup split K; without it every simdgroup is independent and threadgroups are 32 threads.
template <typename T, bool SPLIT, bool FC>
[[kernel]] void fable_gemv1(device T* C [[buffer(0)]], device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                            constant GemmParams& gp [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]], uint sig [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint SGT [[simdgroups_per_threadgroup]]) {
    threadgroup float2 smem[SPLIT ? 32 : 1];   // one partial pair per simdgroup
    const uint SG = SPLIT ? SGT : 1;
    constexpr uint W = 32 / sizeof(T);
    const GemmParams g = gemm_params<FC>(gp);
    const uint n = g.n, m = g.m, kk = g.k;
    const bool al = n >= m;
    device const T* X = al ? A : B;
    device const T* V = al ? B : A;
    const uint L = al ? n : m, xo = al ? g.sa0 : g.sb1, co = al ? g.sc0 : g.sc1;
    // Lanes per row pair (log2): every lane gets a chunk of K (hi), about 8192 threads in all (tl), but never more
    // than four chunks per lane (lo). Host mirror in DISPATCH.
    const uint hi = 32 - clz(max((kk + W - 1) / W, 1u) - 1), lo = 32 - clz(max((kk + 4 * W - 1) / (4 * W), 1u) - 1);
    const uint pl = 32 - clz(max((L + 1) / 2, 1u) - 1), tl = pl < 13 ? 13 - pl : 0;
    const uint ls = min(max(min(hi, tl), lo), 5u), lpr = 1u << ls;
    const uint row = ((tg * 32 + lane) >> ls) * 2, l = lane & (lpr - 1);
    const uint kseg = SPLIT ? (kk + SG * lpr * W - 1) / (SG * lpr * W) * (lpr * W) : kk;
    const uint kend = row < L ? min(kk, (sig + 1) * kseg) : 0;
    device const T* x0 = X + row * xo;
    device const T* x1 = X + min(row + 1, L - 1) * xo;   // an odd L rereads its last row
    float4 a0 = 0, a1 = 0;
    uint k = (SPLIT ? sig * kseg : 0u) + l * W;
    for (; k + W <= kend; k += lpr * W)
        FV2_UNROLL for (uint u = 0; u < W; u += 4) {
            const float4 v = float4(*(device const packed_vec<T, 4>*)(V + k + u));
            a0 += float4(*(device const packed_vec<T, 4>*)(x0 + k + u)) * v;
            a1 += float4(*(device const packed_vec<T, 4>*)(x1 + k + u)) * v;
        }
    // The end of K cuts this lane's last chunk.
    for (uint e = k; e < min(k + W, kend); e++) {
        const float v = float(V[e]);
        a0.x += float(x0[e]) * v;
        a1.x += float(x1[e]) * v;
    }
    float2 r = float2((a0.x + a0.y) + (a0.z + a0.w), (a1.x + a1.y) + (a1.z + a1.w));
    FV2_UNROLL for (ushort b = 1; b < 32; b <<= 1)
        if (b < lpr) r += simd_shuffle_xor(r, b);
    if constexpr (SPLIT) {
        if (lane == 0) smem[sig] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sig != 0) return;
        r = 0;
        for (uint g = 0; g < SG; g++) r += smem[g];
    }
    if (l != 0 || row >= L) return;
    C[row * co] = T(r.x);
    if (row + 1 < L) C[(row + 1) * co] = T(r.y);
}

// GEMV, one vector against a matrix contiguous along the output (x[K]^T * B[K x M] row-major, or A * x with A a
// transposed view). A threadgroup owns 16 * LR outputs: LR lanes share one row's outputs (16 each, so one row read is
// LR contiguous 16-element runs), the other lane bits interleave rows and the SG simdgroups split K. The last
// threadgroup slides back inside the matrix and stores only its own outputs. Needs L >= 16 * LR.
template <typename T, bool FC>
[[kernel]] void fable_gemv_axpy(device T* C [[buffer(0)]], device const T* A [[buffer(1)]], device const T* B [[buffer(2)]],
                                constant GemmParams& gp [[buffer(3)]],
                                uint tg [[threadgroup_position_in_grid]], uint sig [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint SG [[simdgroups_per_threadgroup]]) {
    constexpr uint RU = 4;            // rows per step, loaded together
    threadgroup float4 smem[256];     // [simdgroup][part][4 chunks], SG * LR <= 64
    const GemmParams g = gemm_params<FC>(gp);
    const uint n = g.n, m = g.m, kk = g.k;
    const bool al = n >= m;
    device const T* X = al ? A : B;
    device const T* V = al ? B : A;
    const uint L = al ? n : m, xk = al ? g.sa1 : g.sb0, vk = al ? g.sb0 : g.sa1, co = al ? g.sc0 : g.sc1;
    // log2(LR), host mirror in DISPATCH
    const uint ll = sizeof(T) == 2 ? (L >= 4096 ? 2 : L >= 1024 ? 1 : 0) : (L >= 4096 && kk >= 2048 ? 2 : L >= 2048 ? 1 : 0);
    const uint lr = 1u << ll, rl = lane >> ll, RL = 32u >> ll, part = lane & (lr - 1);
    // The last threadgroup slides back inside; g0 is where the outputs it owns start.
    const uint g0 = tg << (4 + ll), o = min(g0, L - (16u << ll)) + part * 16;
    const uint kseg = SG == 1 ? kk : (kk + SG * RL - 1) / (SG * RL) * RL, kend = min(kk, (sig + 1) * kseg);
    float4 acc[4] = {float4(0), float4(0), float4(0), float4(0)};
    for (uint k = sig * kseg + rl; k < kend; k += RU * RL) {
        float4 xv[RU][4];
        FV2_UNROLL for (uint u = 0; u < RU; u++)
            FV2_UNROLL for (uint w = 0; w < 4; w++)   // a row past the end rereads the last one, times zero
                xv[u][w] = float4(*(device const packed_vec<T, 4>*)(X + min(k + u * RL, kend - 1) * xk + o + w * 4));
        FV2_UNROLL for (uint u = 0; u < RU; u++) {
            const float v = k + u * RL < kend ? float(V[(k + u * RL) * vk]) : 0.0f;
            FV2_UNROLL for (uint w = 0; w < 4; w++) acc[w] += xv[u][w] * v;
        }
    }
    FV2_UNROLL for (uint w = 0; w < 4; w++)
        FV2_UNROLL for (ushort b = 1; b < 32; b <<= 1)
            if (b >= lr) acc[w] += simd_shuffle_xor(acc[w], b);
    if (SG > 1) {
        if (rl == 0) FV2_UNROLL for (uint w = 0; w < 4; w++) smem[((sig << ll) + part) * 4 + w] = acc[w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sig != 0 || rl != 0) return;
        FV2_UNROLL for (uint w = 0; w < 4; w++) {
            acc[w] = 0;
            for (uint g = 0; g < SG; g++) acc[w] += smem[((g << ll) + part) * 4 + w];
        }
    }
    if (rl != 0) return;
    FV2_UNROLL for (uint w = 0; w < 4; w++) {
        const uint c = o + w * 4;
        if (co == 1 && c >= g0) *(device packed_vec<T, 4>*)(C + c) = vec<T, 4>(acc[w]);
        else FV2_UNROLL for (uint u = 0; u < 4; u++)
            if (c + u >= g0) C[(c + u) * co] = T(acc[w][u]);
    }
}

/* old kernels: col_tiled_matmul, v8_matmul
instantiate_kernel("GemmGPU_0", col_tiled_matmul, float);
instantiate_kernel("GemmGPU_1", col_tiled_matmul, half);
instantiate_kernel("GemmGPU_10", col_tiled_matmul, bfloat);
instantiate_kernel("GemmV8GPU_0", v8_matmul, float);
instantiate_kernel("GemmV8GPU_1", v8_matmul, half);
instantiate_kernel("GemmV8GPU_10", v8_matmul, bfloat);
*/
// Host name GemmGPU_<dtype>_<cfg><TA><TB><AL>, e.g. GemmGPU_0_2101 = float, cfg 2, A transposed, aligned.
// GemmFCGPU_* are the same kernels reading the shape from function constants.
#define FV2_INST(T, TC, CFG, TA, TB, AL) \
    instantiate_kernel("GemmGPU_" #TC "_" #CFG #TA #TB #AL, fable_v2_gemm, T, CFG, TA, TB, AL, false) \
    instantiate_kernel("GemmFCGPU_" #TC "_" #CFG #TA #TB #AL, fable_v2_gemm, T, CFG, TA, TB, AL, true)
#define FV2_INST_AL(T, TC, CFG, TA, TB) FV2_INST(T, TC, CFG, TA, TB, 0) FV2_INST(T, TC, CFG, TA, TB, 1)
#define FV2_INST_CFG(T, TC, CFG) \
    FV2_INST_AL(T, TC, CFG, 0, 0) FV2_INST_AL(T, TC, CFG, 0, 1) FV2_INST_AL(T, TC, CFG, 1, 0) FV2_INST_AL(T, TC, CFG, 1, 1)
#define FV2_INST_TYPE(T, TC) FV2_INST_CFG(T, TC, 0) FV2_INST_CFG(T, TC, 1) FV2_INST_CFG(T, TC, 2)
FV2_INST_TYPE(float, 0)
FV2_INST_TYPE(half, 1)
FV2_INST_TYPE(bfloat, 10)

// Split-K pass 1 GemmSplitKGPU_<dtype>_<TA><TB>, its reduce GemmSplitKReduceGPU_<dtype>, GEMV GemmGemvGPU_<dtype>,
// one-vector GEMVs GemmGemv1GPU_<dtype> / GemmGemv1SplitGPU_<dtype> (matrix contiguous along K) and GemmGemvAxpyGPU_<dtype> (along the output).
#define FSG_INST(T, TC) \
    instantiate_kernel("GemmSplitKGPU_" #TC "_00", fable_splitk, T, false, false, false) \
    instantiate_kernel("GemmSplitKGPU_" #TC "_01", fable_splitk, T, false, true, false) \
    instantiate_kernel("GemmSplitKGPU_" #TC "_10", fable_splitk, T, true, false, false) \
    instantiate_kernel("GemmSplitKGPU_" #TC "_11", fable_splitk, T, true, true, false) \
    instantiate_kernel("GemmSplitKReduceGPU_" #TC, fable_splitk_reduce, T, false) \
    instantiate_kernel("GemmGemvGPU_" #TC, fable_gemv, T) \
    instantiate_kernel("GemmGemv1GPU_" #TC, fable_gemv1, T, false, false) \
    instantiate_kernel("GemmGemv1SplitGPU_" #TC, fable_gemv1, T, true, false) \
    instantiate_kernel("GemmGemvAxpyGPU_" #TC, fable_gemv_axpy, T, false) \
    instantiate_kernel("GemmSplitKFCGPU_" #TC "_00", fable_splitk, T, false, false, true) \
    instantiate_kernel("GemmSplitKFCGPU_" #TC "_01", fable_splitk, T, false, true, true) \
    instantiate_kernel("GemmSplitKFCGPU_" #TC "_10", fable_splitk, T, true, false, true) \
    instantiate_kernel("GemmSplitKFCGPU_" #TC "_11", fable_splitk, T, true, true, true) \
    instantiate_kernel("GemmSplitKReduceFCGPU_" #TC, fable_splitk_reduce, T, true) \
    instantiate_kernel("GemmGemv1FCGPU_" #TC, fable_gemv1, T, false, true) \
    instantiate_kernel("GemmGemvAxpyFCGPU_" #TC, fable_gemv_axpy, T, true)
FSG_INST(float, 0)
FSG_INST(half, 1)
FSG_INST(bfloat, 10)
