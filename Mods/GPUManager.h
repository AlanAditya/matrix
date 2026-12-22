//
//  modTest.mm
//  WorldOf3D
//
//  Created by Aditya Dudeja on 25/11/25.
//
@import Metal;
#include <string>
#include <utility>
#include <mutex>
#include <atomic>
#include <stdexcept>
#include <cstring>
#include <string_view>
#include <unordered_map>

//@import std_string;
@import Utils;
@import simd;
#pragma once // <--- 1. Prevents recursive inclusion
template <int dims, typename Type>
class MatrixH;

// The compute kernels: the app bundle's default.metallib, which Xcode builds from
// ComputeShaders/*.metal. A plain executable (a CMake build) has no app bundle, so then the first
// of these that loads: $MATRIX_METALLIB, default.metallib next to the executable, and the one
// matrix's CMakeLists.txt builds (MATRIX_METALLIB_PATH). Without any, GPU ops throw when they look
// up their kernel. (Added by matrix-sync's patch-gpumanager.py; WorldOf3D, an app, doesn't need it.)
inline id<MTLLibrary> matrix_load_library(id<MTLDevice> device) {
    id<MTLLibrary> lib = [device newDefaultLibrary];
    if (lib) return lib;
    NSMutableArray<NSString*>* paths = [NSMutableArray array];
    if (const char* env = getenv("MATRIX_METALLIB")) [paths addObject:@(env)];
    if (NSString* exe = NSBundle.mainBundle.executablePath)
        [paths addObject:[exe.stringByDeletingLastPathComponent stringByAppendingPathComponent:@"default.metallib"]];
#ifdef MATRIX_METALLIB_PATH
    [paths addObject:@MATRIX_METALLIB_PATH];
#endif
    for (NSString* path in paths) {
        if (![NSFileManager.defaultManager fileExistsAtPath:path]) continue;
        NSError* error = nil;
        lib = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (lib) return lib;
        NSLog(@"matrix: couldn't load %@: %@", path, error);
    }
    NSLog(@"matrix: no default.metallib (app bundle, $MATRIX_METALLIB, next to the executable): GPU ops will fail");
    return nil;
}

class GPUManager {
public:
    // Slots per dtype in the pipeline tables below, which are indexed by (int)dtype. matrix.h checks
    // it equals kNumDtypes, so no dtype can index past a table.
    inline static constexpr int kGPUDtypeSlots = 13;

    id<MTLDevice> metalDevice = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> gCommandQueue = [metalDevice newCommandQueue];
    
    // Thread-local storage to prevent cross-thread race conditions
    inline static thread_local void* _thread_gCommandBuffer = nullptr;
    inline static thread_local void* _thread_gCommandEncoder = nullptr;
    
    id<MTLLibrary> library = matrix_load_library(metalDevice);

    // newFunctionWithName returns nil for a kernel the metallib doesn't have (e.g. an op with no
    // kernel instantiated for that dtype), and building a pipeline from nil crashes. Throw instead.
    // Work already encoded runs first, while its buffers are alive: left open, the command buffer would
    // be committed by some later op and write into memory freed since.
    id<MTLFunction> requireFunction(NSString* name) {
        id<MTLFunction> f = [library newFunctionWithName:name];
        if (!f) {
            if (_thread_gCommandBuffer) {
                endCommandEncoding();
                commitCommandBuffer();
            }
            throw std::runtime_error(std::string("Metal kernel '") + name.UTF8String +
                                     "' not found: this op has no GPU kernel for that dtype");
        }
        return f;
    }

    std::atomic<bool> Arctan2Init[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> Arctan2ComputeState[kGPUDtypeSlots][4] = {};
    std::mutex Arctan2InitMutex;
    void initArctan2(int type, int specialization) {
        std::lock_guard<std::mutex> lock(Arctan2InitMutex);
        if (Arctan2Init[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"Arctan2GPU_nd_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Arctan2 Metal pipeline creation failed");
        Arctan2ComputeState[type][specialization] = state;
        Arctan2Init[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> ArcsinInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> ArcsinComputeState[kGPUDtypeSlots][4] = {};
    std::mutex ArcsinInitMutex;
    void initArcsin(int type, int specialization) {
        std::lock_guard<std::mutex> lock(ArcsinInitMutex);
        if (ArcsinInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"ArcsinGPU_nd_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Arcsin Metal pipeline creation failed");
        ArcsinComputeState[type][specialization] = state;
        ArcsinInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> FloorInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> FloorComputeState[kGPUDtypeSlots][4] = {};
    std::mutex FloorInitMutex;
    void initFloor(int type, int specialization) {
        std::lock_guard<std::mutex> lock(FloorInitMutex);
        if (FloorInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"FloorGPU_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Floor Metal pipeline creation failed");
        FloorComputeState[type][specialization] = state;
        FloorInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> GreaterInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> GreaterComputeState[kGPUDtypeSlots][4] = {};
    std::mutex GreaterInitMutex;
    void initGreater(int type, int specialization) {
        std::lock_guard<std::mutex> lock(GreaterInitMutex);
        if (GreaterInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"GreaterGPU_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Greater Metal pipeline creation failed");
        GreaterComputeState[type][specialization] = state;
        GreaterInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> LessInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> LessComputeState[kGPUDtypeSlots][4] = {};
    std::mutex LessInitMutex;
    void initLess(int type, int specialization) {
        std::lock_guard<std::mutex> lock(LessInitMutex);
        if (LessInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"LessGPU_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Less Metal pipeline creation failed");
        LessComputeState[type][specialization] = state;
        LessInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> LogicalAndInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> LogicalAndComputeState[kGPUDtypeSlots][4] = {};
    std::mutex LogicalAndInitMutex;
    void initLogicalAnd(int type, int specialization) {
        std::lock_guard<std::mutex> lock(LogicalAndInitMutex);
        if (LogicalAndInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"LogicalAndGPU_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "LogicalAnd Metal pipeline creation failed");
        LogicalAndComputeState[type][specialization] = state;
        LogicalAndInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> WhereInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> WhereComputeState[kGPUDtypeSlots][4] = {};
    std::mutex WhereInitMutex;
    void initWhere(int type, int specialization) {
        std::lock_guard<std::mutex> lock(WhereInitMutex);
        if (WhereInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"WhereGPU_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Where Metal pipeline creation failed");
        WhereComputeState[type][specialization] = state;
        WhereInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> FullInit[kGPUDtypeSlots][4]{};
    id<MTLComputePipelineState> FullComputeState[kGPUDtypeSlots][4] = {};
    std::mutex FullInitMutex;
    void initFull(int type, int specialization) {
        std::lock_guard<std::mutex> lock(FullInitMutex);
        if (FullInit[type][specialization].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"FullGPU_%d_%d", type, specialization]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Full Metal pipeline creation failed");
        FullComputeState[type][specialization] = state;
        FullInit[type][specialization].store(true, std::memory_order_release);
    }

    std::atomic<bool> ArangeInit[kGPUDtypeSlots]{};
    id<MTLComputePipelineState> ArangeComputeState[kGPUDtypeSlots] = {};
    std::mutex ArangeInitMutex;
    void initArange(int type) {
        std::lock_guard<std::mutex> lock(ArangeInitMutex);
        if (ArangeInit[type].load(std::memory_order_relaxed)) return;
        NSError* error = nil;
        id<MTLFunction> function = requireFunction([NSString stringWithFormat:@"ArangeGPU_%d", type]);
        auto state = [metalDevice newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Arange Metal pipeline creation failed");
        ArangeComputeState[type] = state;
        ArangeInit[type].store(true, std::memory_order_release);
    }


    id<MTLComputePipelineState> blendCompute;
    bool blendInit = false;
    
    id<MTLComputePipelineState> invertImgCompute;
    bool invertInitImg = false;
    
    id<MTLComputePipelineState> chromaKeyCompute;
    bool chromaKeyInit = false;
    
    id<MTLComputePipelineState> AddImgCompute;
    bool AddImgInit = false;
    id<MTLComputePipelineState> AddIntCompute;
    bool AddIntInit = false;
    id<MTLComputePipelineState> AddFloatCompute;
    bool AddFloatInit = false;
    
    id<MTLComputePipelineState> SubImgCompute;
    bool SubImgInit = false;
    id<MTLComputePipelineState> SubIntCompute;
    bool SubIntInit = false;
    id<MTLComputePipelineState> SubFloatCompute;
    bool SubFloatInit = false;
    
    id<MTLComputePipelineState> MulAllCompute;
    bool MulAllInit = false;

    id<MTLComputePipelineState> ConversionAll;
    bool ConversionAllInit = false;
    
    bool typeCastingInit[6][6];
    id<MTLComputePipelineState> typeCasting[6][6];
    
    bool TransposeInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> TransposeComputeState[kGPUDtypeSlots];
    
    bool GEMMAInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> GEMMAComputeState[kGPUDtypeSlots];

    // ---- GEMM, new version (GEMM.metal, Fable V4), used by matrix::gemm ----
    // Buffer 3 of every GEMM kernel: shape, {row, col} strides of A, B, C in elements, split-K's K per split.
    struct GemmParams { uint32_t n, k, m, sa0, sa1, sb0, sb1, sc0, sc1, kc; };

    // Plain kernels, built on first use. Table variant = cfg * 8 + transA * 4 + transB * 2 + aligned.
    inline static constexpr int kGemmVariants = 24;
    id<MTLComputePipelineState> GemmComputeState[kGPUDtypeSlots][kGemmVariants] = {};
    id<MTLComputePipelineState> GemmSplitKComputeState[kGPUDtypeSlots][4] = {};
    id<MTLComputePipelineState> GemmSplitKReduceComputeState[kGPUDtypeSlots] = {};
    // 0: fable_gemv, 1: fable_gemv1, 2: fable_gemv1 with K split, 3: fable_gemv_axpy
    id<MTLComputePipelineState> GemmGemvComputeState[kGPUDtypeSlots][4] = {};

    id<MTLComputePipelineState> gemmState(id<MTLComputePipelineState> __strong& slot, NSString* name) {
        if (!slot) {
            NSError* error = nil;
            slot = [metalDevice newComputePipelineStateWithFunction:requireFunction(name) error:&error];
            if (!slot) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "GEMM pipeline creation failed");
        }
        return slot;
    }

    // Shape-specialised twins (*FCGPU_* kernels): the GemmParams fields become function constants, so no thread
    // loads its parameters. A shape gets its own pipeline on its GemmShapeHot-th use; building one takes about 19 ms.
    struct GemmShapeKey {
        uint32_t kernel; GemmParams p;
        bool operator==(const GemmShapeKey& o) const { return memcmp(this, &o, sizeof(*this)) == 0; }
    };
    struct GemmShapeHash {
        size_t operator()(const GemmShapeKey& k) const { return std::hash<std::string_view>()(std::string_view((const char*)&k, sizeof(k))); }
    };
    struct GemmShapeEntry { uint32_t uses = 0; id<MTLComputePipelineState> state = nil; };
    std::unordered_map<GemmShapeKey, GemmShapeEntry, GemmShapeHash> GemmShapeStates;
    uint32_t GemmShapeHot = 4;

    // The twin of `plain` for exactly this shape once the shape is hot, else `plain`. `kernel` is any id unique per
    // FC kernel name (dtype included); `name` is only called when the pipeline is built.
    template <typename Name>
    id<MTLComputePipelineState> gemmShapeState(uint32_t kernel, const GemmParams& p, id<MTLComputePipelineState> plain, Name name) {
        GemmShapeEntry& e = GemmShapeStates[GemmShapeKey{kernel, p}];
        if (e.state) return e.state;
        if (++e.uses < GemmShapeHot) return plain;
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        for (int i = 0; i < 10; i++) [values setConstantValue:&p.n + i type:MTLDataTypeUInt atIndex:i];
        NSError* error = nil;
        id<MTLFunction> func = [library newFunctionWithName:name() constantValues:values error:&error];
        e.state = func ? [metalDevice newComputePipelineStateWithFunction:func error:&error] : nil;
        if (!e.state) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "GEMM shape pipeline creation failed");
        return e.state;
    }

    // Split-K's float partials: one buffer per thread, grown on demand and reused by every split-K multiply instead of
    // allocated per call. Command buffers retain what they bind, so dropping a smaller one is safe; hazard tracking
    // orders a reuse after the previous reduce has read it.
    inline static thread_local void* _thread_gemmPartials = nullptr;
    inline static thread_local NSUInteger _thread_gemmPartialsBytes = 0;
    id<MTLBuffer> gemmPartials(NSUInteger bytes) {
        if (bytes > _thread_gemmPartialsBytes) {
            if (_thread_gemmPartials) CFRelease(_thread_gemmPartials);
            id<MTLBuffer> buf = [metalDevice newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!buf) throw std::runtime_error("GEMM split-K partials allocation failed");
            _thread_gemmPartials = (__bridge_retained void*)buf;
            _thread_gemmPartialsBytes = bytes;
        }
        return (__bridge id<MTLBuffer>)_thread_gemmPartials;
    }

    // ---- GEMM, prev version (GEMM_prev.metal, Fable V2), used by matrix::gemm_prev ----
    // Same table layout: variant = cfg * 8 + transA * 4 + transB * 2 + aligned
    bool GemmPrevInit[kGPUDtypeSlots][kGemmVariants] = {};
    id<MTLComputePipelineState> GemmPrevComputeState[kGPUDtypeSlots][kGemmVariants];
    // Split-K pass 1 per (transA * 2 + transB), its reduce, and GEMV
    bool GemmPrevSplitKInit[kGPUDtypeSlots] = {};
    id<MTLComputePipelineState> GemmPrevSplitKComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> GemmPrevSplitKReduceComputeState[kGPUDtypeSlots];
    bool GemmPrevGemvInit[kGPUDtypeSlots] = {};
    id<MTLComputePipelineState> GemmPrevGemvComputeState[kGPUDtypeSlots];
    
    bool BatchedMatMulInit[kGPUDtypeSlots][2];
    id<MTLComputePipelineState> BatchedMatMulComputeState[kGPUDtypeSlots][2];
    
    bool SumInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> SumComputeState[kGPUDtypeSlots];
    
    bool SumInit_nd[kGPUDtypeSlots][8];
    id<MTLComputePipelineState> SumComputeState_nd[kGPUDtypeSlots][8];
    
    bool MaxInit[kGPUDtypeSlots][8];
    id<MTLComputePipelineState> MaxComputeState_nd[kGPUDtypeSlots][8];
    
    bool MinInit[kGPUDtypeSlots][8];
    id<MTLComputePipelineState> MinComputeState_nd[kGPUDtypeSlots][8];

    // ArgMax.metal: the same 8 kernels per dtype as Max (0-3 one thread per output, 4-7 TGR).
    bool ArgMaxInit[kGPUDtypeSlots][8] = {{false}};
    id<MTLComputePipelineState> ArgMaxComputeState_nd[kGPUDtypeSlots][8];

    // ArgMin.metal: the same layout as ArgMax.
    bool ArgMinInit[kGPUDtypeSlots][8] = {{false}};
    id<MTLComputePipelineState> ArgMinComputeState_nd[kGPUDtypeSlots][8];

    bool SinInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> SinComputeState[kGPUDtypeSlots];
    
    bool CosInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> CosComputeState[kGPUDtypeSlots];
    
    bool TanInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> TanComputeState[kGPUDtypeSlots];

    bool SqrtInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> SqrtComputeState[kGPUDtypeSlots];
    
    bool ExpInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> ExpComputeState[kGPUDtypeSlots];
    
    bool AbsInit[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> AbsComputeState[kGPUDtypeSlots][4];
    
    bool LogInit[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> LogComputeState[kGPUDtypeSlots][4];
    
    bool ClampInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> ClampComputeState_nd[kGPUDtypeSlots][4];
    
    bool SinInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> SinComputeState_nd[kGPUDtypeSlots][4];
    bool CosInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> CosComputeState_nd[kGPUDtypeSlots][4];
    bool TanInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> TanComputeState_nd[kGPUDtypeSlots][4];
    bool TanhInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> TanhComputeState_nd[kGPUDtypeSlots][4];
    bool SqrtInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> SqrtComputeState_nd[kGPUDtypeSlots][4];
    bool ExpInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> ExpComputeState_nd[kGPUDtypeSlots][4];
    
    // Take is templated over both the source/value dtype (axis 0, all 7 dtype codes
    // instantiated) and the index dtype (axis 2, all 7 dtype codes reserved though only
    // the 5 integer ones -- UInt8/Int32/Int16/UInt32/UInt16 -- are actually instantiated).
    bool TakeInit_nd[kGPUDtypeSlots][4][kGPUDtypeSlots];
    id<MTLComputePipelineState> TakeComputeState_nd[kGPUDtypeSlots][4][kGPUDtypeSlots];
    // Scatter uses the same [value dtype][dim specialization][index dtype] grid as Take.
    // The mode (ScatterMode) is a runtime argument, not part of the kernel name.
    bool ScatterInit_nd[kGPUDtypeSlots][4][kGPUDtypeSlots];
    id<MTLComputePipelineState> ScatterComputeState_nd[kGPUDtypeSlots][4][kGPUDtypeSlots];
    
    bool ConvolveInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> ConvolveComputeState[kGPUDtypeSlots];
    
    bool Conv1dInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> Conv1dComputeState[kGPUDtypeSlots];
    bool Conv2dInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> Conv2dComputeState[kGPUDtypeSlots];
    bool Conv3dInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> Conv3dComputeState[kGPUDtypeSlots];
    bool ConvInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> ConvComputeState[kGPUDtypeSlots];
    
    bool ConvolveFullInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> ConvolveFullComputeState[kGPUDtypeSlots];

    // Resample preserves the input dtype exactly (nearest: pure gather; linear: promoted
    // to float internally, cast back on write), so unlike Sin/Cos it's templated over all
    // 7 dtype codes, same axis sizing as Take's source/value axis.
    bool ResampleNearestInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> ResampleNearestComputeState_nd[kGPUDtypeSlots][4];
    bool ResampleLinearInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> ResampleLinearComputeState_nd[kGPUDtypeSlots][4];

    // "Tail" variants: used when the trailing axis is untouched by the resample
    // (in_shape == out_shape, e.g. an RGBA channel axis). The grid spans only the
    // leading (resampled) axes, and each thread loops the identity axis internally,
    // reusing the interpolation weights it computed once instead of recomputing them
    // per channel. Bucketed the same way, but by leading-axis rank (dims-1).
    bool ResampleNearestTailInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> ResampleNearestTailComputeState_nd[kGPUDtypeSlots][4];
    bool ResampleLinearTailInit_nd[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> ResampleLinearTailComputeState_nd[kGPUDtypeSlots][4];

    id<MTLComputePipelineState> BrodcastedAddComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> BrodcastedSubComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> BrodcastedMulComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> BrodcastedDivComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> BrodcastedMaxComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> BrodcastedMinComputeState[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> BrodcastedCrossComputeState[kGPUDtypeSlots][4][4];   // [dtype][dim specialization][cross case]
    bool BrodcastedAddInit[kGPUDtypeSlots][4] = {{false}};
    bool BrodcastedSubInit[kGPUDtypeSlots][4] = {{false}};
    bool BrodcastedMulInit[kGPUDtypeSlots][4] = {{false}};
    bool BrodcastedDivInit[kGPUDtypeSlots][4] = {{false}};
    bool BrodcastedMaxInit[kGPUDtypeSlots][4] = {{false}};
    bool BrodcastedMinInit[kGPUDtypeSlots][4] = {{false}};
    bool BrodcastedCrossInit[kGPUDtypeSlots][4][4] = {};
    // Broadcasted elementwise equality (ComputeShaders/Equal.metal), [dtype][dim specialization].
    id<MTLComputePipelineState> EqualComputeState[kGPUDtypeSlots][4];
    bool EqualInit[kGPUDtypeSlots][4] = {{false}};
    // Broadcasted elementwise nCr (ComputeShaders/Combination.metal), [dtype][dim specialization].
    id<MTLComputePipelineState> CombinationComputeState[kGPUDtypeSlots][4];
    bool CombinationInit[kGPUDtypeSlots][4] = {{false}};
    
    bool Concat_2M[4];
    id<MTLComputePipelineState> Concat_2M_ComputeState[4];
    
    bool CopyInplace[kGPUDtypeSlots][kGPUDtypeSlots][4];   // [dst dtype][src dtype][dim specialisation]
    id<MTLComputePipelineState> CopyInplace_ComputeState[kGPUDtypeSlots][kGPUDtypeSlots][4];
    
    bool PaddingInit[kGPUDtypeSlots][4];
    id<MTLComputePipelineState> Padding_ComputeState[kGPUDtypeSlots][4];
    
    // LEGACY: PCG-based RNG (ComputeShaders/Random.metal). Superseded by the
    // Threefry-based kernels below. Kept for this iteration only - phase out next.
    bool RandintInit_Legacy[kGPUDtypeSlots];
    id<MTLComputePipelineState> RandintComputeState_Legacy[kGPUDtypeSlots];
    bool RandInit_Legacy[kGPUDtypeSlots];
    id<MTLComputePipelineState> RandComputeState_Legacy[kGPUDtypeSlots];
    bool RandnInit_Legacy[kGPUDtypeSlots];
    id<MTLComputePipelineState> RandnComputeState_Legacy[kGPUDtypeSlots];

    bool RandintInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> RandintComputeState[kGPUDtypeSlots];
    bool RandInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> RandComputeState[kGPUDtypeSlots];
    bool RandnInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> RandnComputeState[kGPUDtypeSlots];

    bool FillOnesInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> FillOnesComputeState[kGPUDtypeSlots];

    // gaussian() supports Float and Float16 output (kDTypeTag indices 0/1) - only those two
    // slots are ever populated, but this reuses the same per-dtype array shape as FillOnes.
    bool GaussianFillInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> GaussianFillComputeState[kGPUDtypeSlots];
    bool GaussianNormalizeInit[kGPUDtypeSlots];
    id<MTLComputePipelineState> GaussianNormalizeComputeState[kGPUDtypeSlots];

    // perlin() output is always Float too - single slot, no per-dtype array.
    bool PerlinInit = false;
    id<MTLComputePipelineState> PerlinComputeState;

    NSMutableDictionary<NSString*, NSNumber*>* shaderNameToIndex;
    NSMutableArray<id<MTLComputePipelineState>>* customComputeShader;
    // Guards the two containers above: gpu_func kernels are registered and looked up from
    // whichever thread builds or runs the graph.
    std::mutex customComputeMutex;


    GPUManager() {
        customComputeShader = [[NSMutableArray alloc] init];
        shaderNameToIndex = [[NSMutableDictionary alloc] init];
//        library = getSourceOfMetalFiles(metalDevice);
        
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                typeCastingInit[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            TransposeInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            GEMMAInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 2; j++) {
                BatchedMatMulInit[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            SumInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            ConvolveInit[i] = false;
            Conv1dInit[i] = false;
            Conv2dInit[i] = false;
            Conv3dInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            ConvolveFullInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                BrodcastedAddInit[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                BrodcastedSubInit[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                BrodcastedMulInit[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                BrodcastedDivInit[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            SinInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            CosInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            TanInit[i] = false;
            SqrtInit[i] = false;
            ExpInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                AbsInit[i][j] = false;
                LogInit[i][j] = false;
                SinInit_nd[i][j] = false;
                CosInit_nd[i][j] = false;
                TanInit_nd[i][j] = false;
                TanhInit_nd[i][j] = false;
                SqrtInit_nd[i][j] = false;
                ExpInit_nd[i][j] = false;
                ClampInit_nd[i][j] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                for (int k = 0; k < kGPUDtypeSlots; k++) {
                    TakeInit_nd[i][j][k] = false;
                    ScatterInit_nd[i][j][k] = false;
                }
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            ConvolveInit[i] = false;
            Conv1dInit[i] = false;
            Conv2dInit[i] = false;
            Conv3dInit[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < 4; j++) {
                ResampleNearestInit_nd[i][j] = false;
                ResampleLinearInit_nd[i][j] = false;
                ResampleNearestTailInit_nd[i][j] = false;
                ResampleLinearTailInit_nd[i][j] = false;
            }
        }
        for (int i = 0; i < 4; i++) {
            Concat_2M[i] = false;
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int j = 0; j < kGPUDtypeSlots; j++) {
                for (int k = 0; k < 4; k++) {
                    CopyInplace[i][j][k] = false;
                }
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            for (int k = 0; k < 4; k++) {
                PaddingInit[i][k] = false;
            }
        }
        for (int i = 0; i < kGPUDtypeSlots; i++) {
            RandintInit_Legacy[i] = false;
            RandInit_Legacy[i] = false;
            RandnInit_Legacy[i] = false;
            RandintInit[i] = false;
            RandInit[i] = false;
            RandnInit[i] = false;
            FillOnesInit[i] = false;
            GaussianFillInit[i] = false;
            GaussianNormalizeInit[i] = false;
        }
    }
    
    bool hasShader(std::string name) {
        NSString* shaderName = [NSString stringWithUTF8String:name.c_str()];
        return shaderNameToIndex[shaderName] != nil;
    }
    
    id<MTLCommandBuffer> getCommandBuffer() {
        if (!_thread_gCommandBuffer) {
            id<MTLCommandBuffer> buf = [gCommandQueue commandBuffer];
            _thread_gCommandBuffer = (__bridge_retained void*)buf;
        }
        return (__bridge id<MTLCommandBuffer>)_thread_gCommandBuffer;
    }
    
    void setCommandBuffer(id<MTLCommandBuffer> buf) {
        if (_thread_gCommandBuffer) {
            CFRelease(_thread_gCommandBuffer);
        }
        if (buf) {
            _thread_gCommandBuffer = (__bridge_retained void*)buf;
        } else {
            _thread_gCommandBuffer = nullptr;
        }
    }
    void commitCommandBuffer() {
        [getCommandBuffer() commit];
        [getCommandBuffer() waitUntilCompleted];
        setCommandBuffer(nil);
    }
    
    id<MTLComputeCommandEncoder> getCommandEncoder() {
        if (!_thread_gCommandEncoder) {
            id<MTLComputeCommandEncoder> enc = [getCommandBuffer() computeCommandEncoder];
            _thread_gCommandEncoder = (__bridge_retained void*)enc;
        }
        return (__bridge id<MTLComputeCommandEncoder>)_thread_gCommandEncoder;
    }
    
    void setCommandEncoder(id<MTLComputeCommandEncoder> enc) {
        if (_thread_gCommandEncoder) {
            CFRelease(_thread_gCommandEncoder);
        }
        if (enc) {
            _thread_gCommandEncoder = (__bridge_retained void*)enc;
        } else {
            _thread_gCommandEncoder = nullptr;
        }
    }
    
    id<MTLBlitCommandEncoder> getNewBlitCommandEncoder() {
        endCommandEncoding();
        return [getCommandBuffer() blitCommandEncoder];
    }
    
    void endCommandEncoding() {
        if (_thread_gCommandEncoder) {
            id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)_thread_gCommandEncoder;
            [enc endEncoding];
            setCommandEncoder(nil);
        }
    }
    
    id<MTLComputeCommandEncoder> getNewCommandEncoder() {
        endCommandEncoding();
        return getCommandEncoder();
    }
    
    id<MTLLibrary> getSourceOfMetalFiles(id<MTLDevice> device) {
        NSError *error = nil;
        NSArray<NSString *> *metalPaths = [[NSBundle mainBundle] pathsForResourcesOfType:@"metal" inDirectory:nil];
        for (NSString *path in metalPaths) {
            NSLog(@"%@", path);
        }
        // Read all .metal files and concatenate
        NSMutableString *allSource = [NSMutableString string];
        for (NSString *path in metalPaths) {
            NSString *source = [NSString stringWithContentsOfFile:path
                                                         encoding:NSUTF8StringEncoding
                                                            error:&error];
            if (!source) {
                NSLog(@"Error reading %@: %@", path, error);
                continue;
            }
            [allSource appendString:source];
            [allSource appendString:@"\n"];
        }

        // Compile with logging enabled
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.enableLogging = YES;  // macOS 14+ / iOS 17+ (debug builds)
        options.libraryType = MTLLibraryTypeExecutable;

        auto libraryLocal = [device newLibraryWithSource:allSource
                                                      options:options
                                                        error:&error];
        if (!libraryLocal) {
            NSLog(@"Error compiling Metal source: %@", error);
        } else {
            NSLog(@"Metal library compiled with logging enabled.");
        }
        return libraryLocal;
    }
    
    id<MTLComputePipelineState> DerivativeAll;
    bool DerivativeAllInit = false;

    // Makes sure kernel `name` has a compute state: if it's already in shaderNameToIndex it does
    // nothing, otherwise it builds the state and stores it in customComputeShader. Throws if the
    // default library has no such function, so a gpu_func typo fails when the graph is built.
    void create_custom(const std::string& name) {
        NSString* shaderName = [NSString stringWithUTF8String:name.c_str()];
        std::lock_guard<std::mutex> lock(customComputeMutex);
        if (shaderNameToIndex[shaderName] != nil) return;

        id<MTLFunction> kernelFunction = [library newFunctionWithName:shaderName];
        if (!kernelFunction) {
            throw std::runtime_error("create_custom: no kernel '" + name + "' in the default Metal library");
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pipelineState = [metalDevice newComputePipelineStateWithFunction:kernelFunction error:&error];
        if (!pipelineState) {
            throw std::runtime_error("create_custom: failed to build the pipeline for '" + name + "': " +
                                     (error ? error.localizedDescription.UTF8String : "unknown error"));
        }
        [customComputeShader addObject:pipelineState];
        shaderNameToIndex[shaderName] = @([customComputeShader count] - 1);
    }

    // The compute state create_custom(name) registered, or nil if it never was.
    id<MTLComputePipelineState> custom_state(const std::string& name) {
        NSString* shaderName = [NSString stringWithUTF8String:name.c_str()];
        std::lock_guard<std::mutex> lock(customComputeMutex);
        NSNumber* indexNum = shaderNameToIndex[shaderName];
        return indexNum ? customComputeShader[[indexNum unsignedIntegerValue]] : nil;
    }

    template<int dims, typename Type>
    std::pair<id<MTLCommandBuffer>, id<MTLComputeCommandEncoder>> create_custom(std::string name, MatrixH<dims, Type> output, MatrixH<dims, Type> inp, size_t ExecutionSize) {
        NSString* shaderName = [NSString stringWithUTF8String:name.c_str()];
        id<MTLComputePipelineState> pipelineState = nil;
        
        // Check if pipeline state already exists
        NSNumber* indexNum = shaderNameToIndex[shaderName];
        if (indexNum != nil) {
            // Pipeline exists, retrieve it
            NSUInteger index = [indexNum unsignedIntegerValue];
            pipelineState = customComputeShader[index];
        } else {
            // Pipeline doesn't exist, create it
            NSError* error = nil;
            id<MTLFunction> kernelFunction = [library newFunctionWithName:shaderName];
            
            if (!kernelFunction) {
                NSLog(@"Failed to find function '%@' in default library", shaderName);
                return std::make_pair(nil, nil);
            }
            
            pipelineState = [metalDevice newComputePipelineStateWithFunction:kernelFunction
                                                                  error:&error];
            
            if (error || !pipelineState) {
                NSLog(@"Failed to create pipeline state for '%@': %@",
                      shaderName, error.localizedDescription);
                return std::make_pair(nil, nil);
            }
            
            // Store the pipeline state
            [customComputeShader addObject:pipelineState];
            NSUInteger newIndex = [customComputeShader count] - 1;
            shaderNameToIndex[shaderName] = @(newIndex);
        }
        
        // Create command buffer

        id<MTLCommandBuffer> commandBuffer = [gCommandQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        
        auto _threadsPerThreadgroup = MTLSizeMake(1, 1, 1);
        auto _dispatchExecutionSize =  MTLSizeMake(ExecutionSize, 1, 1);
        
        [encoder setComputePipelineState:pipelineState];
        
        // Set buffers (assuming MatrixH has a method to get MTLBuffer)
        // Adjust based on your actual MatrixH implementation
        [encoder setBuffer:output.metalBuffer offset:0 atIndex:0];
        [encoder setBuffer:inp.metalBuffer offset:0 atIndex:1];
        [encoder setBytes:output.shape length:dims * sizeof(size_m) atIndex:2];
        [encoder setBytes:output.strides length:dims * sizeof(size_m) atIndex:3];
        [encoder setBytes:inp.shape length:dims * sizeof(size_m) atIndex:4];
        [encoder setBytes:inp.strides length:dims * sizeof(size_m) atIndex:5];
        
//        [encoder dispatchThreads:_dispatchExecutionSize
//                  threadsPerThreadgroup:_threadsPerThreadgroup];
        
        return std::make_pair(commandBuffer, encoder);
    }

    
    void initBlend() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"BlendCompute");
        blendCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        blendInit = true;
    }
    
    void initInvert() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"InvertImgCompute");
        invertImgCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        invertInitImg = true;
    }
    
    void initchromaKey() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"ChromaKeyCompute");
        chromaKeyCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        chromaKeyInit = true;
    }
    
    void initAddImg() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"AddGPU_C");
        AddImgCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        AddImgInit = true;
    }
    
    void initAddInt() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"AddGPU_I");
        AddIntCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        AddIntInit = true;
    }
    
    void initAddFloat() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"AddGPU_F");
        AddFloatCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        AddFloatInit = true;
    }
    
    void initSubImg() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"AddGPU_C");
        AddImgCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        AddImgInit = true;
    }
    
    void initSubInt() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"SubGPU_I");
        SubIntCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SubIntInit = true;
    }
    
    void initSubFloat() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"SubGPU_F");
        SubFloatCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SubFloatInit = true;
    }
    void initMulAll() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"MulGPU_All");
        MulAllCompute = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        MulAllInit = true;
    }
    void initConversionAll() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"ConversionGPU_All");
        ConversionAll = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ConversionAllInit = true;
    }
    
    void initTypeCasting(int i, int j) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"TypeCastingGPU_%i_%i", i,j]);
        typeCasting[i][j] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        typeCastingInit[i][j] = true;
        
    }
    
    void initDerivativeAll() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"DerivativeGPU_All");
        DerivativeAll = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        DerivativeAllInit = true;
    }
    
    void initTransposeAll(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"TransposeGPU_%i", i]);
        TransposeComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        TransposeInit[i] = true;
    }
    
    void initGEMMA_All(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"MatMulGPU_%i", i]);
        GEMMAComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        GEMMAInit[i] = true;
    }

    void initGemmPrev(int i, int v) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"GemmPrevGPU_%i_%i%i%i%i", i, v / 8, (v >> 2) & 1, (v >> 1) & 1, v & 1]);
        GemmPrevComputeState[i][v] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        GemmPrevInit[i][v] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initGemmPrevSplitK(int i) {
        NSError* error = nil;
        for (int t = 0; t < 4; t++) {
            id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"GemmPrevSplitKGPU_%i_%i%i", i, t >> 1, t & 1]);
            GemmPrevSplitKComputeState[i][t] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        }
        id<MTLFunction> reduce = requireFunction([NSString stringWithFormat:@"GemmPrevSplitKReduceGPU_%i", i]);
        GemmPrevSplitKReduceComputeState[i] = [metalDevice newComputePipelineStateWithFunction:reduce error:&error];
        GemmPrevSplitKInit[i] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initGemmPrevGemv(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"GemmPrevGemvGPU_%i", i]);
        GemmPrevGemvComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        GemmPrevGemvInit[i] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initBatchedMatMul(int type_idx, int spec_idx) {
        NSError* error = nil;
        NSString* funcName;
        if (spec_idx == 0) {
            funcName = [NSString stringWithFormat:@"BatchedMatMul_3Dgg_%i", type_idx];
        } else {
            funcName = [NSString stringWithFormat:@"BatchedMatMul_NDgg_%i", type_idx];
        }
        id<MTLFunction> func = requireFunction(funcName);
        BatchedMatMulComputeState[type_idx][spec_idx] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BatchedMatMulInit[type_idx][spec_idx] = true;
    }
    
    void initSum_All(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"SumGPU_%i", i]);
        SumComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SumInit[i] = true;
    }
    
    void initSum_nd(int type_code, int cdims) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"SumGPU_%i_%i", type_code, cdims]);
        SumComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SumInit_nd[type_code][cdims] = true;
    }
    
    void initMax_nd(int type_code, int cdims) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"MaxGPU_%i_%i", type_code, cdims]);
        MaxComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        MaxInit[type_code][cdims] = true;
    }

    void initMin_nd(int type_code, int cdims) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"MinGPU_%i_%i", type_code, cdims]);
        MinComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        MinInit[type_code][cdims] = true;
    }

    void initArgMax_nd(int type_code, int cdims) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ArgMaxGPU_%i_%i", type_code, cdims]);
        ArgMaxComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ArgMaxInit[type_code][cdims] = true;
    }

    void initArgMin_nd(int type_code, int cdims) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ArgMinGPU_%i_%i", type_code, cdims]);
        ArgMinComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ArgMinInit[type_code][cdims] = true;
    }
    
    void initSin(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"SinGPU_%i", i]);
        SinComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SinInit[i] = true;
    }

    void initCos(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"CosGPU_%i", i]);
        CosComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        CosInit[i] = true;
    }

    void initTan(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"TanGPU_%i", i]);
        TanComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        TanInit[i] = true;
    }

    void initSqrt_All(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"SqrtGPU_%i", i]);
        SqrtComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SqrtInit[i] = true;
    }
    
    // LEGACY: see RandintComputeState_Legacy above - phase out next iteration.
    void initRandint_Legacy(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"fill_randint_legacy_%i", i]);
        RandintComputeState_Legacy[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        RandintInit_Legacy[i] = true;
    }

    void initRand_Legacy(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"fill_rand_legacy_%i", i]);
        RandComputeState_Legacy[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        RandInit_Legacy[i] = true;
    }

    void initRandn_Legacy(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"fill_randn_legacy_%i", i]);
        RandnComputeState_Legacy[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        RandnInit_Legacy[i] = true;
    }

    // dtype -> type tag used by random_kernel.metal and Fill.metal (Float, Float16, UInt8, Int32, Int16, UInt32, UInt16,
    // Bool, Int8, Complex64, BFloat16, Int64, UInt64)
    inline static constexpr const char* kDTypeTag[kGPUDtypeSlots] = {"f32", "f16", "u8", "i32", "i16", "u32", "u16",
                                                                     "b8", "i8", "c64", "bf16", "i64", "u64"};

    void initRandint(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"randint_%s", kDTypeTag[i]]);
        RandintComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        RandintInit[i] = true;
    }

    void initRand(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"rand_%s", kDTypeTag[i]]);
        RandComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        RandInit[i] = true;
    }

    void initRandn(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"randn_%s", kDTypeTag[i]]);
        RandnComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        RandnInit[i] = true;
    }

    void initFillOnes(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"fill_ones_%s", kDTypeTag[i]]);
        FillOnesComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        FillOnesInit[i] = true;
    }

    void initGaussianFill(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"fill_gaussian_%s", kDTypeTag[i]]);
        GaussianFillComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        GaussianFillInit[i] = true;
    }

    void initGaussianNormalize(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"normalize_by_sum_%s", kDTypeTag[i]]);
        GaussianNormalizeComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        GaussianNormalizeInit[i] = true;
    }

    void initPerlin() {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction(@"fill_perlin_f32");
        PerlinComputeState = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        PerlinInit = true;
    }

    void initConvolve_All(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ConvolveGPU_%i", i]);
        ConvolveComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ConvolveInit[i] = true;
    }

    void initConv1d(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"conv1d_gpu_%i", i]);
        Conv1dComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        Conv1dInit[i] = true;
    }
    
    void initConv2d(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"conv2d_gpu_%i", i]);
        Conv2dComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        Conv2dInit[i] = true;
    }

    void initConv3d(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"conv3d_gpu_%i", i]);
        Conv3dComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        Conv3dInit[i] = true;
    }

    void initConv(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"conv_gpu_%i", i]);
        ConvComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ConvInit[i] = true;
    }
    
    void initConvolve_FULL(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ConvolveGPU_FULL_%i", i]);
        ConvolveFullComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ConvolveFullInit[i] = true;
    }
    
    void initBrodcastedAddInit(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"BrodcastedAddGPU_%i_%i", typeCode, dimSpecialiation]);
        BrodcastedAddComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedAddInit[typeCode][dimSpecialiation] = true;
    }
    
    // crossCase is function constant 0 (which sides are 3-vectors: bit 0 for a, bit 1 for b), so each
    // pipeline keeps only its case's formulas
    void initBrodcastedCrossInit(int typeCode, int dimSpecialiation, int crossCase) {
        NSError* error = nil;
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        [values setConstantValue:&crossCase type:MTLDataTypeInt atIndex:0];
        NSString* name = [NSString stringWithFormat:@"BrodcastedCrossGPU_%i_%i", typeCode, dimSpecialiation];
        id<MTLFunction> func = [library newFunctionWithName:name constantValues:values error:&error];
        if (!func) {
            throw std::runtime_error(std::string("Metal kernel '") + name.UTF8String +
                                     "' not found: this op has no GPU kernel for that dtype");
        }
        BrodcastedCrossComputeState[typeCode][dimSpecialiation][crossCase] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedCrossInit[typeCode][dimSpecialiation][crossCase] = true;
    }
    
    void initBrodcastedSubInit(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"BrodcastedSubGPU_%i_%i", typeCode, dimSpecialiation]);
        BrodcastedSubComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedSubInit[typeCode][dimSpecialiation] = true;
    }


    void initBrodcastedMulInit(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"BrodcastedMulGPU_%i_%i", typeCode, dimSpecialiation]);
        BrodcastedMulComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedMulInit[typeCode][dimSpecialiation] = true;
    }

    void initBrodcastedDivInit(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"BrodcastedDivGPU_%i_%i", typeCode, dimSpecialiation]);
        BrodcastedDivComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedDivInit[typeCode][dimSpecialiation] = true;
    }
    
    void initBrodcastedMaxInit(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"BrodcastedMaxGPU_%i_%i", typeCode, dimSpecialiation]);
        BrodcastedMaxComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedMaxInit[typeCode][dimSpecialiation] = true;
    }
    
    void initEqual(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"EqualGPU_%i_%i", typeCode, dimSpecialiation]);
        EqualComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        EqualInit[typeCode][dimSpecialiation] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initCombination(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"CombinationGPU_%i_%i", typeCode, dimSpecialiation]);
        CombinationComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        CombinationInit[typeCode][dimSpecialiation] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initBrodcastedMinInit(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"BrodcastedMinGPU_%i_%i", typeCode, dimSpecialiation]);
        BrodcastedMinComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        BrodcastedMinInit[typeCode][dimSpecialiation] = true;
    }
    void initExp(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ExpGPU_%i", i]);
        ExpComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ExpInit[i] = true;
    }

    void initAbs(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"AbsGPU_%i_%i", type_code, cdims]);
        AbsComputeState[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        AbsInit[type_code][cdims] = true;
        if (error) {
            NSLog(@"Error occurred while compiling abs shader for type %i and cdims %i: %@", type_code, cdims, error);
            std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
        }
    }
    
    void initLog(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"LogGPU_%i_%i", type_code, cdims]);
        LogComputeState[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        LogInit[type_code][cdims] = true;
        if (error) {
            NSLog(@"Error occurred while compiling log shader for type %i and cdims %i: %@", type_code, cdims, error);
            std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
        }
    }

    void initSin_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"SinGPU_nd_%i_%i", type_code, cdims]);
        SinComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SinInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initClamp_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ClampGPU_nd_%i_%i", type_code, cdims]);
        ClampComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ClampInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initCos_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"CosGPU_nd_%i_%i", type_code, cdims]);
        CosComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        CosInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initTan_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"TanGPU_nd_%i_%i", type_code, cdims]);
        TanComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        TanInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initTanh_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"TanhGPU_nd_%i_%i", type_code, cdims]);
        TanhComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        TanhInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initSqrt_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"SqrtGPU_nd_%i_%i", type_code, cdims]);
        SqrtComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        SqrtInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initExp_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ExpGPU_nd_%i_%i", type_code, cdims]);
        ExpComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ExpInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initTake_nd(int type_code, int cdims, int idx_type_code) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"TakeGPU_nd_%i_%i_%i", type_code, cdims, idx_type_code]);
        TakeComputeState_nd[type_code][cdims][idx_type_code] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        TakeInit_nd[type_code][cdims][idx_type_code] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initScatter_nd(int type_code, int cdims, int idx_type_code) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ScatterGPU_nd_%i_%i_%i", type_code, cdims, idx_type_code]);
        ScatterComputeState_nd[type_code][cdims][idx_type_code] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ScatterInit_nd[type_code][cdims][idx_type_code] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }
    
    void initResampleNearest_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ResampleNearestGPU_nd_%i_%i", type_code, cdims]);
        ResampleNearestComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ResampleNearestInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initResampleLinear_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ResampleLinearGPU_nd_%i_%i", type_code, cdims]);
        ResampleLinearComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ResampleLinearInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initResampleNearestTail_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ResampleNearestTailGPU_nd_%i_%i", type_code, cdims]);
        ResampleNearestTailComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ResampleNearestTailInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initResampleLinearTail_nd(int type_code, int cdims) {
        NSError *error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"ResampleLinearTailGPU_nd_%i_%i", type_code, cdims]);
        ResampleLinearTailComputeState_nd[type_code][cdims] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        ResampleLinearTailInit_nd[type_code][cdims] = true;
        if (error) std::cout << "Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    void initConcat_2M_GPU(int i) {
        NSError* error = nil;
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"concatGPU_2M_%i", i]);
        Concat_2M_ComputeState[i] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        Concat_2M[i] = true;
    }
    
    void initCopyInplace(int dstTypeCode, int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        NSLog([NSString stringWithFormat:@"CopyInplaceGPU_%i_%i_%i", dstTypeCode, typeCode, dimSpecialiation]);
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"CopyInplaceGPU_%i_%i_%i", dstTypeCode, typeCode, dimSpecialiation]);
        CopyInplace_ComputeState[dstTypeCode][typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        CopyInplace[dstTypeCode][typeCode][dimSpecialiation] = true;
        
    }
    void initPadding(int typeCode, int dimSpecialiation) {
        NSError* error = nil;
        NSLog([NSString stringWithFormat:@"PaddingGPU_%i_%i", typeCode, dimSpecialiation]);
        id<MTLFunction> func = requireFunction([NSString stringWithFormat:@"PaddingGPU_%i_%i", typeCode, dimSpecialiation]);
        Padding_ComputeState[typeCode][dimSpecialiation] = [metalDevice newComputePipelineStateWithFunction:func error:&error];
        PaddingInit[typeCode][dimSpecialiation] = true;
        
    }
};


inline GPUManager GlobalGPUManager = GPUManager();
