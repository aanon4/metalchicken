#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "load8.h"

// Matrix products on the GPU's neural accelerators (Apple10, M5) through
// Metal 4 TensorOps' matmul2d: shared by core/linear_tensor.metal and
// moe/experts_tensor.metal.
//
// The accelerators take 16-bit operands: float32 ones are slow, and rounding
// activations to half loses accuracy (~8e-4 of the output's RMS). So an
// activation is split into two halves, v = hi + lo, and both are multiplied:
// 3.5e-6, as float32 products give. (M5 Max, 2026-12-27, Moonlight's expert
// shape: float32 7 TFLOPS, hi + lo 17, hi alone 22.) XT_HALVES 1
// (`numerics.tensorHalves`) multiplies hi alone. Weights must be exact in
// 16 bits: BF16 as bfloat, 4-bit values times their group scale as half.
//
// Half's range is narrow, so rows are scaled by an exact power of two first
// and the product scaled back: activation rows to a largest magnitude in
// [2^14, 2^15), 4-bit weight rows to a largest scale in [2^11, 2^12) (so
// |value| <= 2^15). Nothing overflows, and what falls below half's smallest
// step (2^-24) is under 2^-35 of the row's largest value.

using namespace mpp::tensor_ops;

#ifndef XT_HALVES
#define XT_HALVES 2
#endif
constant constexpr uint kXTHalves = XT_HALVES;              // products per activation
constant constexpr uint kXTK = 32;                          // k per step
constant constexpr uint kXTSubRows = 16, kXTSubOuts = 32;   // one simdgroup's product

typedef tensor<threadgroup half, extents<int, kXTK, kXTSubRows>, tensor_inline> XTAct;
typedef matmul2d<matmul2d_descriptor(kXTSubRows, kXTSubOuts, kXTK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> XTOp;
template <typename WT>
using XTStaged = tensor<threadgroup WT, extents<int, kXTK, kXTSubOuts>, tensor_inline>;
template <typename WT>
using XTAccumulator = decltype(metal::declval<thread XTOp &>()
                                   .template get_destination_cooperative_tensor<XTAct, XTStaged<WT>, float>());
typedef XTAccumulator<half> XTAcc;

// As a result stored in 16 bits: T half (what half cannot hold becomes its largest value) or float.
template <typename T>
static inline vec<T, 4> xt_stored(float4 v) { return is_same_v<T, half> ? vec<T, 4>(clamp(v, -65504.0f, 65504.0f)) : vec<T, 4>(v); }

// 2^(target - exponent of m) for a row's largest magnitude m; 1 for zero or
// non-finite rows (those give the NaN / infinity they should).
static inline float xt_scale(float m, int target) {
    if (m == 0.0f || !isfinite(m)) return 1.0f;
    return ldexp(1.0f, clamp(target - ilogb(m), -126, 126));
}

// An activation row's power of two, by the 32 lanes of a simdgroup (cols % 4 == 0).
static inline float xt_row_scale(device const float *row, uint cols, uint lane) {
    device const float4 *v = (device const float4 *)row;
    float4 m = 0.0f;
    for (uint i = lane; i < cols / 4; i += 32) m = max(m, abs(v[i]));
    return xt_scale(simd_max(max(max(m.x, m.y), max(m.z, m.w))), 14);
}

// 4-bit weight row o's power of two, from its group scales (rows of
// inDim values, rowStride apart).
static inline float xt_weight_scale(device const ushort *scales, uint o, uint outDim, uint inDim, uint rowStride,
                                    uint groupShift) {
    if (o >= outDim) return 1.0f;
    device const ushort *s = scales + ulong(o) * (rowStride >> groupShift);
    ushort m = 0;                                   // BF16 magnitudes order as integers
    uint n = inDim >> groupShift, g = 0;
    ushort4 v = 0;
    for (; g + 4 <= n; g += 4) v = max(v, ushort4(*(device const packed_ushort4 *)(s + g)) & 0x7FFF);
    for (; g < n; ++g) m = max(m, ushort(s[g] & 0x7FFF));
    return xt_scale(bf16(max(m, max(max(v.x, v.y), max(v.z, v.w)))), 11);
}

struct XTRow { device const float *x; float scale; };

// Stages this thread's words of one k step: activation rows r < n (row(r)
// gives an XTRow) as two planes (hi, then lo) of ROWS x kXTK.
template <uint ROWS, uint THREADS, typename Row>
static inline void xt_stage_act(threadgroup half *A, uint tid, uint k0, uint n, uint inDim, Row row) {
    for (uint w = tid; w < ROWS * kXTK / 8; w += THREADS) {
        uint r = w / (kXTK / 8), kk = (w % (kXTK / 8)) * 8;
        float4 v[2] = {0.0f, 0.0f};
        if (r < n && k0 + kk < inDim) {
            XTRow a = row(r);
            device const float4 *p = (device const float4 *)(a.x + k0 + kk);
            v[0] = p[0] * a.scale; v[1] = p[1] * a.scale;
        }
        for (uint j = 0; j < 2; ++j) {
            half4 hi = half4(v[j]);
            *(threadgroup half4 *)(A + r * kXTK + kk + 4 * j) = hi;
            *(threadgroup half4 *)(A + (ROWS + r) * kXTK + kk + 4 * j) = half4(v[j] - float4(hi));
        }
    }
}

// ... and OUTS 4-bit weight rows from o0, times wScale; zeros past the matrix.
template <uint OUTS, uint THREADS, typename W>
static inline void xt_stage_weight(threadgroup half *B, uint tid, uint k0, uint o0, uint outDim, uint inDim, uint rowStride,
                                   uint groupShift, threadgroup const float *wScale,
                                   device const typename W::storage *p, device const ushort *scales) {
    for (uint w = tid; w < OUTS * kXTK / 8; w += THREADS) {
        uint r = w / (kXTK / 8), kk = (w % (kXTK / 8)) * 8;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (o0 + r < outDim && k0 + kk < inDim) {
            typename W::Raw raw = W::fetch(p, scales, (o0 + r) * rowStride + k0 + kk, groupShift);
            raw.sc *= wScale[r];
            W::decode(raw, v);
        }
        *(threadgroup half4 *)(B + r * kXTK + kk) = half4(v[0], v[1], v[2], v[3]);
        *(threadgroup half4 *)(B + r * kXTK + kk + 4) = half4(v[4], v[5], v[6], v[7]);
    }
}

template <typename Acc>
static inline void xt_clear(thread Acc &c) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
}

// acc += (hi, then lo) x b for the staged activation rows sr ..
template <uint ROWS, typename Weight, typename Acc>
static inline void xt_products(threadgroup half *A, uint sr, Weight b, thread Acc &acc) {
    XTOp op;
    XTAct hi(A + sr * kXTK, extents<int, kXTK, kXTSubRows>());
    op.run(hi, b, acc);
    if (kXTHalves == 1) return;
    XTAct lo(A + (ROWS + sr) * kXTK, extents<int, kXTK, kXTSubRows>());
    op.run(lo, b, acc);
}
