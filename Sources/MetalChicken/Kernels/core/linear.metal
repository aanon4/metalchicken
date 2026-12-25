#include "../include/linear.h"

// y[r, o] = sum_i x[r, i] * w[o, i]  (PyTorch Linear layout, w is [out, in]).
// Grid: (outDim, rows). One thread per output element.
template <typename L>
kernel void linear(device const float *x                   [[buffer(0)]],
                   device const typename L::storage *w     [[buffer(1)]],
                   device float *y                         [[buffer(2)]],
                   constant LinearParams &p                [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint o = gid.x, r = gid.y;
    if (o >= p.outDim || r >= p.rows) return;
    device const float *xr = x + r * p.inStride;
    uint base = o * p.wStride;
    float acc = 0.0f;
    for (uint i = 0; i < p.inDim; ++i) acc = fma(xr[i], L::load(w, base + i), acc);
    y[r * p.outStride + o] = acc;
}

template [[host_name("linear_f32")]] kernel void linear<LoadF32>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2);
template [[host_name("linear_bf16")]] kernel void linear<LoadBF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2);

// ---- fast linear (decode-oriented) -------------------------------------------
//
// One simdgroup per kLinFastOuts consecutive outputs and block of R input
// rows (R = 1, 2, 4 or 8, picked by the host from the row count): lane l
// takes 8-element words l, l + 32, ... of each output's weights (contiguous
// reads across the simdgroup), each word read once and applied to every
// row of the block, each x word once for every output (lin_partials_outs);
// partials are combined with simd_sum. Each row's result is computed the
// same way whatever the block or R, so chunking never changes a bit.
// Summation order differs from `linear` (the reference), so results are
// close, not equal.
// Host requirements: inDim % 8 == 0; for BF16, weight rows 4-byte aligned
// (even wStride, buffer offset % 4 == 0).

// Threadgroups: (ceil(outDim / (kLinOutsPerGroup * kLinFastOuts)), ceil(rows / R)) x (32 * kLinOutsPerGroup).
template <typename L, uint R>
kernel void linear_fast(device const float *x                   [[buffer(0)]],
                        device const typename L::storage *w     [[buffer(1)]],
                        device float *y                         [[buffer(2)]],
                        constant LinearParams &p                [[buffer(3)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]])
{
    uint o0 = (tg.x * kLinOutsPerGroup + sg) * kLinFastOuts;
    if (o0 >= p.outDim) return;
    uint outs = min(kLinFastOuts, p.outDim - o0);
    uint r0 = tg.y * R;
    uint nr = min(R, p.rows - r0);
    float acc[kLinFastOuts][R];
    lin_partials_outs<L, kLinFastOuts, R>(x, w, o0, outs, p.wStride, p.inDim / 8, p.inStride, r0, nr, lane, acc);
    for (uint c = 0; c < kLinFastOuts; ++c) {
        for (uint r = 0; r < R; ++r) {
            float s = simd_sum(acc[c][r]);
            if (lane == 0 && c < outs && r < nr) y[(r0 + r) * p.outStride + o0 + c] = s;
        }
    }
}

// SwiGLU input half in one dispatch: y[r, o] = silu(gate[o] . x[r]) * (up[o] . x[r]),
// each dot product computed exactly as linear_fast does, and silu as `swiglu`,
// so the result is bit-identical to linear_fast (gate), linear_fast (up),
// swiglu. Gate and up share wStride. Grid as linear_fast (R rows per block).
template <typename L, uint R>
kernel void linear_swiglu_fast(device const float *x                   [[buffer(0)]],
                               device const typename L::storage *wg    [[buffer(1)]],
                               device const typename L::storage *wu    [[buffer(2)]],
                               device float *y                         [[buffer(3)]],
                               constant LinearParams &p                [[buffer(4)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint o0 = (tg.x * kLinOutsPerGroup + sg) * kLinFastOuts;
    if (o0 >= p.outDim) return;
    uint outs = min(kLinFastOuts, p.outDim - o0);
    uint r0 = tg.y * R;
    uint nr = min(R, p.rows - r0);
    uint words = p.inDim / 8;
    float accG[kLinFastOuts][R], accU[kLinFastOuts][R];
    lin_partials_outs<L, kLinFastOuts, R>(x, wg, o0, outs, p.wStride, words, p.inStride, r0, nr, lane, accG);
    lin_partials_outs<L, kLinFastOuts, R>(x, wu, o0, outs, p.wStride, words, p.inStride, r0, nr, lane, accU);
    for (uint c = 0; c < kLinFastOuts; ++c) {
        for (uint r = 0; r < R; ++r) {
            float g = simd_sum(accG[c][r]), u = simd_sum(accU[c][r]);
            if (lane == 0 && c < outs && r < nr) y[(r0 + r) * p.outStride + o0 + c] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

template [[host_name("linear_fast_r1_f32")]] kernel void linear_fast<Load8F32, 1>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r1_bf16")]] kernel void linear_fast<Load8BF16, 1>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r2_f32")]] kernel void linear_fast<Load8F32, 2>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r2_bf16")]] kernel void linear_fast<Load8BF16, 2>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r4_f32")]] kernel void linear_fast<Load8F32, 4>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r4_bf16")]] kernel void linear_fast<Load8BF16, 4>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r8_f32")]] kernel void linear_fast<Load8F32, 8>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_r8_bf16")]] kernel void linear_fast<Load8BF16, 8>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);
#define INSTANTIATE_SWIGLU(SUFFIX, RS, L, T, R)                                                           \
template [[host_name("linear_swiglu_fast_r" RS "_" SUFFIX)]] kernel void linear_swiglu_fast<L, R>(          \
    device const float *, device const T *, device const T *, device float *, constant LinearParams &,      \
    uint2, uint, uint);
INSTANTIATE_SWIGLU("f32", "1", Load8F32, float, 1)
INSTANTIATE_SWIGLU("bf16", "1", Load8BF16, ushort, 1)
INSTANTIATE_SWIGLU("f32", "2", Load8F32, float, 2)
INSTANTIATE_SWIGLU("bf16", "2", Load8BF16, ushort, 2)
INSTANTIATE_SWIGLU("f32", "4", Load8F32, float, 4)
INSTANTIATE_SWIGLU("bf16", "4", Load8BF16, ushort, 4)
INSTANTIATE_SWIGLU("f32", "8", Load8F32, float, 8)
INSTANTIATE_SWIGLU("bf16", "8", Load8BF16, ushort, 8)

// ---- wide linear (decode, few outputs) ------------------------------------------
//
// For layers with few outputs, where linear_fast's one simdgroup per output
// leaves the GPU mostly idle and each simdgroup walks the whole row alone:
// one threadgroup of kLinWideThreads per output o and block of up to
// kLinRows rows. Thread i takes words i, i + kLinWideThreads, ... of w[o]
// (contiguous across the threadgroup), each read once and applied to every
// row; per row the lanes' partials go through simd_sum, then simdgroup 0
// adds the simdgroups' sums in index order. Fixed order, so deterministic,
// and each row's result does not depend on its block. Not bit-identical to
// linear_fast (different summation order). Host requirements as linear_fast.

// Threadgroups: (outDim, ceil(rows / kLinRows)) x kLinWideThreads.
template <typename L>
kernel void linear_wide(device const float *x                   [[buffer(0)]],
                        device const typename L::storage *w     [[buffer(1)]],
                        device float *y                         [[buffer(2)]],
                        constant LinearParams &p                [[buffer(3)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint tid   [[thread_index_in_threadgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float partial[kLinRows][kLinWideSimdgroups];
    uint o = tg.x;
    if (o >= p.outDim) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    float acc[kLinRows];
    lin_partials<L>(x, w, o * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    float s = lin_wide_reduce(acc, nr, partial, sg, lane);
    if (sg == 0 && lane < nr) y[(r0 + lane) * p.outStride + o] = s;
}

template [[host_name("linear_wide_f32")]] kernel void linear_wide<Load8F32>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint, uint);
template [[host_name("linear_wide_bf16")]] kernel void linear_wide<Load8BF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint, uint);
