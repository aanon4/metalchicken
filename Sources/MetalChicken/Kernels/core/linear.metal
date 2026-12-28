#include "../include/linear.h"

// y[r, o] = sum_i x[r, i] * w[o, i]  (PyTorch Linear layout, w is [out, in]).
// Grid: (outDim, rows). One thread per output element.
template <typename L>
kernel void linear(device const float *x                   [[buffer(0)]],
                   device const typename L::storage *w     [[buffer(1)]],
                   device float *y                         [[buffer(2)]],
                   constant LinearParams &p                [[buffer(3)]],
                   device const ushort *s                  [[buffer(4)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint o = gid.x, r = gid.y;
    if (o >= p.outDim || r >= p.rows) return;
    device const float *xr = x + r * p.inStride;
    uint base = o * p.wStride, group = 1u << p.groupShift;
    float acc = 0.0f;
    for (uint i = 0; i < p.inDim; ++i) acc = fma(xr[i], L::load(w, s, base + i, group), acc);
    y[r * p.outStride + o] = acc;
}


#define INSTANTIATE_LINEAR(SUFFIX, L, T)                                                                  \
template [[host_name("linear_" SUFFIX)]] kernel void linear<L>(                                              \
    device const float *, device const T *, device float *, constant LinearParams &, device const ushort *, uint2);
INSTANTIATE_LINEAR("f32", LoadF32, float)
INSTANTIATE_LINEAR("bf16", LoadBF16, ushort)
INSTANTIATE_LINEAR("int4", LoadInt4, uint)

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
// (even wStride, buffer offset % 4 == 0); for int4, inDim and wStride
// multiples of the group (a power of two; scales at buffer 4, its log2 in
// p.groupShift). Float kernels get a bound but unread scales buffer.

// Threadgroups: (ceil(outDim / (kLinOutsPerGroup * kLinFastOuts)), ceil(rows / R)) x (32 * kLinOutsPerGroup).
template <typename L, uint R>
kernel void linear_fast(device const float *x                   [[buffer(0)]],
                        device const typename L::storage *w     [[buffer(1)]],
                        device float *y                         [[buffer(2)]],
                        constant LinearParams &p                [[buffer(3)]],
                        device const ushort *s                  [[buffer(4)]],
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
    lin_partials_outs<L, kLinFastOuts, R>(x, w, s, p.groupShift, o0, outs, p.wStride, p.inDim / 8, p.inStride, r0, nr, lane, acc);
    for (uint c = 0; c < kLinFastOuts; ++c) {
        for (uint r = 0; r < R; ++r) {
            float s = simd_sum(acc[c][r]);
            if (lane == 0 && c < outs && r < nr) y[(r0 + r) * p.outStride + o0 + c] = s;
        }
    }
}

// Up to three linears over the same x in one dispatch (decode: attention q,
// k and v): threadgroups [0, starts[1]) compute part 0, [starts[1],
// starts[2]) part 1, the rest part 2, each output exactly as linear_fast
// does (bit-identical). Parts share rows, inDim, inStride and the weight
// format; each has its own weights, scales, output and LinearParams.
// Threadgroups: (sum of each part's linear_fast width, ceil(rows / R)).
struct LinearMultiStarts { uint starts[3]; };

template <typename L, uint R>
kernel void linear_fast_multi(device const float *x                    [[buffer(0)]],
                              device const typename L::storage *w0     [[buffer(1)]],
                              device const typename L::storage *w1     [[buffer(2)]],
                              device const typename L::storage *w2     [[buffer(3)]],
                              device float *y0                         [[buffer(4)]],
                              device float *y1                         [[buffer(5)]],
                              device float *y2                         [[buffer(6)]],
                              device const ushort *s0                  [[buffer(7)]],
                              device const ushort *s1                  [[buffer(8)]],
                              device const ushort *s2                  [[buffer(9)]],
                              constant LinearParams *ps                [[buffer(10)]],
                              constant LinearMultiStarts &st           [[buffer(11)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint part = tg.x >= st.starts[2] ? 2 : tg.x >= st.starts[1] ? 1 : 0;
    constant LinearParams &p = ps[part];
    device const typename L::storage *w = part == 0 ? w0 : part == 1 ? w1 : w2;
    device const ushort *s = part == 0 ? s0 : part == 1 ? s1 : s2;
    device float *y = part == 0 ? y0 : part == 1 ? y1 : y2;
    uint o0 = ((tg.x - st.starts[part]) * kLinOutsPerGroup + sg) * kLinFastOuts;
    if (o0 >= p.outDim) return;
    uint outs = min(kLinFastOuts, p.outDim - o0);
    uint r0 = tg.y * R;
    uint nr = min(R, p.rows - r0);
    float acc[kLinFastOuts][R];
    lin_partials_outs<L, kLinFastOuts, R>(x, w, s, p.groupShift, o0, outs, p.wStride, p.inDim / 8, p.inStride, r0, nr, lane, acc);
    for (uint c = 0; c < kLinFastOuts; ++c) {
        for (uint r = 0; r < R; ++r) {
            float v = simd_sum(acc[c][r]);
            if (lane == 0 && c < outs && r < nr) y[(r0 + r) * p.outStride + o0 + c] = v;
        }
    }
}

// SwiGLU input half in one dispatch: y[r, o] = act(gate[o] . x[r]) * (up[o] . x[r]) (act: glu_act, SiLU or GELU-tanh),
// each dot product computed exactly as linear_fast does, and silu as `swiglu`,
// so the result is bit-identical to linear_fast (gate), linear_fast (up),
// swiglu. Gate and up share wStride. Grid as linear_fast (R rows per block), with
// kLinGluOuts outputs per simdgroup.
template <typename L, uint R>
kernel void linear_swiglu_fast(device const float *x                   [[buffer(0)]],
                               device const typename L::storage *wg    [[buffer(1)]],
                               device const typename L::storage *wu    [[buffer(2)]],
                               device float *y                         [[buffer(3)]],
                               constant LinearParams &p                [[buffer(4)]],
                               device const ushort *sg_                [[buffer(5)]],
                               device const ushort *su                 [[buffer(6)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint o0 = (tg.x * kLinOutsPerGroup + sg) * kLinGluOuts;
    if (o0 >= p.outDim) return;
    uint outs = min(kLinGluOuts, p.outDim - o0);
    uint r0 = tg.y * R;
    uint nr = min(R, p.rows - r0);
    uint words = p.inDim / 8;
    float accG[kLinGluOuts][R], accU[kLinGluOuts][R];
    lin_partials_outs<L, kLinGluOuts, R>(x, wg, sg_, p.groupShift, o0, outs, p.wStride, words, p.inStride, r0, nr, lane, accG);
    lin_partials_outs<L, kLinGluOuts, R>(x, wu, su, p.groupShift, o0, outs, p.wStride, words, p.inStride, r0, nr, lane, accU);
    for (uint c = 0; c < kLinGluOuts; ++c) {
        for (uint r = 0; r < R; ++r) {
            float g = simd_sum(accG[c][r]), u = simd_sum(accU[c][r]);
            if (lane == 0 && c < outs && r < nr) y[(r0 + r) * p.outStride + o0 + c] = glu_act(g, p.activation) * u;
        }
    }
}

#define INSTANTIATE_LINEAR_FAST(SUFFIX, RS, L, T, R)                                                             \
template [[host_name("linear_fast_r" RS "_" SUFFIX)]] kernel void linear_fast<L, R>(                        \
    device const float *, device const T *, device float *, constant LinearParams &, device const ushort *, \
    uint2, uint, uint);
INSTANTIATE_LINEAR_FAST("f32", "1", Load8F32, float, 1)
INSTANTIATE_LINEAR_FAST("bf16", "1", Load8BF16, ushort, 1)
INSTANTIATE_LINEAR_FAST("int4", "1", Load8Int4, uint, 1)
INSTANTIATE_LINEAR_FAST("f32", "2", Load8F32, float, 2)
INSTANTIATE_LINEAR_FAST("bf16", "2", Load8BF16, ushort, 2)
INSTANTIATE_LINEAR_FAST("int4", "2", Load8Int4, uint, 2)
INSTANTIATE_LINEAR_FAST("f32", "4", Load8F32, float, 4)
INSTANTIATE_LINEAR_FAST("bf16", "4", Load8BF16, ushort, 4)
INSTANTIATE_LINEAR_FAST("int4", "4", Load8Int4, uint, 4)
INSTANTIATE_LINEAR_FAST("f32", "8", Load8F32, float, 8)
INSTANTIATE_LINEAR_FAST("bf16", "8", Load8BF16, ushort, 8)
INSTANTIATE_LINEAR_FAST("int4", "8", Load8Int4, uint, 8)
#define INSTANTIATE_LINEAR_MULTI(SUFFIX, RS, L, T, R)                                                      \
template [[host_name("linear_fast_multi_r" RS "_" SUFFIX)]] kernel void linear_fast_multi<L, R>(           \
    device const float *, device const T *, device const T *, device const T *, device float *,             \
    device float *, device float *, device const ushort *, device const ushort *, device const ushort *,    \
    constant LinearParams *, constant LinearMultiStarts &, uint2, uint, uint);
INSTANTIATE_LINEAR_MULTI("f32", "1", Load8F32, float, 1)
INSTANTIATE_LINEAR_MULTI("bf16", "1", Load8BF16, ushort, 1)
INSTANTIATE_LINEAR_MULTI("int4", "1", Load8Int4, uint, 1)
INSTANTIATE_LINEAR_MULTI("f32", "2", Load8F32, float, 2)
INSTANTIATE_LINEAR_MULTI("bf16", "2", Load8BF16, ushort, 2)
INSTANTIATE_LINEAR_MULTI("int4", "2", Load8Int4, uint, 2)
INSTANTIATE_LINEAR_MULTI("f32", "4", Load8F32, float, 4)
INSTANTIATE_LINEAR_MULTI("bf16", "4", Load8BF16, ushort, 4)
INSTANTIATE_LINEAR_MULTI("int4", "4", Load8Int4, uint, 4)
INSTANTIATE_LINEAR_MULTI("f32", "8", Load8F32, float, 8)
INSTANTIATE_LINEAR_MULTI("bf16", "8", Load8BF16, ushort, 8)
INSTANTIATE_LINEAR_MULTI("int4", "8", Load8Int4, uint, 8)
#define INSTANTIATE_SWIGLU(SUFFIX, RS, L, T, R)                                                           \
template [[host_name("linear_swiglu_fast_r" RS "_" SUFFIX)]] kernel void linear_swiglu_fast<L, R>(          \
    device const float *, device const T *, device const T *, device float *, constant LinearParams &,      \
    device const ushort *, device const ushort *, uint2, uint, uint);
INSTANTIATE_SWIGLU("f32", "1", Load8F32, float, 1)
INSTANTIATE_SWIGLU("bf16", "1", Load8BF16, ushort, 1)
INSTANTIATE_SWIGLU("int4", "1", Load8Int4, uint, 1)
INSTANTIATE_SWIGLU("f32", "2", Load8F32, float, 2)
INSTANTIATE_SWIGLU("bf16", "2", Load8BF16, ushort, 2)
INSTANTIATE_SWIGLU("int4", "2", Load8Int4, uint, 2)
INSTANTIATE_SWIGLU("f32", "4", Load8F32, float, 4)
INSTANTIATE_SWIGLU("bf16", "4", Load8BF16, ushort, 4)
INSTANTIATE_SWIGLU("int4", "4", Load8Int4, uint, 4)
INSTANTIATE_SWIGLU("f32", "8", Load8F32, float, 8)
INSTANTIATE_SWIGLU("bf16", "8", Load8BF16, ushort, 8)
INSTANTIATE_SWIGLU("int4", "8", Load8Int4, uint, 8)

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
                        device const ushort *s                  [[buffer(4)]],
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
    lin_partials<L>(x, w, s, p.groupShift, o * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    float sum = lin_wide_reduce(acc, nr, partial, sg, lane);
    if (sg == 0 && lane < nr) y[(r0 + lane) * p.outStride + o] = sum;
}

#define INSTANTIATE_WIDE(SUFFIX, L, T)                                                                    \
template [[host_name("linear_wide_" SUFFIX)]] kernel void linear_wide<L>(                                    \
    device const float *, device const T *, device float *, constant LinearParams &, device const ushort *, \
    uint2, uint, uint, uint);
INSTANTIATE_WIDE("f32", Load8F32, float)
INSTANTIATE_WIDE("bf16", Load8BF16, ushort)
INSTANTIATE_WIDE("int4", Load8Int4, uint)
