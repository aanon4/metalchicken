#include "../include/core.h"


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
// One simdgroup per output o and block of up to kLinRows input rows: lane l
// takes 8-element words l, l + 32, ... of w[o] (contiguous reads across the
// simdgroup), each word read once and applied to every row of the block;
// partials are combined with simd_sum. Each row's result is computed the
// same way whatever the block, so chunking never changes a bit. Summation
// order differs from `linear` (the reference), so results are close, not equal.
// Host requirements: inDim % 8 == 0; for BF16, weight rows 4-byte aligned
// (even wStride, buffer offset % 4 == 0).

constant uint kLinRows = 8;
constant uint kLinOutsPerGroup = 4;   // simdgroups per threadgroup

struct Dot8F32 {
    typedef float storage;
    static void load(device const float *p, uint e, thread float *w) {
        for (uint j = 0; j < 8; ++j) w[j] = p[e + j];
    }
};
struct Dot8BF16 {
    typedef ushort storage;
    static void load(device const ushort *p, uint e, thread float *w) {
        device const uint *u = (device const uint *)(p + e);
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            w[2 * j] = as_type<float>(v << 16);
            w[2 * j + 1] = as_type<float>(v & 0xffff0000u);
        }
    }
};

// Threadgroups: (ceil(outDim / kLinOutsPerGroup), ceil(rows / kLinRows)) x (32 * kLinOutsPerGroup).
template <typename L>
kernel void linear_fast(device const float *x                   [[buffer(0)]],
                        device const typename L::storage *w     [[buffer(1)]],
                        device float *y                         [[buffer(2)]],
                        constant LinearParams &p                [[buffer(3)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]])
{
    uint o = tg.x * kLinOutsPerGroup + sg;
    if (o >= p.outDim) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    uint words = p.inDim / 8, base = o * p.wStride;
    float acc[kLinRows];
    for (uint r = 0; r < kLinRows; ++r) acc[r] = 0.0f;
    float wv[8];
    for (uint k = lane; k < words; k += 32) {
        L::load(w, base + 8 * k, wv);
        for (uint r = 0; r < nr; ++r) {
            device const float *xr = x + (r0 + r) * p.inStride + 8 * k;
            float a = acc[r];
            for (uint j = 0; j < 8; ++j) a = fma(wv[j], xr[j], a);
            acc[r] = a;
        }
    }
    for (uint r = 0; r < nr; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0) y[(r0 + r) * p.outStride + o] = s;
    }
}

// SwiGLU input half in one dispatch: y[r, o] = silu(gate[o] . x[r]) * (up[o] . x[r]),
// each dot product computed exactly as linear_fast does, and silu as `swiglu`,
// so the result is bit-identical to linear_fast (gate), linear_fast (up),
// swiglu. Gate and up share wStride. Grid as linear_fast.
template <typename L>
kernel void linear_swiglu_fast(device const float *x                   [[buffer(0)]],
                               device const typename L::storage *wg    [[buffer(1)]],
                               device const typename L::storage *wu    [[buffer(2)]],
                               device float *y                         [[buffer(3)]],
                               constant LinearParams &p                [[buffer(4)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint o = tg.x * kLinOutsPerGroup + sg;
    if (o >= p.outDim) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    uint words = p.inDim / 8, base = o * p.wStride;
    float accG[kLinRows], accU[kLinRows];
    for (uint r = 0; r < kLinRows; ++r) { accG[r] = 0.0f; accU[r] = 0.0f; }
    float gv[8], uv[8];
    for (uint k = lane; k < words; k += 32) {
        L::load(wg, base + 8 * k, gv);
        L::load(wu, base + 8 * k, uv);
        for (uint r = 0; r < nr; ++r) {
            device const float *xr = x + (r0 + r) * p.inStride + 8 * k;
            float a = accG[r], b = accU[r];
            for (uint j = 0; j < 8; ++j) { a = fma(gv[j], xr[j], a); b = fma(uv[j], xr[j], b); }
            accG[r] = a; accU[r] = b;
        }
    }
    for (uint r = 0; r < nr; ++r) {
        float g = simd_sum(accG[r]), u = simd_sum(accU[r]);
        if (lane == 0) y[(r0 + r) * p.outStride + o] = (g / (1.0f + exp(-g))) * u;
    }
}

template [[host_name("linear_fast_f32")]] kernel void linear_fast<Dot8F32>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_bf16")]] kernel void linear_fast<Dot8BF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_swiglu_fast_f32")]] kernel void linear_swiglu_fast<Dot8F32>(
    device const float *, device const float *, device const float *, device float *, constant LinearParams &,
    uint2, uint, uint);
template [[host_name("linear_swiglu_fast_bf16")]] kernel void linear_swiglu_fast<Dot8BF16>(
    device const float *, device const ushort *, device const ushort *, device float *, constant LinearParams &,
    uint2, uint, uint);
