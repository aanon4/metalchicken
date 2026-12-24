#include "../include/hybrid.h"
#include "../include/linear.h"

// ---- hyper-connections -------------------------------------------------------------

// streams[t, s*h + j] = x[t, j]. Grid: (streams * hidden, tokens).
kernel void hc_expand(device const float *x     [[buffer(0)]],
                      device float *streams     [[buffer(1)]],
                      constant HyperParams &p   [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (i >= p.streams * p.hidden || t >= p.tokens) return;
    streams[t * p.streams * p.hidden + i] = x[t * p.hidden + i % p.hidden];
}

// mixed[t, j] = mean over s of sigmoid(up[t, s*h + j]) * xn[t, s*h + j].
// Grid: (hidden, tokens).
kernel void hc_mix(device const float *xn       [[buffer(0)]],
                   device const float *up       [[buffer(1)]],
                   device float *mixed          [[buffer(2)]],
                   constant HyperParams &p      [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.hidden || t >= p.tokens) return;
    uint w = p.streams * p.hidden;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; ++s) acc += sigmoid_f(up[t * w + s * p.hidden + j]) * xn[t * w + s * p.hidden + j];
    mixed[t * p.hidden + j] = acc / float(p.streams);
}

// streams[t, s*h + j] += y[t, j] * 2 * sigmoid(inject[t, s] / streams).
// Grid: (streams * hidden, tokens).
kernel void hc_write(device float *streams       [[buffer(0)]],
                     device const float *y       [[buffer(1)]],
                     device const float *inject  [[buffer(2)]],
                     constant HyperParams &p     [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (i >= p.streams * p.hidden || t >= p.tokens) return;
    uint s = i / p.hidden, j = i % p.hidden;
    float wgt = 2.0f * sigmoid_f(inject[t * p.streams + s] / float(p.streams));
    streams[t * p.streams * p.hidden + i] += y[t * p.hidden + j] * wgt;
}

// ---- fused decode reads (Ops.fusedDecode) ----------------------------------------
//
// Bit-identical to the dispatches they replace: each output is computed
// with the same loops (include/linear.h) and the same element-wise code.

// down[r, o] = silu(scale * (wd[o] . xn[r])) for o < rank (linear_wide +
// scale_silu), and inject[r, o - rank] = wi[o - rank] . xn[r] for the
// injectOuts outputs after them (linear_wide): one dispatch, so the tiny
// inject projection runs alongside the down projection. wd and wi share
// dtype and wStride; p.outDim = rank.
// Threadgroups: (rank + injectOuts, ceil(rows / kLinRows)) x kLinWideThreads.
template <typename L>
kernel void hc_down_inject(device const float *xn                 [[buffer(0)]],
                           device const typename L::storage *wd   [[buffer(1)]],
                           device const typename L::storage *wi   [[buffer(2)]],
                           device float *down                     [[buffer(3)]],
                           device float *inject                   [[buffer(4)]],
                           constant LinearParams &p               [[buffer(5)]],
                           constant uint &injectOuts              [[buffer(6)]],
                           constant float &scale                  [[buffer(7)]],
                           uint2 tg   [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float partial[kLinRows][kLinWideSimdgroups];
    uint o = tg.x;
    if (o >= p.outDim + injectOuts) return;
    bool isDown = o < p.outDim;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    float acc[kLinRows];
    if (isDown) lin_partials<L>(xn, wd, o * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    else lin_partials<L>(xn, wi, (o - p.outDim) * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    float s = lin_wide_reduce(acc, nr, partial, sg, lane);
    if (sg == 0 && lane < nr) {
        if (isDown) down[(r0 + lane) * p.outDim + o] = silu_f(s * scale);
        else inject[(r0 + lane) * injectOuts + (o - p.outDim)] = s;
    }
}

// mixed[r, j] = mean over s of sigmoid(wu[s*h + j] . down[r]) * xn[r, s*h + j]
// (linear_fast for the up projection, then hc_mix). One simdgroup per
// hidden index j and block of rows; p.outDim = streams * hidden.
// Threadgroups: (ceil(hidden / kLinOutsPerGroup), ceil(rows / kLinRows)) x (32 * kLinOutsPerGroup).
template <typename L>
kernel void hc_up_mix(device const float *down                 [[buffer(0)]],
                      device const typename L::storage *wu     [[buffer(1)]],
                      device const float *xn                   [[buffer(2)]],
                      device float *mixed                      [[buffer(3)]],
                      constant LinearParams &p                 [[buffer(4)]],
                      constant HyperParams &hp                 [[buffer(5)]],
                      uint2 tg   [[threadgroup_position_in_grid]],
                      uint sg    [[simdgroup_index_in_threadgroup]],
                      uint lane  [[thread_index_in_simdgroup]])
{
    uint j = tg.x * kLinOutsPerGroup + sg;
    if (j >= hp.hidden) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    uint w = hp.streams * hp.hidden;
    float mix[kLinRows];
    for (uint r = 0; r < kLinRows; ++r) mix[r] = 0.0f;
    for (uint s = 0; s < hp.streams; ++s) {
        uint o = s * hp.hidden + j;
        float acc[kLinRows];
        lin_partials<L>(down, wu, o * p.wStride, p.inDim / 8, p.inStride, r0, nr, lane, 32, acc);
        for (uint r = 0; r < nr; ++r) {
            float u = simd_sum(acc[r]);
            mix[r] += sigmoid_f(u) * xn[(r0 + r) * w + o];
        }
    }
    if (lane == 0) {
        for (uint r = 0; r < nr; ++r) mixed[(r0 + r) * hp.hidden + j] = mix[r] / float(hp.streams);
    }
}

#define INSTANTIATE_HC_FUSED(SUFFIX, L, T)                                                                   \
template [[host_name("hc_down_inject_" SUFFIX)]] kernel void hc_down_inject<L>(                            \
    device const float *, device const T *, device const T *, device float *, device float *,                \
    constant LinearParams &, constant uint &, constant float &, uint2, uint, uint, uint);                    \
template [[host_name("hc_up_mix_" SUFFIX)]] kernel void hc_up_mix<L>(                                      \
    device const float *, device const T *, device const float *, device float *, constant LinearParams &,   \
    constant HyperParams &, uint2, uint, uint);

INSTANTIATE_HC_FUSED("f32", Load8F32, float)
INSTANTIATE_HC_FUSED("bf16", Load8BF16, ushort)
