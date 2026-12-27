#include "../include/hyper.h"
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
// wStride; wd may be int4 (scales sd, p.groupShift) beside a float wi
// (LI); p.outDim = rank.
// Threadgroups: (rank + injectOuts, ceil(rows / kLinRows)) x kLinWideThreads.
template <typename L, typename LI>
kernel void hc_down_inject(device const float *xn                 [[buffer(0)]],
                           device const typename L::storage *wd   [[buffer(1)]],
                           device const typename LI::storage *wi  [[buffer(2)]],
                           device float *down                     [[buffer(3)]],
                           device float *inject                   [[buffer(4)]],
                           constant LinearParams &p               [[buffer(5)]],
                           constant uint &injectOuts              [[buffer(6)]],
                           constant float &scale                  [[buffer(7)]],
                           device const ushort *sd                [[buffer(8)]],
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
    if (isDown) lin_partials<L>(xn, wd, sd, p.groupShift, o * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    else lin_partials<LI>(xn, wi, nullptr, 0, (o - p.outDim) * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    float s = lin_wide_reduce(acc, nr, partial, sg, lane);
    if (sg == 0 && lane < nr) {
        if (isDown) down[(r0 + lane) * p.outDim + o] = silu_f(s * scale);
        else inject[(r0 + lane) * injectOuts + (o - p.outDim)] = s;
    }
}

// mixed[r, j] = mean over s of sigmoid(wu[s*h + j] . down[r]) * xn[r, s*h + j]
// (linear_fast for the up projection, then hc_mix). One simdgroup per
// kHcUpOuts consecutive hidden indices j (for each stream s, outputs
// s*h + j are consecutive: lin_partials_outs) and block of R rows (fixed
// at compile time, as linear_fast's); p.outDim = streams * hidden; wu may
// be int4 (scales su, p.groupShift).
// Measured (M1 Pro, Qwen4 hyper read at 8 rows): 4 outputs per simdgroup
// (as linear_fast) 213 us, 1 output 194 (the old runtime row count: 237).
// Threadgroups: (ceil(hidden / (kLinOutsPerGroup * kHcUpOuts)), ceil(rows / R)) x (32 * kLinOutsPerGroup).
constant uint kHcUpOuts = 1;
template <typename L, uint R>
kernel void hc_up_mix(device const float *down                 [[buffer(0)]],
                      device const typename L::storage *wu     [[buffer(1)]],
                      device const float *xn                   [[buffer(2)]],
                      device float *mixed                      [[buffer(3)]],
                      constant LinearParams &p                 [[buffer(4)]],
                      constant HyperParams &hp                 [[buffer(5)]],
                      device const ushort *su                  [[buffer(6)]],
                      uint2 tg   [[threadgroup_position_in_grid]],
                      uint sg    [[simdgroup_index_in_threadgroup]],
                      uint lane  [[thread_index_in_simdgroup]])
{
    uint j0 = (tg.x * kLinOutsPerGroup + sg) * kHcUpOuts;
    if (j0 >= hp.hidden) return;
    uint outs = min(kHcUpOuts, hp.hidden - j0);
    uint r0 = tg.y * R;
    uint nr = min(R, p.rows - r0);
    uint w = hp.streams * hp.hidden;
    float mix[kHcUpOuts][R];
    for (uint c = 0; c < kHcUpOuts; ++c) for (uint r = 0; r < R; ++r) mix[c][r] = 0.0f;
    for (uint s = 0; s < hp.streams; ++s) {
        uint o0 = s * hp.hidden + j0;
        float acc[kHcUpOuts][R];
        lin_partials_outs<L, kHcUpOuts, R>(down, wu, su, p.groupShift, o0, outs, p.wStride, p.inDim / 8, p.inStride, r0, nr, lane, acc);
        for (uint c = 0; c < kHcUpOuts; ++c) {
            for (uint r = 0; r < R; ++r) {
                float u = simd_sum(acc[c][r]);
                mix[c][r] += sigmoid_f(u) * xn[(r0 + min(r, nr - 1)) * w + o0 + min(c, outs - 1)];
            }
        }
    }
    if (lane == 0) {
        for (uint c = 0; c < outs; ++c)
            for (uint r = 0; r < nr; ++r) mixed[(r0 + r) * hp.hidden + j0 + c] = mix[c][r] / float(hp.streams);
    }
}

#define INSTANTIATE_HC_DOWN(NAME, L, T, LI, TI)                                                              \
template [[host_name(NAME)]] kernel void hc_down_inject<L, LI>(                                              \
    device const float *, device const T *, device const TI *, device float *, device float *,               \
    constant LinearParams &, constant uint &, constant float &, device const ushort *, uint2, uint, uint, uint);

INSTANTIATE_HC_DOWN("hc_down_inject_f32", Load8F32, float, Load8F32, float)
INSTANTIATE_HC_DOWN("hc_down_inject_bf16", Load8BF16, ushort, Load8BF16, ushort)
// int4 down projection beside the float inject projection.
INSTANTIATE_HC_DOWN("hc_down_inject_int4_f32", Load8Int4, uint, Load8F32, float)
INSTANTIATE_HC_DOWN("hc_down_inject_int4_bf16", Load8Int4, uint, Load8BF16, ushort)

#define INSTANTIATE_HC_UP(SUFFIX, RS, L, T, R)                                                               \
template [[host_name("hc_up_mix_r" RS "_" SUFFIX)]] kernel void hc_up_mix<L, R>(                           \
    device const float *, device const T *, device const float *, device float *, constant LinearParams &,   \
    constant HyperParams &, device const ushort *, uint2, uint, uint);

INSTANTIATE_HC_UP("f32", "1", Load8F32, float, 1)
INSTANTIATE_HC_UP("bf16", "1", Load8BF16, ushort, 1)
INSTANTIATE_HC_UP("f32", "2", Load8F32, float, 2)
INSTANTIATE_HC_UP("bf16", "2", Load8BF16, ushort, 2)
INSTANTIATE_HC_UP("f32", "4", Load8F32, float, 4)
INSTANTIATE_HC_UP("bf16", "4", Load8BF16, ushort, 4)
INSTANTIATE_HC_UP("f32", "8", Load8F32, float, 8)
INSTANTIATE_HC_UP("bf16", "8", Load8BF16, ushort, 8)
INSTANTIATE_HC_UP("int4", "1", Load8Int4, uint, 1)
INSTANTIATE_HC_UP("int4", "2", Load8Int4, uint, 2)
INSTANTIATE_HC_UP("int4", "4", Load8Int4, uint, 4)
INSTANTIATE_HC_UP("int4", "8", Load8Int4, uint, 8)
