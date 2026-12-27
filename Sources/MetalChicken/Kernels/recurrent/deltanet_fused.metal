#include "../include/recurrent.h"
#include "../include/linear.h"

// ---- fused DeltaNet decode kernels (Ops.fusedDecode) --------------------------------
//
// Each is bit-identical to the dispatches it replaces (FusedKernelTests):
// the same operations in the same order, with intermediate values kept as
// the float they would have been stored as.

// beta, decay of value head h (deltanet_gates) from the b and a projections
// (linear_wide, include/linear.h) of x. p describes the b projection
// (outDim = vHeads); a has the same shape and row stride.
// Threadgroups: (vHeads, ceil(rows / kLinRows)) x kLinWideThreads.
template <typename L, typename G>
kernel void deltanet_ba_gates(device const float *x                   [[buffer(0)]],
                              device const typename L::storage *wb    [[buffer(1)]],
                              device const typename L::storage *wa    [[buffer(2)]],
                              device const typename G::storage *aLog  [[buffer(3)]],
                              device const typename G::storage *dtBias [[buffer(4)]],
                              device float *beta                      [[buffer(5)]],
                              device float *decay                     [[buffer(6)]],
                              constant LinearParams &p                [[buffer(7)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float partial[kLinRows][kLinWideSimdgroups];
    uint h = tg.x;
    if (h >= p.outDim) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    float acc[kLinRows];
    lin_partials<L>(x, wb, nullptr, 0, h * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    float b = lin_wide_reduce(acc, nr, partial, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);   // partial is reused
    lin_partials<L>(x, wa, nullptr, 0, h * p.wStride, p.inDim / 8, p.inStride, r0, nr, tid, kLinWideThreads, acc);
    float a = lin_wide_reduce(acc, nr, partial, sg, lane);
    if (sg == 0 && lane < nr) {
        uint i = (r0 + lane) * p.outDim + h;
        beta[i] = sigmoid_f(b);
        float g = -exp(G::load(aLog, h)) * softplus_f(a + G::load(dtBias, h));
        decay[i] = exp(g);
    }
}

// causal_conv_silu + conv_state_update + deltanet_qk_norm. One simdgroup
// per block of kDim channels of the conv output (q heads, then k heads,
// then the rest); lane l takes channels l, l + 32, ... of its block, all
// tokens: their outputs, their state rows and, for a q or k head, the
// normalised rows (sums in deltanet_qk_norm's order).
// Threadgroups: ceil(convDim / kDim) x 32.
template <typename L>
kernel void deltanet_conv_norm(device const float *x               [[buffer(0)]],
                               device const float *stateIn         [[buffer(1)]],
                               device const typename L::storage *w [[buffer(2)]],
                               device float *out                   [[buffer(3)]],
                               device float *stateOut              [[buffer(4)]],
                               device float *qn                    [[buffer(5)]],
                               device float *kn                    [[buffer(6)]],
                               constant ConvParams &p              [[buffer(7)]],
                               constant DeltaParams &dp            [[buffer(8)]],
                               uint blk  [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]])
{
    uint first = blk * dp.kDim;
    if (first >= p.channels) return;
    uint end = min(first + dp.kDim, p.channels);
    for (uint c = first + lane; c < end; c += 32) {
        for (uint t = 0; t < p.tokens; ++t) {
            float acc = 0.0f;
            for (uint j = 0; j < p.taps; ++j) {
                int r = int(t) - int((p.taps - 1 - j) * p.dilation);
                float v = r >= 0 ? x[uint(r) * p.channels + c] : stateIn[uint(int(p.stateRows) + r) * p.channels + c];
                acc += L::load(w, c * p.taps + j) * v;
            }
            out[t * p.channels + c] = silu_f(acc);
        }
        for (uint s = 0; s < p.stateRows; ++s) {
            uint r = p.tokens + s;
            stateOut[s * p.channels + c] = r < p.stateRows ? stateIn[r * p.channels + c] : x[(r - p.stateRows) * p.channels + c];
        }
    }
    if (blk >= 2 * dp.kHeads) return;
    bool isQ = blk < dp.kHeads;
    uint h = isQ ? blk : blk - dp.kHeads;
    float scale = rsqrt(float(dp.kDim));
    for (uint t = 0; t < p.tokens; ++t) {
        device const float *v = out + t * p.channels + first;   // this lane's own outputs
        float ss = 0.0f;
        for (uint i = lane; i < dp.kDim; i += 32) ss += v[i] * v[i];
        float inv = rsqrt(simd_sum(ss) + 1e-6f);
        device float *o = (isQ ? qn : kn) + (t * dp.kHeads + h) * dp.kDim;
        for (uint i = lane; i < dp.kDim; i += 32) o[i] = isQ ? (v[i] * inv) * scale : v[i] * inv;
    }
}

#define INSTANTIATE_DN_GATES(SUFFIX, L, T, G, U)                                                              \
template [[host_name("deltanet_ba_gates_" SUFFIX)]] kernel void deltanet_ba_gates<L, G>(                     \
    device const float *, device const T *, device const T *, device const U *, device const U *,            \
    device float *, device float *, constant LinearParams &, uint2, uint, uint, uint);

INSTANTIATE_DN_GATES("f32_f32", Load8F32, float, LoadF32, float)
INSTANTIATE_DN_GATES("f32_bf16", Load8F32, float, LoadBF16, ushort)
INSTANTIATE_DN_GATES("bf16_f32", Load8BF16, ushort, LoadF32, float)
INSTANTIATE_DN_GATES("bf16_bf16", Load8BF16, ushort, LoadBF16, ushort)

template [[host_name("deltanet_conv_norm_f32")]] kernel void deltanet_conv_norm<LoadF32>(
    device const float *, device const float *, device const float *, device float *, device float *,
    device float *, device float *, constant ConvParams &, constant DeltaParams &, uint, uint);
template [[host_name("deltanet_conv_norm_bf16")]] kernel void deltanet_conv_norm<LoadBF16>(
    device const float *, device const float *, device const ushort *, device float *, device float *,
    device float *, device float *, constant ConvParams &, constant DeltaParams &, uint, uint);
