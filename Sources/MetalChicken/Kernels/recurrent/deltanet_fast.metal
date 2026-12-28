#include "../include/recurrent.h"

// ---- Gated DeltaNet recurrence, state in registers ------------------------------------
//
// Fast path of deltanet_recurrent (recurrent/deltanet.metal stays the
// reference): same buffers, parameters and results layout. One simdgroup
// per state column (j, value head h); lane l keeps rows l, l + 32, ... of
// the column in registers for the whole chunk, so the state is read and
// written once per chunk instead of twice per token. Per token:
//   s *= decay;  mem = sum_i s_i k_i;  delta = (v_j - mem) * beta;
//   s += k delta;  out_j = sum_i s_i q_i
// with the two sums over lanes by simd_sum (a different order than the
// reference: close, not equal). The state between chunks is stored as
// float, so results do not depend on the chunking.
// R = rows per lane is a compile-time constant (instantiated for 1, 2, 4
// and 8; the host picks the smallest with 32 R >= kDim), so the per-lane
// arrays stay in registers: indexed by a runtime count they spilled to
// memory (measured 19.3 ms for 512 tokens at the Qwen4 shape).
// The state is stored column by column ([vHeads, vDim, kDim]), so a
// simdgroup reads and writes its column as contiguous memory.

constant uint kDNColumnsPerGroup = 4;  // simdgroups per threadgroup (Ops.deltaNetColumnsPerGroup)

// Grid: (ceil(vDim / kDNColumnsPerGroup), vHeads) x (32 * kDNColumnsPerGroup).
template <uint R>
kernel void deltanet_recurrent_fast(device const float *qn       [[buffer(0)]],
                                    device const float *kn       [[buffer(1)]],
                                    device const float *conv     [[buffer(2)]],
                                    device const float *beta     [[buffer(3)]],
                                    device const float *decay    [[buffer(4)]],
                                    device const float *stateIn  [[buffer(5)]],
                                    device float *stateOut       [[buffer(6)]],
                                    device float *core           [[buffer(7)]],
                                    constant DeltaParams &p      [[buffer(8)]],
                                    device float *stateMid       [[buffer(9)]],
                                    constant uint2 &midTokens    [[buffer(10)]],
                                    device float *stateMid2      [[buffer(11)]],
                                    uint2 tg  [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]])
{
    uint j = tg.x * kDNColumnsPerGroup + sg, h = tg.y;
    if (j >= p.vDim || h >= p.vHeads) return;
    uint kh = h / (p.vHeads / p.kHeads);
    uint base = h * p.kDim * p.vDim;
    float s[R];
    for (uint m = 0; m < R; ++m) {
        uint i = lane + 32 * m;
        s[m] = i < p.kDim ? stateIn[base + j * p.kDim + i] : 0.0f;
    }
    uint vOff = 2 * p.kHeads * p.kDim + h * p.vDim + j;
    for (uint t = 0; t < p.tokens; ++t) {
        device const float *k = kn + (t * p.kHeads + kh) * p.kDim;
        device const float *q = qn + (t * p.kHeads + kh) * p.kDim;
        float kv[R], qv[R];
        for (uint m = 0; m < R; ++m) {
            uint i = lane + 32 * m;
            kv[m] = i < p.kDim ? k[i] : 0.0f;
            qv[m] = i < p.kDim ? q[i] : 0.0f;
        }
        float d = decay[t * p.vHeads + h];
        float mem = 0.0f;
        for (uint m = 0; m < R; ++m) { s[m] *= d; mem = fma(s[m], kv[m], mem); }
        mem = simd_sum(mem);
        float delta = (conv[t * p.convDim + vOff] - mem) * beta[t * p.vHeads + h];
        float o = 0.0f;
        for (uint m = 0; m < R; ++m) { s[m] = fma(kv[m], delta, s[m]); o = fma(s[m], qv[m], o); }
        o = simd_sum(o);
        if (lane == 0) core[(t * p.vHeads + h) * p.vDim + j] = o;
        if (any(t == midTokens)) {   // state after this token (as deltanet_recurrent)
            device float *mid = t == midTokens.x ? stateMid : stateMid2;
            for (uint m = 0; m < R; ++m) {
                uint i = lane + 32 * m;
                if (i < p.kDim) mid[base + j * p.kDim + i] = s[m];
            }
        }
    }
    for (uint m = 0; m < R; ++m) {
        uint i = lane + 32 * m;
        if (i < p.kDim) stateOut[base + j * p.kDim + i] = s[m];
    }
}

#define INSTANTIATE_DN_FAST(SUFFIX, R)                                                                          \
template [[host_name("deltanet_recurrent_fast_" SUFFIX)]] kernel void deltanet_recurrent_fast<R>(             \
    device const float *, device const float *, device const float *, device const float *, device const float *, \
    device const float *, device float *, device float *, constant DeltaParams &, device float *, constant uint2 &, \
    device float *, uint2, uint, uint);

INSTANTIATE_DN_FAST("r1", 1)
INSTANTIATE_DN_FAST("r2", 2)
INSTANTIATE_DN_FAST("r4", 4)
INSTANTIATE_DN_FAST("r8", 8)
