#include "../include/recurrent.h"

// ---- Gated DeltaNet recurrence, state in registers ------------------------------------
//
// Fast path of deltanet_recurrent (recurrent/deltanet.metal stays the
// reference): same buffers, parameters and results layout. A simdgroup has
// state columns j, j + 1 of value head h; lane l keeps their rows l, l + 32, ...
// in registers for the whole chunk, so the state is read and written once per
// chunk instead of twice per token. Per token:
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

// A simdgroup takes two neighbouring columns: they share k and q, and more sums are
// under way at once. The next token's inputs are loaded before this one's
// arithmetic. M5 Max, Qwen4's shape, us at 1 / 8 / 16 tokens: one column 10.3 / 18.2 / 31.6,
// this 11.2 / 13.5 / 20.6; only reading and writing the state 9.7. No faster: four
// columns, lanes holding four neighbouring rows.

constant uint kDNColumns = 2;          // state columns per simdgroup (Ops.deltaNetColumns)
constant uint kDNColumnGroups = 4;     // simdgroups per threadgroup (Ops.deltaNetColumnGroups)

// One token's inputs for a lane's rows of two columns.
template <uint R>
struct DeltaStep {
    float k[R], q[R];
    float2 v;
    float decay, beta;
};

// Grid: (ceil(vDim / 8), vHeads) x 128; vDim is even.
template <uint R, bool Whole>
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
    uint j = (tg.x * kDNColumnGroups + sg) * kDNColumns, h = tg.y;
    if (j >= p.vDim || h >= p.vHeads) return;
    uint kh = h / (p.vHeads / p.kHeads);
    uint base = (h * p.vDim + j) * p.kDim + lane, keys = kh * p.kDim + lane;
    uint vOff = 2 * p.kHeads * p.kDim + h * p.vDim + j;
    auto held = [&](uint m) { return Whole || lane + 32 * m < p.kDim; };
    auto store = [&](device float *to, thread const float2 *s) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < R; ++m)
            if (held(m)) {
                to[base + 32 * m] = s[m].x;
                to[base + p.kDim + 32 * m] = s[m].y;
            }
    };
    auto load = [&](uint t, thread DeltaStep<R> &a) {
        uint row = t * p.kHeads * p.kDim + keys;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < R; ++m) {
            a.k[m] = held(m) ? kn[row + 32 * m] : 0.0f;
            a.q[m] = held(m) ? qn[row + 32 * m] : 0.0f;
        }
        a.v = float2(*(device const packed_float2 *)(conv + t * p.convDim + vOff));
        a.decay = decay[t * p.vHeads + h];
        a.beta = beta[t * p.vHeads + h];
    };
    float2 s[R];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < R; ++m) s[m] = held(m) ? float2(stateIn[base + 32 * m], stateIn[base + p.kDim + 32 * m]) : 0.0f;
    DeltaStep<R> next;
    load(0, next);
    for (uint t = 0; t < p.tokens; ++t) {
        DeltaStep<R> a = next;
        load(min(t + 1, p.tokens - 1), next);
        float2 mem = 0.0f, o = 0.0f;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < R; ++m) { s[m] *= a.decay; mem = fma(s[m], float2(a.k[m]), mem); }
        float2 delta = (a.v - simd_sum(mem)) * a.beta;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < R; ++m) { s[m] = fma(float2(a.k[m]), delta, s[m]); o = fma(s[m], float2(a.q[m]), o); }
        o = simd_sum(o);
        if (lane == 0) *(device packed_float2 *)(core + (t * p.vHeads + h) * p.vDim + j) = o;
        if (any(t == midTokens)) store(t == midTokens.x ? stateMid : stateMid2, s);   // as deltanet_recurrent
    }
    store(stateOut, s);
}

// _whole: kDim is 32 R, so every lane holds R rows of a column.
#define INSTANTIATE_DN_FAST(SUFFIX, R, WHOLE)                                                                 \
template [[host_name("deltanet_recurrent_fast_" SUFFIX)]] kernel void deltanet_recurrent_fast<R, WHOLE>(      \
    device const float *, device const float *, device const float *, device const float *, device const float *, \
    device const float *, device float *, device float *, constant DeltaParams &, device float *, constant uint2 &, \
    device float *, uint2, uint, uint);

INSTANTIATE_DN_FAST("r1", 1, false)
INSTANTIATE_DN_FAST("r2", 2, false)
INSTANTIATE_DN_FAST("r4", 4, false)
INSTANTIATE_DN_FAST("r8", 8, false)
INSTANTIATE_DN_FAST("r1_whole", 1, true)
INSTANTIATE_DN_FAST("r2_whole", 2, true)
INSTANTIATE_DN_FAST("r4_whole", 4, true)
INSTANTIATE_DN_FAST("r8_whole", 8, true)
