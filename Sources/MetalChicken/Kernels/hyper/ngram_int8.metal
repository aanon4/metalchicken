// Sums may be regrouped by the compiler (infinities and NaNs still count). The
// same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/hyper_codes.h"
#include "../include/expert_sum.h"

// The n-gram injection of prompt chunks over streams in BF16 (`HybridScratch.streams16`; otherwise
// ngram.metal and the general kernels). Its time is memory traffic, and most of what the separate
// kernels wrote and read again need not be: the gated value, and its norm, the convolution's
// input, are the value's row times one number for each stream. So ngram_gate_int8 leaves two
// numbers per stream, and ngram_conv_int8 works its inputs out from the value's rows.
//   ngram_codes, linear_codes (key and value, in halves), ngram_gate_int8, ngram_conv_int8 per sequence.

constant constexpr uint kNIThreads = 512;            // per row of ngram_gate_int8 and ngram_conv_int8

struct NGramInt8Params {
    uint rows, hidden, streams;
    uint write;      // 1: the last block's output goes into the streams first
    float eps, offset;
    uint taps, dilation;
};

// Rows of looked-up embeddings as codes (int8.h), a scale per 64 values; `to`: of whole 64s, zeros
// past the row's own `from` values. Threadgroups: rows x 32.
kernel void ngram_codes(device const float4 *x     [[buffer(0)]],
                        device char4 *codes        [[buffer(1)]],
                        device float *scales       [[buffer(2)]],
                        constant uint2 &size       [[buffer(3)]],   // from, to
                        uint r    [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]])
{
    uint from = size.x / 4, to = size.y / 4;
    for (uint at = lane; at < (to + 31) / 32 * 32; at += 32) {
        float4 v = at < from ? x[ulong(r) * from + at] : 0.0f;
        int8_store(v, at, size.y, 1.0f, codes + ulong(r) * to, scales + ulong(r) * (to / 16), lane);
    }
}

// One row: [the last block's output into the streams]; then for each stream the gate
// g = sigmoid(signed root of normed key . normed stream / sqrt(hidden)), and g times what makes the
// gated value's RMS 1. N, y: as hi_norm in hyper_int8.metal. Threadgroups: rows x 512.
template <uint N, typename Output>
static inline void ngram_gate(device ushort *streams, Output y, device const float *logits, device const ushort *normKey,
                              device const ushort *normQuery, device const half *key, device const half *value, device float2 *gates,
                              constant NGramInt8Params &p, threadgroup float4x4 *parts, uint r, uint tid, uint sg, uint lane)
{
    uint width = p.streams * p.hidden, hidden4 = p.hidden / 4;
    device ushort4 *x = (device ushort4 *)(streams + ulong(r) * width);
    device const half4 *kr = (device const half4 *)(key + ulong(r) * width);
    device const half4 *vr = (device const half4 *)(value + ulong(r) * p.hidden);
    float4 old = 0.0f;
    if (p.write)
        for (uint s = 0; s < p.streams; ++s) old[s] = 2.0f * sigmoid_f(logits[r * p.streams + s] / float(p.streams));
    float4 kk = 0.0f, qq = 0.0f, kq = 0.0f, output = 0.0f;
    float vv = 0.0f;
    uint have = ~0u;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kNIThreads + tid;
        if (at >= width / 4) break;
        uint s = at / hidden4, j = at % hidden4;
        float4 q = float4(as_type<bfloat4>(x[at])), k = float4(kr[at]);
        if (p.write) {
            if (j != have) {                          // (the streams' same place often is one thread's)
                have = j;
                output = y(j);
            }
            bfloat4 fresh = bfloat4(q + output * old[s]);
            x[at] = as_type<ushort4>(fresh);
            q = float4(fresh);
        }
        kk[s] += dot(k, k);
        qq[s] += dot(q, q);
        kq[s] += dot(k * (p.offset + bf16x4(normKey + at * 4)), q * (p.offset + bf16x4(normQuery + at * 4)));
        if (at < hidden4) { float4 v = float4(vr[at]); vv += dot(v, v); }
    }
    float4x4 sums = {simd_sum(kk), simd_sum(qq), simd_sum(kq), float4(simd_sum(vv), 0.0f, 0.0f, 0.0f)};
    if (lane == 0) parts[sg] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= p.streams) return;
    sums = parts[0];
    for (uint i = 1; i < kNIThreads / 32; ++i) sums += parts[i];
    float h = float(p.hidden);
    float d = sums[2][tid] * rsqrt(sums[0][tid] / h + p.eps) * rsqrt(sums[1][tid] / h + p.eps) / sqrt(h);
    float g = sigmoid_f(sqrt(max(abs(d), 1e-6f)) * sign(d));
    gates[r * p.streams + tid] = {g, g * rsqrt(g * g * sums[3][0] / h + p.eps)};
}

template <uint N>
kernel void ngram_gate_int8(device ushort *streams           [[buffer(0)]],
                            device const float *y            [[buffer(1)]],
                            device const float *logits       [[buffer(2)]],
                            device const ushort *normKey     [[buffer(3)]],
                            device const ushort *normQuery   [[buffer(4)]],
                            device const half *key           [[buffer(5)]],
                            device const half *value         [[buffer(6)]],
                            device float2 *gates             [[buffer(7)]],
                            constant NGramInt8Params &p      [[buffer(8)]],
                            uint r     [[threadgroup_position_in_grid]],
                            uint tid   [[thread_index_in_threadgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]],
                            uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4x4 parts[kNIThreads / 32];
    device const float4 *row = (device const float4 *)y + ulong(r) * (p.hidden / 4);
    ngram_gate<N>(streams, [&](uint i) { return row[i]; }, logits, normKey, normQuery, key, value, gates, p, parts, r, tid, sg, lane);
}

// The same where the last block's output is still the experts' rows (expert_sum.h).
template <uint N>
kernel void ngram_gate_experts(device ushort *streams           [[buffer(0)]],
                               device const char *y             [[buffer(1)]],
                               device const float *logits       [[buffer(2)]],
                               device const ushort *normKey     [[buffer(3)]],
                               device const ushort *normQuery   [[buffer(4)]],
                               device const half *key           [[buffer(5)]],
                               device const half *value         [[buffer(6)]],
                               device float2 *gates             [[buffer(7)]],
                               constant NGramInt8Params &p      [[buffer(8)]],
                               device const ushort *yScales     [[buffer(9)]],
                               device const int *slotRow        [[buffer(10)]],
                               device const float *weights      [[buffer(11)]],
                               device const float *sharedGate   [[buffer(12)]],
                               constant uint3 &slots            [[buffer(13)]],   // routed, shared, gated: ExpertSum
                               uint r     [[threadgroup_position_in_grid]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4x4 parts[kNIThreads / 32];
    ExpertSum e = {y, yScales, slotRow, weights, sharedGate, p.rows, p.hidden, slots.x, slots.y, slots.z};
    ngram_gate<N>(streams, [&](uint i) { return expert_sum(e, r, 4 * i); }, logits, normKey, normQuery, key, value, gates, p, parts, r, tid, sg, lane);
}

// streams += g value + silu(causal convolution of in), in(t) = value[t] times the row's second number
// and the norm's weights, or the saved rows before the sequence (`state`: such inputs in float32, the last
// (taps - 1) * dilation). taps: [width / 4][taps][4 channels]. p.rows: the sequence's; the
// threadgroups after its rows write the next state. Threadgroups: (rows + state rows) x 512.
template <uint N>
kernel void ngram_conv_int8(device ushort *streams           [[buffer(0)]],
                            device const half *value         [[buffer(1)]],
                            device const float2 *gates       [[buffer(2)]],
                            device const ushort4 *taps       [[buffer(3)]],
                            device const ushort *norm        [[buffer(4)]],
                            device const float *state        [[buffer(5)]],
                            device float *next               [[buffer(6)]],
                            constant NGramInt8Params &p      [[buffer(7)]],
                            uint t     [[threadgroup_position_in_grid]],
                            uint tid   [[thread_index_in_threadgroup]])
{
    uint width4 = p.streams * p.hidden / 4, hidden4 = p.hidden / 4;
    int before = int((p.taps - 1) * p.dilation);
    device const half4 *v = (device const half4 *)value;
    device const float4 *s = (device const float4 *)state;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kNIThreads + tid;
        if (at >= width4) return;
        uint stream = at / hidden4, j = at % hidden4;
        float4 n = p.offset + bf16x4(norm + at * 4);
        auto input = [&](int r) -> float4 {
            return r < 0 ? s[ulong(before + r) * width4 + at] : float4(v[ulong(r) * hidden4 + j]) * gates[uint(r) * p.streams + stream].y * n;
        };
        if (t >= p.rows) {
            ((device float4 *)next)[ulong(t - p.rows) * width4 + at] = input(int(t) - before);
            continue;
        }
        float4 sum = 0.0f;
        for (uint k = 0; k < p.taps; ++k)
            sum += float4(as_type<bfloat4>(taps[at * p.taps + k])) * input(int(t) - int((p.taps - 1 - k) * p.dilation));
        device ushort4 *x = (device ushort4 *)streams + ulong(t) * width4 + at;
        float4 gated = float4(v[ulong(t) * hidden4 + j]) * gates[t * p.streams + stream].x;
        *x = as_type<ushort4>(bfloat4(float4(as_type<bfloat4>(*x)) + (gated + sum / (1.0f + exp(-sum)))));
    }
}

#define INSTANTIATE_NGRAM_INT8(NAME, N)                                                                           \
template [[host_name("ngram_gate_int8_" NAME)]] kernel void ngram_gate_int8<N>(                                  \
    device ushort *, device const float *, device const float *, device const ushort *, device const ushort *,  \
    device const half *, device const half *, device float2 *, constant NGramInt8Params &, uint, uint, uint, uint); \
template [[host_name("ngram_gate_experts_" NAME)]] kernel void ngram_gate_experts<N>(                            \
    device ushort *, device const char *, device const float *, device const ushort *, device const ushort *,   \
    device const half *, device const half *, device float2 *, constant NGramInt8Params &, device const ushort *, \
    device const int *, device const float *, device const float *, constant uint3 &, uint, uint, uint, uint);    \
template [[host_name("ngram_conv_int8_" NAME)]] kernel void ngram_conv_int8<N>(                                  \
    device ushort *, device const half *, device const float2 *, device const ushort4 *, device const ushort *, \
    device const float *, device float *, constant NGramInt8Params &, uint, uint);
INSTANTIATE_NGRAM_INT8("n1", 1)
INSTANTIATE_NGRAM_INT8("n4", 4)
INSTANTIATE_NGRAM_INT8("n8", 8)
