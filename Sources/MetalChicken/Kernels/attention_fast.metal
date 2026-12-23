#include <metal_stdlib>
using namespace metal;

// Decode-oriented MLA kernels; attention_ref.metal stays the reference.
// Same buffers, parameters and output layout as the reference kernels.
// Reductions run in a fixed order (deterministic, identical on every node);
// each (head, token) is computed independently, so chunking changes nothing.

struct AbsorbQParams {
    uint tokens;
    uint heads;
    uint nope;
    uint vDim;
    uint qkHead;
    uint kvLora;
};

struct MLAAttnParams {
    uint tokens;
    uint heads;
    uint kvLora;
    uint rope;
    uint entryWidth;
    uint qkHead;
    uint nope;
    uint maxContext;
    float scale;
};

constant uint kAttnThreads = 256;
constant uint kAttnSimdgroups = kAttnThreads / 32;

// Attention over the latent cache, one threadgroup per (head, token).
// Scores: one simdgroup per key, lanes over the row (contiguous reads),
// simd_sum. Softmax and the weighted sum of latent rows as in the reference.
kernel void mla_attention_fast(device const float *qAbs       [[buffer(0)]],
                               device const float *q          [[buffer(1)]],
                               device const float *cache      [[buffer(2)]],
                               device const int *positions    [[buffer(3)]],
                               device float *scores           [[buffer(4)]],
                               device float *outLatent        [[buffer(5)]],
                               constant MLAAttnParams &p      [[buffer(6)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]],
                               uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint h = tg.x, t = tg.y;
    if (h >= p.heads || t >= p.tokens) return;
    uint n = uint(positions[t]) + 1;
    device const float *qa = qAbs + (t * p.heads + h) * p.kvLora;
    device const float *qr = q + (t * p.heads + h) * p.qkHead + p.nope;
    device float *sc = scores + (t * p.heads + h) * p.maxContext;
    threadgroup float buf[kAttnSimdgroups];

    float localMax = -INFINITY;
    for (uint s = sg; s < n; s += kAttnSimdgroups) {
        device const float *row = cache + s * p.entryWidth;
        float acc = 0.0f;
        for (uint c = lane; c < p.kvLora; c += 32) acc = fma(qa[c], row[c], acc);
        for (uint j = lane; j < p.rope; j += 32) acc = fma(qr[j], row[p.kvLora + j], acc);
        float score = simd_sum(acc) * p.scale;
        if (lane == 0) sc[s] = score;
        localMax = max(localMax, score);
    }
    if (lane == 0) buf[sg] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float m = buf[0];
    for (uint s = 1; s < kAttnSimdgroups; ++s) m = max(m, buf[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localSum = 0.0f;
    for (uint s = tid; s < n; s += kAttnThreads) {
        float e = exp(sc[s] - m);
        sc[s] = e;
        localSum += e;
    }
    localSum = simd_sum(localSum);
    if (lane == 0) buf[sg] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float total = 0.0f;
    for (uint s = 0; s < kAttnSimdgroups; ++s) total += buf[s];

    float inv = 1.0f / total;
    device float *o = outLatent + (t * p.heads + h) * p.kvLora;
    for (uint c = tid; c < p.kvLora; c += kAttnThreads) {
        float acc = 0.0f;
        for (uint s = 0; s < n; ++s) acc = fma(sc[s], cache[s * p.entryWidth + c], acc);
        o[c] = acc * inv;
    }
}

// out[t, h*v + i] = sum_c outLatent[t, h, c] * W_UV[h][i, c].
// One simdgroup per (i, h, t); lanes over 8-element words of the row.
// Threadgroups: (ceil(vDim / 4), heads, tokens) x 128. Requires kvLora % 8 == 0
// and, for BF16, 4-byte aligned rows (checked on the host).
struct Row8F32 {
    typedef float storage;
    static void load(device const float *p, uint e, thread float *w) { for (uint j = 0; j < 8; ++j) w[j] = p[e + j]; }
};
struct Row8BF16 {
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

constant uint kExpandRows = 4;

template <typename L>
kernel void mla_expand_v_fast(device const float *outLatent          [[buffer(0)]],
                              device const typename L::storage *w    [[buffer(1)]],
                              device float *out                      [[buffer(2)]],
                              constant AbsorbQParams &p              [[buffer(3)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint i = tg.x * kExpandRows + sg, h = tg.y, t = tg.z;
    if (i >= p.vDim) return;
    device const float *ol = outLatent + (t * p.heads + h) * p.kvLora;
    uint row = (h * (p.nope + p.vDim) + p.nope + i) * p.kvLora;
    float acc = 0.0f, wv[8];
    for (uint k = lane; k < p.kvLora / 8; k += 32) {
        L::load(w, row + 8 * k, wv);
        for (uint j = 0; j < 8; ++j) acc = fma(wv[j], ol[8 * k + j], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[(t * p.heads + h) * p.vDim + i] = acc;
}

template [[host_name("mla_expand_v_fast_f32")]] kernel void mla_expand_v_fast<Row8F32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3, uint, uint);
template [[host_name("mla_expand_v_fast_bf16")]] kernel void mla_expand_v_fast<Row8BF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3, uint, uint);
