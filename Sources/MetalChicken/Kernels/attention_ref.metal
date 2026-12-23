#include <metal_stdlib>
using namespace metal;

// Reference (straightforward) absorbed-MLA attention.
//
// KV cache: one row per position, [kvLora latent (normed) | rope key (rotated)].
// Queries are absorbed into latent space with the key half of kv_b_proj
// (W_UK), attention runs over latent rows, and the result is expanded with
// the value half (W_UV). kv_b_proj weight is [heads * (nope + v), kvLora]:
// rows h*(nope+v) + [0, nope) are W_UK for head h, the next v rows are W_UV.

struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};
struct LoadBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

// ---- rope -------------------------------------------------------------------

struct RopeParams {
    uint rows;
    uint heads;
    uint dim;            // rotary dims per head
    uint inStride;       // elements between rows of in
    uint inHeadStride;   // elements between heads of in
    uint outStride;
    uint outHeadStride;
    uint interleaved;    // 1: pairs (2i, 2i+1); 0: pairs (i, i + dim/2)
    float attnFactor;    // YaRN cos/sin multiplier
};

// Rotates `dim` dims per head by angle position * invFreq[i]. May run in
// place (in == out). Pairs keep their positions (no de-interleaving), so q
// and k stay consistent. Grid: (dim/2, heads, rows).
kernel void rope(device const float *in        [[buffer(0)]],
                 device float *out             [[buffer(1)]],
                 device const int *positions   [[buffer(2)]],
                 device const float *invFreq   [[buffer(3)]],
                 constant RopeParams &p        [[buffer(4)]],
                 uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x, h = gid.y, r = gid.z;
    uint half_ = p.dim / 2;
    if (i >= half_ || h >= p.heads || r >= p.rows) return;
    // Match transformers: angle = float32(pos) * float32(inv_freq).
    float angle = float(positions[r]) * invFreq[i];
    float c = cos(angle) * p.attnFactor, s = sin(angle) * p.attnFactor;
    uint a = p.interleaved ? 2 * i : i;
    uint b = p.interleaved ? 2 * i + 1 : i + half_;
    device const float *src = in + r * p.inStride + h * p.inHeadStride;
    device float *dst = out + r * p.outStride + h * p.outHeadStride;
    float x0 = src[a], x1 = src[b];
    dst[a] = x0 * c - x1 * s;
    dst[b] = x1 * c + x0 * s;
}

// ---- query absorption -------------------------------------------------------

struct AbsorbQParams {
    uint tokens;
    uint heads;
    uint nope;
    uint vDim;
    uint qkHead;   // elements per head in q (nope + rope)
    uint kvLora;
};

// qAbs[t, h, c] = sum_n q[t, h, n] * W_UK[h][n, c]. Grid: (kvLora, heads, tokens).
template <typename L>
kernel void mla_absorb_q(device const float *q                  [[buffer(0)]],
                         device const typename L::storage *w    [[buffer(1)]],
                         device float *qAbs                     [[buffer(2)]],
                         constant AbsorbQParams &p              [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]])
{
    uint c = gid.x, h = gid.y, t = gid.z;
    if (c >= p.kvLora || h >= p.heads || t >= p.tokens) return;
    device const float *qh = q + (t * p.heads + h) * p.qkHead;
    uint row0 = h * (p.nope + p.vDim);
    float acc = 0.0f;
    for (uint n = 0; n < p.nope; ++n) acc = fma(qh[n], L::load(w, (row0 + n) * p.kvLora + c), acc);
    qAbs[(t * p.heads + h) * p.kvLora + c] = acc;
}

template [[host_name("mla_absorb_q_f32")]] kernel void mla_absorb_q<LoadF32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3);
template [[host_name("mla_absorb_q_bf16")]] kernel void mla_absorb_q<LoadBF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3);

// ---- attention over the latent cache ---------------------------------------

struct MLAAttnParams {
    uint tokens;
    uint heads;
    uint kvLora;
    uint rope;
    uint entryWidth;   // kvLora + rope
    uint qkHead;
    uint nope;
    uint maxContext;   // scores scratch stride per (t, h)
    float scale;
};

constant uint kAttnThreads = 256;

float tg_reduce_max(float v, threadgroup float *buf, uint lane, uint sg) {
    v = simd_max(v);
    if (lane == 0) buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = buf[0];
    for (uint s = 1; s < kAttnThreads / 32; ++s) r = max(r, buf[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

float tg_reduce_sum(float v, threadgroup float *buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint s = 0; s < kAttnThreads / 32; ++s) r += buf[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// One threadgroup per (head, token). Token t attends to cache rows
// 0...positions[t] (causal). Fixed reduction order: deterministic.
kernel void mla_attention(device const float *qAbs       [[buffer(0)]],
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
    uint n = uint(positions[t]) + 1;   // keys visible to this query
    device const float *qa = qAbs + (t * p.heads + h) * p.kvLora;
    device const float *qr = q + (t * p.heads + h) * p.qkHead + p.nope;
    device float *sc = scores + (t * p.heads + h) * p.maxContext;
    threadgroup float buf[kAttnThreads / 32];

    float localMax = -INFINITY;
    for (uint s = tid; s < n; s += kAttnThreads) {
        device const float *row = cache + s * p.entryWidth;
        float acc = 0.0f;
        for (uint c = 0; c < p.kvLora; ++c) acc = fma(qa[c], row[c], acc);
        for (uint j = 0; j < p.rope; ++j) acc = fma(qr[j], row[p.kvLora + j], acc);
        acc *= p.scale;
        sc[s] = acc;
        localMax = max(localMax, acc);
    }
    float m = tg_reduce_max(localMax, buf, lane, sg);

    float localSum = 0.0f;
    for (uint s = tid; s < n; s += kAttnThreads) {
        float e = exp(sc[s] - m);
        sc[s] = e;
        localSum += e;
    }
    float total = tg_reduce_sum(localSum, buf, lane, sg);
    threadgroup_barrier(mem_flags::mem_device);

    float inv = 1.0f / total;
    device float *o = outLatent + (t * p.heads + h) * p.kvLora;
    for (uint c = tid; c < p.kvLora; c += kAttnThreads) {
        float acc = 0.0f;
        for (uint s = 0; s < n; ++s) acc = fma(sc[s], cache[s * p.entryWidth + c], acc);
        o[c] = acc * inv;
    }
}

// ---- value expansion --------------------------------------------------------

// out[t, h*v + i] = sum_c outLatent[t, h, c] * W_UV[h][i, c]. Grid: (vDim, heads, tokens).
template <typename L>
kernel void mla_expand_v(device const float *outLatent          [[buffer(0)]],
                         device const typename L::storage *w    [[buffer(1)]],
                         device float *out                      [[buffer(2)]],
                         constant AbsorbQParams &p              [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x, h = gid.y, t = gid.z;
    if (i >= p.vDim || h >= p.heads || t >= p.tokens) return;
    device const float *ol = outLatent + (t * p.heads + h) * p.kvLora;
    uint row = h * (p.nope + p.vDim) + p.nope + i;
    float acc = 0.0f;
    for (uint c = 0; c < p.kvLora; ++c) acc = fma(ol[c], L::load(w, row * p.kvLora + c), acc);
    out[(t * p.heads + h) * p.vDim + i] = acc;
}

template [[host_name("mla_expand_v_f32")]] kernel void mla_expand_v<LoadF32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3);
template [[host_name("mla_expand_v_bf16")]] kernel void mla_expand_v<LoadBF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3);
