#include <metal_stdlib>
using namespace metal;

// ---- fused KV/query preparation --------------------------------------------
//
// One dispatch for what the reference path does in three: rms_norm of the
// latent (core/norm.metal) into the cache row, rope of the key into the cache row,
// and rope of every head's query in place (mla/attention_ref.metal). Each step
// uses the same arithmetic as the kernel it replaces, so results are
// bit-identical. One threadgroup of kNormThreads per token.

constant uint kPrepThreads = 256;   // = kNormThreads in core/norm.metal (fixes the norm's reduction order)

struct PrepParams {
    uint tokens;
    uint heads;
    uint kvLora;
    uint rope;           // rotary dims (key and per query head)
    uint entryWidth;     // elements per kvA row and cache row
    uint qkHead;         // elements per query head
    uint nope;           // query offset of the rotary dims within a head
    uint interleaved;    // 1: pairs (2i, 2i+1); 0: pairs (i, i + rope/2)
    float attnFactor;
    float eps;
};

struct NormF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};
struct NormBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

// As mla/attention_ref.metal's rope for one pair.
static inline void rope_pair(device const float *src, device float *dst, uint i, uint half_, bool interleaved,
                             float position, device const float *invFreq, float attnFactor) {
    float angle = position * invFreq[i];
    float c = cos(angle) * attnFactor, s = sin(angle) * attnFactor;
    uint a = interleaved ? 2 * i : i;
    uint b = interleaved ? 2 * i + 1 : i + half_;
    float x0 = src[a], x1 = src[b];
    dst[a] = x0 * c - x1 * s;
    dst[b] = x1 * c + x0 * s;
}

template <typename L>
kernel void mla_prepare(device const float *kvA                  [[buffer(0)]],
                        device const typename L::storage *normW  [[buffer(1)]],
                        device float *cache                      [[buffer(2)]],   // first token's row
                        device float *q                          [[buffer(3)]],
                        device const int *positions              [[buffer(4)]],
                        device const float *invFreq              [[buffer(5)]],
                        constant PrepParams &p                   [[buffer(6)]],
                        uint t    [[threadgroup_position_in_grid]],
                        uint tid  [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (t >= p.tokens) return;
    device const float *xr = kvA + t * p.entryWidth;
    device float *row = cache + t * p.entryWidth;
    // Latent rms_norm (as core/norm.metal's rms_norm).
    float ss = 0.0f;
    for (uint i = tid; i < p.kvLora; i += kPrepThreads) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    threadgroup float partial[kPrepThreads / 32];
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kPrepThreads / 32; ++s) total += partial[s];
    float inv = rsqrt(total / float(p.kvLora) + p.eps);
    for (uint i = tid; i < p.kvLora; i += kPrepThreads) row[i] = L::load(normW, i) * (xr[i] * inv);
    // Rope: the key (pairs 0..half) and each head's query (pairs half.. per head).
    uint half_ = p.rope / 2;
    float position = float(positions[t]);
    bool il = p.interleaved != 0;
    for (uint j = tid; j < (p.heads + 1) * half_; j += kPrepThreads) {
        uint h = j / half_, i = j % half_;
        if (h == 0) {
            rope_pair(xr + p.kvLora, row + p.kvLora, i, half_, il, position, invFreq, p.attnFactor);
        } else {
            device float *qh = q + (t * p.heads + h - 1) * p.qkHead + p.nope;
            rope_pair(qh, qh, i, half_, il, position, invFreq, p.attnFactor);
        }
    }
}

template [[host_name("mla_prepare_f32")]] kernel void mla_prepare<NormF32>(
    device const float *, device const float *, device float *, device float *, device const int *,
    device const float *, constant PrepParams &, uint, uint, uint, uint);
template [[host_name("mla_prepare_bf16")]] kernel void mla_prepare<NormBF16>(
    device const float *, device const ushort *, device float *, device float *, device const int *,
    device const float *, constant PrepParams &, uint, uint, uint, uint);
