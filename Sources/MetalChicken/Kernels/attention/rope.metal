#include "../include/rows.h"

// Rotary position embeddings for every attention (MLA's rope keys and
// queries, and the general path's q / k): plain, interleaved, YaRN-scaled
// and longrope (short / long factor sets).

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
    uint longFrom;       // positions from here read invFreq[dim/2 + i] (longrope: 0 or never)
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
    uint set_ = uint(positions[r]) >= p.longFrom ? half_ : 0;
    float angle = float(positions[r]) * invFreq[set_ + i];
    float c = cos(angle) * p.attnFactor, s = sin(angle) * p.attnFactor;
    uint a = p.interleaved ? 2 * i : i;
    uint b = p.interleaved ? 2 * i + 1 : i + half_;
    device const float *src = in + r * p.inStride + h * p.inHeadStride;
    device float *dst = out + r * p.outStride + h * p.outHeadStride;
    float x0 = src[a], x1 = src[b];
    dst[a] = x0 * c - x1 * s;
    dst[b] = x1 * c + x0 * s;
}

// Decode attention's q and k heads in one dispatch (general path, one
// sequence): per (row, head) unit, the per-head RMS norm (optional) exactly
// as norm_rows (kRowThreads threads, the same row_sum), then rope exactly
// as `rope` on the normed values; bit-identical to norm_rows + rope for q
// and for k. Units [0, qHeads) are q heads, the rest k heads; unit (r, h)
// reads src + (r * heads + h) * inStride and writes dst + (r * heads + h)
// * headDim. The k rope reads the same positions row as q.
struct HeadNormRopeParams {
    uint rows, qHeads, kHeads, headDim;
    uint qInStride, kInStride;   // elements between head units of the sources
    uint qNorm, kNorm;           // 1: normed first
    float eps, offset;
    RopeParams rope;             // dim, interleaved, attnFactor, longFrom (the rest unread)
};

// Grid: (qHeads + kHeads, rows) x kRowThreads.
template <typename L>
kernel void head_norm_rope(device const float *qSrc              [[buffer(0)]],
                           device float *qDst                    [[buffer(1)]],
                           device const float *kSrc              [[buffer(2)]],
                           device float *kDst                    [[buffer(3)]],
                           device const typename L::storage *qw  [[buffer(4)]],
                           device const typename L::storage *kw  [[buffer(5)]],
                           device const int *positions           [[buffer(6)]],
                           device const float *invFreq           [[buffer(7)]],
                           constant HeadNormRopeParams &p        [[buffer(8)]],
                           uint2 tg   [[threadgroup_position_in_grid]],
                           uint2 tid2 [[thread_position_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    threadgroup float normed[512];
    uint u = tg.x, r = tg.y, tid = tid2.x;
    if (r >= p.rows || u >= p.qHeads + p.kHeads) return;
    bool isQ = u < p.qHeads;
    uint h = isQ ? u : u - p.qHeads, heads = isQ ? p.qHeads : p.kHeads;
    device const float *src = (isQ ? qSrc : kSrc) + (r * heads + h) * (isQ ? p.qInStride : p.kInStride);
    device float *dst = (isQ ? qDst : kDst) + (r * heads + h) * p.headDim;
    uint dim = p.headDim;
    if (isQ ? p.qNorm : p.kNorm) {
        device const typename L::storage *w = isQ ? qw : kw;
        float ss = 0.0f;
        for (uint i = tid; i < dim; i += kRowThreads) ss += src[i] * src[i];
        float inv = rsqrt(row_sum(ss, partial, lane, sg) / float(dim) + p.eps);
        for (uint i = tid; i < dim; i += kRowThreads) normed[i] = (src[i] * inv) * (p.offset + L::load(w, i));
    } else {
        for (uint i = tid; i < dim; i += kRowThreads) normed[i] = src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_ = p.rope.dim / 2;
    for (uint i = tid; i < dim; i += kRowThreads) {
        if (i < half_) {
            uint set_ = uint(positions[r]) >= p.rope.longFrom ? half_ : 0;
            float angle = float(positions[r]) * invFreq[set_ + i];
            float c = cos(angle) * p.rope.attnFactor, s = sin(angle) * p.rope.attnFactor;
            uint a = p.rope.interleaved ? 2 * i : i;
            uint b = p.rope.interleaved ? 2 * i + 1 : i + half_;
            float x0 = normed[a], x1 = normed[b];
            dst[a] = x0 * c - x1 * s;
            dst[b] = x1 * c + x0 * s;
        }
        if (i >= p.rope.dim) dst[i] = normed[i];   // dims past the rotary part
    }
}

template [[host_name("head_norm_rope_f32")]] kernel void head_norm_rope<LoadF32>(
    device const float *, device float *, device const float *, device float *, device const float *,
    device const float *, device const int *, device const float *, constant HeadNormRopeParams &,
    uint2, uint2, uint, uint);
template [[host_name("head_norm_rope_bf16")]] kernel void head_norm_rope<LoadBF16>(
    device const float *, device float *, device const float *, device float *, device const ushort *,
    device const ushort *, device const int *, device const float *, constant HeadNormRopeParams &,
    uint2, uint2, uint, uint);
