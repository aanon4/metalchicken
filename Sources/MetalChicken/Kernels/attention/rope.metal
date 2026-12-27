#include "../include/common.h"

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
