#include "lanes.h"
#include "moe.h"

// How expert kernels that compute in registers (moe/experts_lanes, moe/experts_int8) store y.

// y's powers of two (stored inverted) by 32 values ("segment") first, so that
// the threadgroup that computes a segment for consecutive rows writes
// neighbours: by row, 16 of them wrote into each cache line.
static inline ulong lane_segment(ulong row, uint k, uint rows) { return ulong(k / 32) * rows + row; }

// Stores a row's segment o0 .. o0 + 31 at `to`, of which this lane holds v0 and v1
// as lane_sums gives them. Every lane calls it, live or not.
static inline void lane_store_y(device half *to, device float *inverse, uint o0, ushort2 at, bool live, float4 v0, float4 v1) {
    if (kXTHalves == 2) {
        if (!live) return;
        device float *f = (device float *)to + o0 + at.x;
        *(device float4 *)f = v0;
        *(device float4 *)(f + 16) = v1;
        return;
    }
    float4 a = max(abs(v0), abs(v1));
    float m = max(max(a.x, a.y), max(a.z, a.w));
    m = max(m, simd_shuffle_xor(m, 1));         // the four lanes that share the row
    m = max(m, simd_shuffle_xor(m, 8));
    if (!live) return;
    uint power = as_type<uint>(clamp(m, 0x1p-112f, 0x1p126f)) & 0x7F800000u;      // of m; m goes to [2^14, 2^15)
    float s = as_type<float>((uint(14 + 2 * 127) << 23) - power);
    if (at.x == 0) *inverse = as_type<float>(power - (14u << 23));
    to += o0 + at.x;
    *(device half4 *)to = half4(v0 * s);
    *(device half4 *)(to + 16) = half4(v1 * s);
}
