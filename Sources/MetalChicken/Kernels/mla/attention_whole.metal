#include "../include/common.h"

// Prefill MLA attention over all keys at once: scores, softmax and output as
// three dispatches, instead of mla/attention_split.metal's partial output
// per 64-key block (at context 4096 those partials were most of the memory
// traffic). The products run on simdgroup matrices with both operands read
// straight from their buffers, one simdgroup per tile. Rows r of a pass are
// (token, head) pairs, r = t * heads + h, contiguous in qAbs [t, h, kvLora]
// and q [t, h, qkHead]; S is [rows, keys], keys rounded up to whole blocks
// of kWholeBlock (the cache is padded to them; masked rows must be finite).
//
// A row's sums run over the keys in order and masked keys add exact zeros,
// so its result does not depend on the pass, the chunk or its neighbours.
// Requires kvLora % 8 == 0, rope % 8 == 0, tokens * heads >= 8.

constant uint kWholeRows = 4;    // 8-row fragments per tile (MLAAttention.wholeTileRows / 8)
constant uint kWholeCols = 4;    // 8-column fragments per tile (keys, or latent columns; wholeTileCols / 8)

struct WholeParams {
    uint tokens;       // tokens in this pass
    uint heads;
    uint kvLora;
    uint rope;
    uint entryWidth;
    uint qkHead;
    uint nope;
    uint keys;         // row stride of S
    float scale;
};

// First row (or column) of fragment i of a tile. The last one is moved back
// to end at `total`: rows it shares with the one before get the same bits
// from both. Fragments wholly past the end are computed but not stored.
static inline uint whole_fragment(uint first, uint i, uint total) { return min(first + 8 * i, total - 8); }

// acc += Q K^T over `dims` columns of the tile's rows (from row r0 of q) and
// the keys from kb.
static inline void whole_products(thread simdgroup_float8x8 (&acc)[kWholeRows][kWholeCols], device const float *q,
                                  uint qStride, uint r0, uint R, device const float *kb, uint kStride, uint dims) {
    simdgroup_float8x8 a[kWholeRows], b[kWholeCols];
    for (uint c = 0; c < dims; c += 8) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i) simdgroup_load(a[i], q, qStride, ulong2(c, whole_fragment(r0, i, R)));
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) simdgroup_load(b[j], kb, kStride, ulong2(c, 8 * j), true);
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}

// S[r, s] = q_r . k_s, latent part then rope part (unscaled).
// Grid: (keys / tile, ceil(rows / tile)) x 32.
kernel void mla_whole_scores(device const float *qAbs    [[buffer(0)]],
                             device const float *q       [[buffer(1)]],
                             device const float *cache   [[buffer(2)]],
                             device const int *positions [[buffer(3)]],
                             device float *S             [[buffer(4)]],
                             constant WholeParams &p     [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]])
{
    uint R = p.tokens * p.heads, r0 = tg.y * 8 * kWholeRows, s0 = tg.x * 8 * kWholeCols;
    uint last = min(r0 + 8 * kWholeRows, R) - 1;
    if (s0 > uint(positions[last / p.heads])) return;        // every key of the tile is masked
    device const float *kb = cache + s0 * p.entryWidth;
    simdgroup_float8x8 acc[kWholeRows][kWholeCols];
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    whole_products(acc, qAbs, p.kvLora, r0, R, kb, p.entryWidth, p.kvLora);
    whole_products(acc, q + p.nope, p.qkHead, r0, R, kb + p.kvLora, p.entryWidth, p.rope);
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i) {
        if (r0 + 8 * i >= R) break;
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) simdgroup_store(acc[i][j], S, p.keys, ulong2(s0 + 8 * j, whole_fragment(r0, i, R)));
    }
}

// Each row of S -> its softmax over the keys up to the token's position, the
// rest 0. One simdgroup per row; lane l takes keys 4 l .. 4 l + 3 of every
// 128, so the sum's order is fixed by the key positions.
// Grid: rows x 32.
kernel void mla_whole_softmax(device const int *positions [[buffer(0)]],
                              device float *S             [[buffer(1)]],
                              constant WholeParams &p     [[buffer(2)]],
                              uint r    [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]])
{
    int n = positions[r / p.heads] + 1;
    device float4 *row = (device float4 *)(S + ulong(r) * p.keys);
    const int4 step = int4(0, 1, 2, 3);
    float4 m4 = -INFINITY;
    for (uint v = lane; v < p.keys / 4; v += 32) {
        if (int(4 * v) >= n) break;
        m4 = max(m4, select(float4(-INFINITY), row[v] * p.scale, int4(4 * v) + step < n));
    }
    float m = simd_max(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    float4 l4 = 0.0f;
    for (uint v = lane; v < p.keys / 4; v += 32) {
        float4 e = select(float4(0.0f), exp(row[v] * p.scale - m), int4(4 * v) + step < n);
        row[v] = e;
        l4 += e;
    }
    float inv = 1.0f / simd_sum((l4.x + l4.y) + (l4.z + l4.w));
    for (uint v = lane; v < p.keys / 4; v += 32) {
        if (int(4 * v) >= n) break;
        row[v] *= inv;
    }
}

// out[r, c] = sum_s P[r, s] latent_s[c].
// Grid: (ceil(kvLora / tile), ceil(rows / tile)) x 32.
kernel void mla_whole_output(device const float *S       [[buffer(0)]],
                             device const float *cache   [[buffer(1)]],
                             device const int *positions [[buffer(2)]],
                             device float *outLatent     [[buffer(3)]],
                             constant WholeParams &p     [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]])
{
    uint R = p.tokens * p.heads, r0 = tg.y * 8 * kWholeRows, c0 = tg.x * 8 * kWholeCols;
    uint n = uint(positions[(min(r0 + 8 * kWholeRows, R) - 1) / p.heads]) + 1;   // the tile's last token sees most
    simdgroup_float8x8 acc[kWholeRows][kWholeCols], a[kWholeRows], b[kWholeCols];
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint s = 0; s < n; s += 8) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i) simdgroup_load(a[i], S, p.keys, ulong2(s, whole_fragment(r0, i, R)));
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j)
            simdgroup_load(b[j], cache, p.entryWidth, ulong2(whole_fragment(c0, j, p.kvLora), s));
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i) {
        if (r0 + 8 * i >= R) break;
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) {
            if (c0 + 8 * j >= p.kvLora) break;
            simdgroup_store(acc[i][j], outLatent, p.kvLora, ulong2(c0 + 8 * j, whole_fragment(r0, i, R)));
        }
    }
}
