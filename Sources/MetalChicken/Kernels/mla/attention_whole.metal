#include "../include/common.h"
#include "../include/whole.h"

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
    WholeAcc acc;
    whole_clear(acc);
    whole_scores(acc, qAbs, p.kvLora, r0, R, kb, p.entryWidth, p.kvLora);
    whole_scores(acc, q + p.nope, p.qkHead, r0, R, kb + p.kvLora, p.entryWidth, p.rope);
    whole_store(acc, S, p.keys, r0, R, s0, p.keys);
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
    WholeAcc acc;
    whole_clear(acc);
    whole_values(acc, S, p.keys, r0, R, cache, p.entryWidth, c0, p.kvLora, 0, n);
    whole_store(acc, outLatent, p.kvLora, r0, R, c0, p.kvLora);
}
