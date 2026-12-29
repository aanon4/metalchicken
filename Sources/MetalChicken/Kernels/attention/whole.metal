#include "../include/attention.h"
#include "../include/whole.h"

// Prefill attention over all keys at once (as mla/attention_whole.metal):
// scores, softmax and output as three dispatches instead of
// attention/matrix.metal's partial output per 64-key block. A tile's rows
// are consecutive tokens of one query head. S is [heads, tokens, keys] for
// the keys keyBase .. keyBase + keys: whole blocks, starting (with a sliding
// window) near the first key the pass sees, at a multiple of
// kQSAWholeKeyAlign so that the softmax's lanes, and so its bits, do not
// depend on it. Requires headDim % 8 == 0 and at least 8 tokens per pass.
// KV: the cache's element format (LoadF32 / LoadBF16).

constant uint kQSAWholeKeyAlign = 128;   // 32 lanes x 4 keys (Ops.wholeKeyAlign)

struct QSAWholeParams {
    uint tokens;       // tokens in this pass
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;     // position of token 0
    uint ratio;        // indexer group size (positions)
    uint hasIndexer;
    uint groups;       // row width of `selected`
    uint keyBase;      // position of S's first key
    uint keys;         // S's row stride
    uint window;       // 0: none
    uint sinks;        // 1: a logit per head joins each softmax
    float scale;
};

// The first position a query at `pos` sees.
static inline uint qsa_whole_start(uint pos, constant QSAWholeParams &p) {
    return p.window != 0 && pos + 1 > p.window ? pos + 1 - p.window : 0;
}

// Grid: (keys / tile, ceil(tokens / tile), heads) x 32.
template <typename KV>
kernel void qsa_whole_scores(device const float *q                    [[buffer(0)]],
                             device const typename KV::storage *kCache [[buffer(1)]],
                             device float *S                          [[buffer(2)]],
                             constant QSAWholeParams &p               [[buffer(3)]],
                             uint3 tg [[threadgroup_position_in_grid]])
{
    uint h = tg.z, t0 = tg.y * 8 * kWholeRows, s0 = tg.x * 8 * kWholeCols, k0 = p.keyBase + s0;
    uint last = min(t0 + 8 * kWholeRows, p.tokens) - 1;
    if (k0 > p.startPos + last || k0 + 8 * kWholeCols <= qsa_whole_start(p.startPos + t0, p)) return;   // all masked
    uint row = p.kvHeads * p.headDim, kv = h / (p.heads / p.kvHeads);
    WholeAcc acc;
    whole_clear(acc);
    whole_scores(acc, q + h * p.headDim, p.heads * p.headDim, t0, p.tokens,
                 kCache + ulong(k0) * row + kv * p.headDim, row, p.headDim);
    whole_store(acc, S + ulong(h) * p.tokens * p.keys, p.keys, t0, p.tokens, s0, p.keys);
}

// Each row of S -> its softmax over the keys its token sees (with a sink:
// the sink's share is left out), the rest 0. One simdgroup per row.
// Grid: (tokens, heads) x 32.
kernel void qsa_whole_softmax(device const uchar *selected   [[buffer(0)]],
                              device float *S                [[buffer(1)]],
                              constant QSAWholeParams &p     [[buffer(2)]],
                              device const float *sinks      [[buffer(3)]],
                              uint2 tg  [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]])
{
    uint t = tg.x, h = tg.y, pos = p.startPos + t;
    uint lo = qsa_whole_start(pos, p), complete = (pos + 1) / p.ratio;
    device float4 *row = (device float4 *)(S + (ulong(h) * p.tokens + t) * p.keys);
    device const uchar *sel = selected + ulong(t) * p.groups;
    auto seen = [&](uint v) {
        uint4 j = p.keyBase + 4 * v + uint4(0, 1, 2, 3);
        bool4 ok = j >= lo && j <= pos;
        if (p.hasIndexer) {
            uint4 g = j / p.ratio;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) if (ok[i] && g[i] < complete) ok[i] = sel[g[i]] != 0;
        }
        return ok;
    };
    float4 m4 = -INFINITY;
    for (uint v = lane; v < p.keys / 4; v += 32) m4 = max(m4, select(float4(-INFINITY), row[v] * p.scale, seen(v)));
    float m = simd_max(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    if (p.sinks) m = max(m, sinks[h]);
    float4 l4 = 0.0f;
    for (uint v = lane; v < p.keys / 4; v += 32) {
        float4 e = select(float4(0.0f), exp(row[v] * p.scale - m), seen(v));
        row[v] = e;
        l4 += e;
    }
    float l = simd_sum((l4.x + l4.y) + (l4.z + l4.w));
    if (p.sinks) l += exp(sinks[h] - m);
    float inv = 1.0f / l;
    for (uint v = lane; v < p.keys / 4; v += 32) row[v] *= inv;
}

// Grid: (ceil(headDim / tile), ceil(tokens / tile), heads) x 32.
template <typename KV>
kernel void qsa_whole_output(device const float *S                    [[buffer(0)]],
                             device const typename KV::storage *vCache [[buffer(1)]],
                             device float *out                        [[buffer(2)]],
                             constant QSAWholeParams &p               [[buffer(3)]],
                             uint3 tg [[threadgroup_position_in_grid]])
{
    uint h = tg.z, t0 = tg.y * 8 * kWholeRows, c0 = tg.x * 8 * kWholeCols;
    uint last = min(t0 + 8 * kWholeRows, p.tokens) - 1;
    // From the first row computed: a short last tile starts before t0 (whole_fragment)
    // and stores those rows too.
    uint first = whole_fragment(t0, 0, p.tokens);
    uint lo = qsa_whole_start(p.startPos + first, p) - p.keyBase, hi = p.startPos + last + 1 - p.keyBase;
    uint row = p.kvHeads * p.headDim, kv = h / (p.heads / p.kvHeads);
    WholeAcc acc;
    whole_clear(acc);
    whole_values(acc, S + ulong(h) * p.tokens * p.keys, p.keys, t0, p.tokens,
                 vCache + ulong(p.keyBase) * row + kv * p.headDim, row, c0, p.headDim, lo / 8 * 8, hi);
    whole_store(acc, out + h * p.headDim, p.heads * p.headDim, t0, p.tokens, c0, p.headDim);
}

#define INSTANTIATE_QSA_WHOLE(SUFFIX, KV, ST)                                                                 \
template [[host_name("qsa_whole_scores_" SUFFIX)]] kernel void qsa_whole_scores<KV>(                         \
    device const float *, device const ST *, device float *, constant QSAWholeParams &, uint3);              \
template [[host_name("qsa_whole_output_" SUFFIX)]] kernel void qsa_whole_output<KV>(                         \
    device const float *, device const ST *, device float *, constant QSAWholeParams &, uint3);

INSTANTIATE_QSA_WHOLE("f32", LoadF32, float)
INSTANTIATE_QSA_WHOLE("bf16", LoadBF16, ushort)
