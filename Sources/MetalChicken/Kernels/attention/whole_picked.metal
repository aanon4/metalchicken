#include "../include/attention.h"
#include "../include/whole.h"
#include "../include/qsa_whole.h"

// attention/whole for long contexts with an indexer: a tile's tokens pick
// few of the keys, so its products run only over the pieces of 8 keys that
// one of its tokens sees. The same bits: the others only add exact zeros,
// and S keeps its layout, so a row's softmax adds the same values in the same
// lanes. What S holds outside a tile's pieces is never read. No window.
//
// Picks, per tile of 32 tokens (`pieces` = keys / 8): how many pieces it
// needs, a bit per piece, then the needed ones in order.

constant uint kPickKeys = 8;

static inline uint picks_words(uint pieces) { return (pieces + 31) / 32; }
static inline uint picks_stride(uint pieces) { return 1 + picks_words(pieces) + pieces; }

// The bits. Grid: (picks_words, ceil(tokens / tile)) x 32.
kernel void qsa_picked_bits(device const uchar *selected [[buffer(0)]],
                            device uint *picks           [[buffer(1)]],
                            constant QSAWholeParams &p   [[buffer(2)]],
                            uint2 tg  [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]])
{
    uint pieces = p.keys / kPickKeys, piece = 32 * tg.x + lane, k = piece * kPickKeys;
    // The rows of the tile's fragments (a short last tile starts before its own).
    uint t0 = tg.y * 8 * kWholeRows, first = whole_fragment(t0, 0, p.tokens), last = min(t0 + 8 * kWholeRows, p.tokens);
    bool any = false;
    for (uint t = first; t < last && piece < pieces && !any; ++t) {
        uint pos = p.startPos + t, complete = (pos + 1) / p.ratio;
        device const uchar *sel = selected + ulong(t) * p.groups;
        for (uint g = k / p.ratio; g <= (k + kPickKeys - 1) / p.ratio; ++g)
            any = any || (g < complete ? sel[g] != 0 : max(k, g * p.ratio) <= pos);
    }
    uint bits = simd_or(uint(any) << lane);
    if (lane == 0) picks[tg.y * picks_stride(pieces) + 1 + tg.x] = bits;
}

// The count and the list. Grid: (ceil(tokens / tile)) x 32.
kernel void qsa_picked_list(device uint *picks           [[buffer(0)]],
                            constant QSAWholeParams &p   [[buffer(1)]],
                            uint tg   [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]])
{
    uint pieces = p.keys / kPickKeys, words = picks_words(pieces), n = 0;
    device uint *mine = picks + tg * picks_stride(pieces);
    for (uint w = lane; w < (words + 31) / 32 * 32; w += 32) {
        uint bits = w < words ? mine[1 + w] : 0, count = popcount(bits);
        uint at = n + simd_prefix_exclusive_sum(count);
        for (; bits != 0; bits &= bits - 1) mine[1 + words + at++] = 32 * w + ctz(bits);
        n += simd_sum(count);
    }
    if (lane == 0) mine[0] = n;
}

// Grid: (pieces / 4, ceil(tokens / tile), heads) x 32.
template <typename KV>
kernel void qsa_picked_scores(device const float *q                    [[buffer(0)]],
                              device const typename KV::storage *kCache [[buffer(1)]],
                              device float *S                          [[buffer(2)]],
                              constant QSAWholeParams &p               [[buffer(3)]],
                              device const uint *picks                 [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]])
{
    uint pieces = p.keys / kPickKeys;
    device const uint *mine = picks + tg.y * picks_stride(pieces);
    uint n = mine[0], at = tg.x * kWholeCols;
    if (at >= n) return;
    device const uint *list = mine + 1 + picks_words(pieces);
    uint h = tg.z, t0 = tg.y * 8 * kWholeRows, row = p.kvHeads * p.headDim, kv = h / (p.heads / p.kvHeads);
    uint k[kWholeCols];
#pragma clang loop unroll(full)
    for (uint j = 0; j < kWholeCols; ++j) k[j] = kPickKeys * list[min(at + j, n - 1)];
    device const float *qh = q + h * p.headDim;
    device const typename KV::storage *kh = kCache + kv * p.headDim;
    WholeAcc acc;
    whole_clear(acc);
    simdgroup_float8x8 a[kWholeRows], b[kWholeCols];
    for (uint c = 0; c < p.headDim; c += 8) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
            simdgroup_load(a[i], qh, p.heads * p.headDim, ulong2(c, whole_fragment(t0, i, p.tokens)));
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) kv_fragment(b[j], kh, row, ulong2(c, k[j]), true);
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    device float *out = S + ulong(h) * p.tokens * p.keys;
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i) {
        if (t0 + 8 * i >= p.tokens) break;
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) {
            if (at + j >= n) break;
            // Not k[j]: that made the whole kernel 3 times slower (M5 Max).
            simdgroup_store(acc[i][j], out, p.keys, ulong2(kPickKeys * list[at + j], whole_fragment(t0, i, p.tokens)));
        }
    }
}

// qsa_whole_softmax, touching only what the row's tiles read: the keys its
// token sees, and zeros for those only others of its tiles see.
// Grid: (tokens, heads) x 32.
kernel void qsa_picked_softmax(device const uchar *selected   [[buffer(0)]],
                               device float *S                [[buffer(1)]],
                               constant QSAWholeParams &p     [[buffer(2)]],
                               device const float *sinks      [[buffer(3)]],
                               device const uint *picks       [[buffer(4)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]])
{
    uint t = tg.x, h = tg.y, pos = p.startPos + t, complete = (pos + 1) / p.ratio;
    device float4 *row = (device float4 *)(S + (ulong(h) * p.tokens + t) * p.keys);
    device const uchar *sel = selected + ulong(t) * p.groups;
    auto seen = [&](uint v) {
        uint4 j = 4 * v + uint4(0, 1, 2, 3), g = j / p.ratio;
        bool4 ok = j <= pos;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) if (ok[i] && g[i] < complete) ok[i] = sel[g[i]] != 0;
        return ok;
    };
    // The bits of the row's tile, and of the last one if that starts before its own rows.
    uint pieces = p.keys / kPickKeys, stride = picks_stride(pieces), end = (p.tokens - 1) / (8 * kWholeRows);
    device const uint *mine = picks + t / (8 * kWholeRows) * stride + 1, *more = mine;
    if (t >= whole_fragment(end * 8 * kWholeRows, 0, p.tokens)) more = picks + end * stride + 1;
    float4 m4 = -INFINITY;
    for (uint v = lane; v < p.keys / 4; v += 32) {
        bool4 ok = seen(v);
        if (any(ok)) m4 = max(m4, select(float4(-INFINITY), row[v] * p.scale, ok));
    }
    float m = simd_max(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    if (p.sinks) m = max(m, sinks[h]);
    float4 l4 = 0.0f;
    for (uint v = lane; v < p.keys / 4; v += 32) {
        bool4 ok = seen(v);
        if (any(ok)) {
            float4 e = select(float4(0.0f), exp(row[v] * p.scale - m), ok);
            row[v] = e;
            l4 += e;
        } else {
            uint piece = v * 4 / kPickKeys;
            if (((mine[piece / 32] | more[piece / 32]) >> (piece % 32)) & 1) row[v] = 0.0f;
        }
    }
    float l = simd_sum((l4.x + l4.y) + (l4.z + l4.w));
    if (p.sinks) l += exp(sinks[h] - m);
    float inv = 1.0f / l;
    for (uint v = lane; v < p.keys / 4; v += 32) if (any(seen(v))) row[v] *= inv;
}

// Grid: (ceil(headDim / tile), ceil(tokens / tile), heads) x 32.
template <typename KV>
kernel void qsa_picked_output(device const float *S                    [[buffer(0)]],
                              device const typename KV::storage *vCache [[buffer(1)]],
                              device float *out                        [[buffer(2)]],
                              constant QSAWholeParams &p               [[buffer(3)]],
                              device const uint *picks                 [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]])
{
    uint pieces = p.keys / kPickKeys;
    device const uint *mine = picks + tg.y * picks_stride(pieces), *list = mine + 1 + picks_words(pieces);
    uint h = tg.z, t0 = tg.y * 8 * kWholeRows, c0 = tg.x * 8 * kWholeCols;
    uint row = p.kvHeads * p.headDim, kv = h / (p.heads / p.kvHeads), n = mine[0];
    device const float *P = S + ulong(h) * p.tokens * p.keys;
    device const typename KV::storage *V = vCache + kv * p.headDim;
    WholeAcc acc;
    whole_clear(acc);
    simdgroup_float8x8 a[kWholeRows], b[kWholeCols];
    for (uint x = 0; x < n; ++x) {
        uint s = kPickKeys * list[x];
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i) simdgroup_load(a[i], P, p.keys, ulong2(s, whole_fragment(t0, i, p.tokens)));
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) kv_fragment(b[j], V, row, ulong2(whole_fragment(c0, j, p.headDim), s), false);
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    whole_store(acc, out + h * p.headDim, p.heads * p.headDim, t0, p.tokens, c0, p.headDim);
}

#define INSTANTIATE_QSA_PICKED(SUFFIX, KV, ST)                                                                \
template [[host_name("qsa_picked_scores_" SUFFIX)]] kernel void qsa_picked_scores<KV>(                       \
    device const float *, device const ST *, device float *, constant QSAWholeParams &, device const uint *, uint3); \
template [[host_name("qsa_picked_output_" SUFFIX)]] kernel void qsa_picked_output<KV>(                       \
    device const float *, device const ST *, device float *, constant QSAWholeParams &, device const uint *, uint3);

INSTANTIATE_QSA_PICKED("f32", LoadF32, float)
INSTANTIATE_QSA_PICKED("bf16", LoadBF16, ushort)
