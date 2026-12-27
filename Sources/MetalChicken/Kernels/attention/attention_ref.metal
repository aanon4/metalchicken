#include "../include/load.h"

// ---- indexed (sparse) attention, reference ------------------------------------------------
//
// Grouped-query attention for every model on the general path: full,
// sliding-window, with sinks, or limited to the indexer's selected groups
// (attention/indexer.metal). The oracle for attention/split.metal and
// attention/matrix.metal.

struct QSAParams {
    uint tokens;
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;
    uint ratio;          // indexer group size (positions)
    uint hasIndexer;     // 0: every earlier position
    uint groups;         // row width of `selected`
    float scale;
    uint window;         // sliding window (positions a query sees, its own included); 0: none
    uint sinks;          // 1: `sinks` holds a logit per head that joins each softmax (gpt-oss)
};

constant uint kQSAMaxDimPerLane = 16;   // headDim <= 512

// out[t, h*hd + d] = softmax-weighted sum of v over the positions token t
// attends to: every position <= its own when there is no indexer, else
// those in selected groups plus the unfinished group; with a window only
// the last `window` of them (position > pos - window, as transformers). Online softmax in
// position order. With sinks, head h's sink logit is one more softmax
// term with a zero value (as transformers: it only adds to the
// denominator), taken first. One simdgroup per (head, token); lane i owns
// dims i, i + 32, ... KV: the cache's element format (LoadF32 / LoadBF16).
template <typename KV>
kernel void qsa_attention(device const float *q                    [[buffer(0)]],
                          device const typename KV::storage *kCache [[buffer(1)]],
                          device const typename KV::storage *vCache [[buffer(2)]],
                          device const uchar *selected   [[buffer(3)]],
                          device float *out              [[buffer(4)]],
                          constant QSAParams &p          [[buffer(5)]],
                          device const float *sinks      [[buffer(6)]],
                          uint2 tg  [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]])
{
    uint h = tg.x, t = tg.y;
    if (h >= p.heads || t >= p.tokens) return;
    uint kv = h / (p.heads / p.kvHeads);
    uint pos = p.startPos + t;
    uint complete = (pos + 1) / p.ratio;
    uint per = (p.headDim + 31) / 32;
    float qv[kQSAMaxDimPerLane], acc[kQSAMaxDimPerLane];
    device const float *qh = q + (t * p.heads + h) * p.headDim;
    for (uint m = 0; m < per; ++m) {
        uint d = lane + 32 * m;
        qv[m] = d < p.headDim ? qh[d] : 0.0f;
        acc[m] = 0.0f;
    }
    float runMax = -INFINITY, runSum = 0.0f;
    if (p.sinks) { runMax = sinks[h]; runSum = 1.0f; }
    uint row = p.kvHeads * p.headDim;
    uint lo = p.window != 0 && pos + 1 > p.window ? pos + 1 - p.window : 0;
    for (uint j = lo; j <= pos; ++j) {
        if (p.hasIndexer) {
            uint g = j / p.ratio;
            if (g < complete && selected[t * p.groups + g] == 0) continue;
        }
        device const typename KV::storage *k = kCache + j * row + kv * p.headDim;
        float d = 0.0f;
        for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) d += qv[m] * KV::load(k, e); }
        float s = simd_sum(d) * p.scale;
        float newMax = max(runMax, s);
        float corr = exp(runMax - newMax), w = exp(s - newMax);
        runSum = runSum * corr + w;
        device const typename KV::storage *v = vCache + j * row + kv * p.headDim;
        for (uint m = 0; m < per; ++m) {
            uint e = lane + 32 * m;
            if (e < p.headDim) acc[m] = acc[m] * corr + w * KV::load(v, e);
        }
        runMax = newMax;
    }
    device float *o = out + (t * p.heads + h) * p.headDim;
    for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) o[e] = acc[m] / runSum; }
}

template [[host_name("qsa_attention_f32")]] kernel void qsa_attention<LoadF32>(
    device const float *, device const float *, device const float *, device const uchar *, device float *,
    constant QSAParams &, device const float *, uint2, uint);
template [[host_name("qsa_attention_bf16")]] kernel void qsa_attention<LoadBF16>(
    device const float *, device const ushort *, device const ushort *, device const uchar *, device float *,
    constant QSAParams &, device const float *, uint2, uint);
