#include "../include/hybrid.h"

// ---- indexed (sparse) attention ---------------------------------------------------------

struct CompressParams {
    uint firstGroup;
    uint groups;      // groups to compress, from firstGroup
    uint ratio;       // positions per group
    uint dim;
    uint ropeDim;     // half-split rope on the first ropeDim dims
    float eps;
    float offset;     // norm weight offset
};

// Compressed indexer key of group g: mean of the raw keys at positions
// g*ratio ..< (g+1)*ratio, RMSNorm (offset + w), rope at position g*ratio.
// One threadgroup (kRowThreads) per group.
template <typename L>
kernel void qsa_compress(device const float *rawK               [[buffer(0)]],
                         device const typename L::storage *w    [[buffer(1)]],
                         device const float *invFreq            [[buffer(2)]],
                         device float *keys                     [[buffer(3)]],
                         constant CompressParams &p             [[buffer(4)]],
                         uint gi   [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    threadgroup float normed[512];
    if (gi >= p.groups) return;
    uint g = p.firstGroup + gi;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kRowThreads) {
        float acc = 0.0f;
        for (uint m = 0; m < p.ratio; ++m) acc += rawK[(g * p.ratio + m) * p.dim + i];
        float mean = acc / float(p.ratio);
        normed[i] = mean;
        ss += mean * mean;
    }
    float inv = rsqrt(row_sum(ss, partial, lane, sg) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += kRowThreads) normed[i] = (normed[i] * inv) * (p.offset + L::load(w, i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_ = p.ropeDim / 2;
    float pos = float(g * p.ratio);
    device float *out = keys + g * p.dim;
    for (uint i = tid; i < p.dim; i += kRowThreads) {
        if (i < p.ropeDim) {
            uint f = i % half_;
            float angle = pos * invFreq[f], c = cos(angle), s = sin(angle);
            out[i] = i < half_ ? normed[i] * c - normed[i + half_] * s : normed[i] * c + normed[i - half_] * s;
        } else {
            out[i] = normed[i];
        }
    }
}

template [[host_name("qsa_compress_f32")]] kernel void qsa_compress<LoadF32>(
    device const float *, device const float *, device const float *, device float *, constant CompressParams &,
    uint, uint, uint, uint);
template [[host_name("qsa_compress_bf16")]] kernel void qsa_compress<LoadBF16>(
    device const float *, device const ushort *, device const float *, device float *, constant CompressParams &,
    uint, uint, uint, uint);

struct ScoreParams {
    uint tokens;
    uint heads;       // indexer query heads
    uint dim;
    uint ratio;
    uint groups;      // groups scored per token (row width of scores)
    uint startPos;    // position of token 0
    float scale;      // dim^-0.5
};

// scores[t, g] = scale * sum_h relu(q[t, h] . key[g]) for complete groups
// (g < (pos + 1) / ratio), else -inf. One simdgroup per (group, token).
kernel void qsa_scores(device const float *q      [[buffer(0)]],
                       device const float *keys   [[buffer(1)]],
                       device float *scores       [[buffer(2)]],
                       constant ScoreParams &p    [[buffer(3)]],
                       uint2 tg  [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]])
{
    uint g = tg.x, t = tg.y;
    if (g >= p.groups || t >= p.tokens) return;
    uint complete = (p.startPos + t + 1) / p.ratio;
    if (g >= complete) { if (lane == 0) scores[t * p.groups + g] = -INFINITY; return; }
    float acc = 0.0f;
    for (uint h = 0; h < p.heads; ++h) {
        device const float *qh = q + (t * p.heads + h) * p.dim;
        float d = 0.0f;
        for (uint i = lane; i < p.dim; i += 32) d += qh[i] * keys[g * p.dim + i];
        acc += max(simd_sum(d), 0.0f);
    }
    if (lane == 0) scores[t * p.groups + g] = acc * p.scale;
}

struct SelectParams {
    uint tokens;
    uint groups;
    uint budgetGroups;
    uint startPos;
    uint ratio;
};

// selected[t, g] = 1 for the budgetGroups highest-scoring complete groups
// (the lowest index wins ties): g is chosen when fewer than budgetGroups
// complete groups beat it. Grid: (groups, tokens).
kernel void qsa_select(device const float *scores [[buffer(0)]],
                       device uchar *selected     [[buffer(1)]],
                       constant SelectParams &p   [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint g = gid.x, t = gid.y;
    if (g >= p.groups || t >= p.tokens) return;
    uint complete = min((p.startPos + t + 1) / p.ratio, p.groups);
    uchar sel = 0;
    if (g < complete) {
        float s = scores[t * p.groups + g];
        uint beaten = 0;
        for (uint o = 0; o < complete && beaten < p.budgetGroups; ++o) {
            float so = scores[t * p.groups + o];
            beaten += (so > s || (so == s && o < g)) ? 1 : 0;
        }
        sel = beaten < p.budgetGroups ? 1 : 0;
    }
    selected[t * p.groups + g] = sel;
}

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
// dims i, i + 32, ...
kernel void qsa_attention(device const float *q          [[buffer(0)]],
                          device const float *kCache     [[buffer(1)]],
                          device const float *vCache     [[buffer(2)]],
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
        device const float *k = kCache + j * row + kv * p.headDim;
        float d = 0.0f;
        for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) d += qv[m] * k[e]; }
        float s = simd_sum(d) * p.scale;
        float newMax = max(runMax, s);
        float corr = exp(runMax - newMax), w = exp(s - newMax);
        runSum = runSum * corr + w;
        device const float *v = vCache + j * row + kv * p.headDim;
        for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) acc[m] = acc[m] * corr + w * v[e]; }
        runMax = newMax;
    }
    device float *o = out + (t * p.heads + h) * p.headDim;
    for (uint m = 0; m < per; ++m) { uint e = lane + 32 * m; if (e < p.headDim) o[e] = acc[m] / runSum; }
}
