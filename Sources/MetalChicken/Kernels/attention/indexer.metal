#include "../include/rows.h"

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
// complete groups beat it. The reference: its time grows with the square of
// the groups. Grid: (groups, tokens).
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

// The same selection from the budgetGroups-th largest score, found 4 bits at
// a time from the top (counts of the 16 next digits among the scores that
// share the bits found so far), then the first groups of those equal to it.
// One threadgroup per token; each simdgroup takes consecutive groups, 4 per
// lane. Counts only, so any number of simdgroups gives the same result.
constant uint kSelectSimdgroups = 32;   // at most (Ops.selectSimdgroups)

// Larger for larger scores (-0 as 0).
static inline uint4 select_keys(device const float *row, uint i) {
    uint4 b = as_type<uint4>(float4(row[i], row[i + 1], row[i + 2], row[i + 3]));
    b = select(b, uint4(0), b == 0x80000000u);
    return select(b | 0x80000000u, ~b, b >= 0x80000000u);
}

kernel void qsa_select_fast(device const float *scores [[buffer(0)]],
                            device uchar *selected     [[buffer(1)]],
                            constant SelectParams &p   [[buffer(2)]],
                            uint t    [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint sgs  [[simdgroups_per_threadgroup]])
{
    threadgroup uint4 part[kSelectSimdgroups][4];
    threadgroup uint ties[kSelectSimdgroups];
    uint complete = min((p.startPos + t + 1) / p.ratio, p.groups);
    device const float *row = scores + ulong(t) * p.groups;
    device uchar *out = selected + ulong(t) * p.groups;
    uint threads = 32 * sgs, tid = 32 * sg + lane;
    if (complete <= p.budgetGroups) {
        for (uint g = tid; g < p.groups; g += threads) out[g] = g < complete ? 1 : 0;
        return;
    }
    for (uint g = complete + tid; g < p.groups; g += threads) out[g] = 0;
    // This simdgroup's groups, in whole rows of 128. The last row is read past
    // `complete` only where the scores buffer has it (those lanes count nothing).
    uint per = (complete + 128 * sgs - 1) / (128 * sgs) * 128, lo = min(sg * per, complete), hi = min(lo + per, complete);
    uint last = p.groups - 4;   // a load's first group, at most
    uint found = 0, rank = p.budgetGroups;
    for (int shift = 28; shift >= 0; shift -= 4) {
        uint4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (uint i = lo + 4 * lane; i < hi; i += 128) {
            uint at = min(i, last);
            uint4 g = at + uint4(0, 1, 2, 3), k = select_keys(row, at);
            bool4 in = g >= i && g < hi;
            if (shift < 28) in = in && (k >> (shift + 4)) == found;
            uint4 d = select(uint4(16), (k >> shift) & 15, in);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                c0 += uint4(d[j] == uint4(0, 1, 2, 3));
                c1 += uint4(d[j] == uint4(4, 5, 6, 7));
                c2 += uint4(d[j] == uint4(8, 9, 10, 11));
                c3 += uint4(d[j] == uint4(12, 13, 14, 15));
            }
        }
        c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3);
        if (sgs > 1) {
            if (lane == 0) { part[sg][0] = c0; part[sg][1] = c1; part[sg][2] = c2; part[sg][3] = c3; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool any = lane < sgs;
            c0 = simd_sum(any ? part[lane][0] : uint4(0)); c1 = simd_sum(any ? part[lane][1] : uint4(0));
            c2 = simd_sum(any ? part[lane][2] : uint4(0)); c3 = simd_sum(any ? part[lane][3] : uint4(0));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint c[16] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w};
        uint d = 15;
        while (d > 0 && rank > c[d]) { rank -= c[d]; --d; }
        found = (found << 4) | d;
    }
    // `rank` groups of score `found` are chosen, the first ones.
    uint before = 0;
    if (sgs > 1) {
        uint n = 0;
        for (uint i = lo + 4 * lane; i < hi; i += 128) {
            uint at = min(i, last);
            uint4 g = at + uint4(0, 1, 2, 3);
            uint4 e = uint4(select_keys(row, at) == found && g >= i && g < hi);
            n += e.x + e.y + e.z + e.w;
        }
        n = simd_sum(n);
        if (lane == 0) ties[sg] = n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        before = simd_sum(lane < sg ? ties[lane] : 0);
    }
    for (uint i = lo; i < hi; i += 128) {
        uint at = min(i + 4 * lane, last);
        uint4 g = at + uint4(0, 1, 2, 3), k = select_keys(row, at);
        bool4 in = g >= i + 4 * lane && g < hi, tie = in && k == found;
        uint4 e = uint4(tie);
        uint n = e.x + e.y + e.z + e.w, r = before + simd_prefix_exclusive_sum(n);
        uint4 rs = r + uint4(0, e.x, e.x + e.y, e.x + e.y + e.z);
        bool4 take = k > found || (tie && rs < rank);
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) if (in[j]) out[g[j]] = take[j] ? 1 : 0;
        before += simd_sum(n);
    }
}
