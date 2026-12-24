#include <metal_stdlib>
using namespace metal;

// ---- router selection ---------------------------------------------------------
//
// One simdgroup per token. Same arithmetic as moe/router_ref.metal's router_select
// (same score expressions, same tie rule, same weight sum order), so the
// chosen experts and weights are bit-identical to the reference.
// Host limits: experts <= kRouterMaxExperts, groups <= 64, topK <= 16.

struct RouterParams {
    uint tokens;
    uint experts;
    uint topK;
    uint groups;
    uint topKGroups;
    uint hasBias;
    uint normalize;
    float scaling;
    uint softmax;    // 1: softmax over all experts (Qwen), 0: sigmoid (DeepSeek)
};

constant uint kRouterMaxExperts = 1024;
constant uint kRouterMaxTopK = 16;

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

struct BiasF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};
struct BiasBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

// Better candidate: larger score, or equal score at a lower index.
static inline bool router_better(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

template <typename L>
kernel void router_select_fast(device const float *logits              [[buffer(0)]],
                               device const typename L::storage *bias  [[buffer(1)]],
                               device int *outIndices                  [[buffer(2)]],
                               device float *outWeights                [[buffer(3)]],
                               constant RouterParams &p                [[buffer(4)]],
                               uint t    [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.tokens) return;
    threadgroup float choice[kRouterMaxExperts];
    threadgroup float gscore[64];
    threadgroup ulong groupMaskShared;
    device const float *lg = logits + t * p.experts;
    uint perGroup = p.experts / p.groups;

    // Softmax (no groups, no bias): select by logit. The max is exact in any
    // order; the exps are computed in parallel and summed in index order by
    // one lane, as the reference does, so weights are bit-identical.
    threadgroup float expv[kRouterMaxExperts];
    float softMax = -INFINITY;
    if (p.softmax) {
        for (uint e = lane; e < p.experts; e += 32) softMax = max(softMax, lg[e]);
        softMax = simd_max(softMax);
        for (uint e = lane; e < p.experts; e += 32) {
            choice[e] = lg[e];
            expv[e] = exp(lg[e] - softMax);
        }
    } else {
        for (uint e = lane; e < p.experts; e += 32)
            choice[e] = sigmoid_f(lg[e]) + (p.hasBias ? L::load(bias, e) : 0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Group mask: topKGroups groups by top-2 sum, lowest index on ties.
    if (p.topKGroups >= p.groups) {
        if (lane == 0) groupMaskShared = (p.groups >= 64) ? ~0ul : ((1ul << p.groups) - 1);
    } else {
        for (uint g = lane; g < p.groups; g += 32) {
            float m1 = -INFINITY, m2 = -INFINITY;
            for (uint e = g * perGroup; e < (g + 1) * perGroup; ++e) {
                float c = choice[e];
                if (c > m1) { m2 = m1; m1 = c; } else if (c > m2) { m2 = c; }
            }
            gscore[g] = (perGroup >= 2) ? m1 + m2 : m1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            ulong mask = 0;
            for (uint pick = 0; pick < p.topKGroups; ++pick) {
                int best = -1;
                float bestScore = -INFINITY;
                for (uint g = 0; g < p.groups; ++g) {
                    if (mask & (1ul << g)) continue;
                    if (best < 0 || gscore[g] > bestScore) { best = int(g); bestScore = gscore[g]; }
                }
                mask |= (1ul << uint(best));
            }
            groupMaskShared = mask;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ulong groupMask = groupMaskShared;

    // Top-k: simdgroup argmax per pick over eligible, not yet chosen experts.
    uint chosen[kRouterMaxTopK];
    uint taken = 0;   // bit j: this lane's expert lane + 32 j already chosen
    for (uint k = 0; k < p.topK; ++k) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint e = lane; e < p.experts; e += 32) {
            if (!(groupMask & (1ul << (e / perGroup)))) continue;
            if (taken & (1u << (e / 32))) continue;
            float c = choice[e];
            if (bi == 0xffffffffu || router_better(c, e, bv, bi)) { bv = c; bi = e; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if (oi != 0xffffffffu && (bi == 0xffffffffu || router_better(ov, oi, bv, bi))) { bv = ov; bi = oi; }
        }
        chosen[k] = bi;
        if (lane == bi % 32) taken |= 1u << (bi / 32);
    }

    if (lane == 0) {
        for (uint i = 1; i < p.topK; ++i) {
            uint v = chosen[i];
            int j = int(i) - 1;
            while (j >= 0 && chosen[j] > v) { chosen[j + 1] = chosen[j]; --j; }
            chosen[j + 1] = v;
        }
        float w[kRouterMaxTopK];
        float sum = 0.0f;
        float denom;
        if (p.softmax) {
            float total = 0.0f;
            for (uint e = 0; e < p.experts; ++e) total += expv[e];
            for (uint k = 0; k < p.topK; ++k) { w[k] = expv[chosen[k]] / total; sum += w[k]; }
            denom = p.normalize ? sum : 1.0f;
        } else {
            for (uint k = 0; k < p.topK; ++k) { w[k] = sigmoid_f(lg[chosen[k]]); sum += w[k]; }
            denom = p.normalize ? (sum + 1e-20f) : 1.0f;
        }
        for (uint k = 0; k < p.topK; ++k) {
            outIndices[t * p.topK + k] = int(chosen[k]);
            outWeights[t * p.topK + k] = (w[k] / denom) * p.scaling;
        }
    }
}

template [[host_name("router_select_fast_f32")]] kernel void router_select_fast<BiasF32>(
    device const float *, device const float *, device int *, device float *, constant RouterParams &, uint, uint);
template [[host_name("router_select_fast_bf16")]] kernel void router_select_fast<BiasBF16>(
    device const float *, device const ushort *, device int *, device float *, constant RouterParams &, uint, uint);
