#include "../include/load.h"
#include "../include/moe.h"
#include "../include/select.h"

// ---- router selection ---------------------------------------------------------
//
// One simdgroup per token. Same arithmetic as moe/router_ref.metal's router_select
// (same score expressions, same tie rule, same weight sum order), so the
// chosen experts and weights are bit-identical to the reference.
// Host limits: experts <= kRouterMaxExperts, groups <= 64, topK <= 16.

constant uint kRouterMaxExperts = 1024;
constant uint kRouterMaxTopK = 16;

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

    // Softmax (no bias; groups by their best logit): select by logit. The max is exact in any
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

    // Group mask: topKGroups groups by top-2 sum (or best score: groupMax), lowest index on ties.
    if (p.topKGroups >= p.groups) {
        if (lane == 0) groupMaskShared = (p.groups >= 64) ? ~0ul : ((1ul << p.groups) - 1);
    } else {
        for (uint g = lane; g < p.groups; g += 32) {
            float m1 = -INFINITY, m2 = -INFINITY;
            for (uint e = g * perGroup; e < (g + 1) * perGroup; ++e) {
                float c = choice[e];
                if (c > m1) { m2 = m1; m1 = c; } else if (c > m2) { m2 = c; }
            }
            gscore[g] = (perGroup >= 2 && !p.groupMax) ? m1 + m2 : m1;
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
            if (bi == 0xffffffffu || better(c, e, bv, bi)) { bv = c; bi = e; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if (oi != 0xffffffffu && (bi == 0xffffffffu || better(ov, oi, bv, bi))) { bv = ov; bi = oi; }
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

template [[host_name("router_select_fast_f32")]] kernel void router_select_fast<LoadF32>(
    device const float *, device const float *, device int *, device float *, constant RouterParams &, uint, uint);
template [[host_name("router_select_fast_bf16")]] kernel void router_select_fast<LoadBF16>(
    device const float *, device const ushort *, device int *, device float *, constant RouterParams &, uint, uint);

// router_select_fast without expert groups (the same bits): each lane keeps
// the best of its own experts, and after a pick only the picked expert's
// lane looks again, instead of every lane at every pick.
template <typename L>
kernel void router_select_flat(device const float *logits              [[buffer(0)]],
                               device const typename L::storage *bias  [[buffer(1)]],
                               device int *outIndices                  [[buffer(2)]],
                               device float *outWeights                [[buffer(3)]],
                               constant RouterParams &p                [[buffer(4)]],
                               uint t    [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.tokens) return;
    threadgroup float4 choice4[kRouterMaxExperts / 4];   // softmax: the exps
    threadgroup float *choice = (threadgroup float *)choice4;
    device const float *lg = logits + t * p.experts;
    const uint experts = p.experts, topK = p.topK;

    // This lane's best expert not taken yet (bi: none left = all ones).
    float bv = -INFINITY;
    uint bi = 0xffffffffu, taken = 0;
    if (p.softmax) {
        for (uint e = lane; e < experts; e += 32) {
            float c = lg[e];
            if (bi == 0xffffffffu || better(c, e, bv, bi)) { bv = c; bi = e; }
        }
        float top = simd_max(bv);
        for (uint e = lane; e < experts; e += 32) choice[e] = exp(lg[e] - top);
    } else {
        for (uint e = lane; e < experts; e += 32) {
            float c = sigmoid_f(lg[e]) + (p.hasBias ? L::load(bias, e) : 0.0f);
            choice[e] = c;
            if (bi == 0xffffffffu || better(c, e, bv, bi)) { bv = c; bi = e; }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint chosen[kRouterMaxTopK];
    for (uint k = 0; k < topK; ++k) {
        float top = simd_max(bi == 0xffffffffu ? -INFINITY : bv);
        uint pick = simd_min(bv == top ? bi : 0xffffffffu);
        if (pick == 0xffffffffu) pick = simd_min(bi);   // only NaNs left: stay in range
        chosen[k] = pick;
        if (pick == bi) {
            taken |= 1u << (pick / 32);
            bv = -INFINITY; bi = 0xffffffffu;
            for (uint j = 0, e = lane; e < experts; ++j, e += 32) {
                if (taken & (1u << j)) continue;
                float c = p.softmax ? lg[e] : choice[e];
                if (bi == 0xffffffffu || better(c, e, bv, bi)) { bv = c; bi = e; }
            }
        }
    }
    if (lane != 0) return;

    for (uint i = 1; i < topK; ++i) {
        uint v = chosen[i];
        int j = int(i) - 1;
        while (j >= 0 && chosen[j] > v) { chosen[j + 1] = chosen[j]; --j; }
        chosen[j + 1] = v;
    }
    float w[kRouterMaxTopK];
    float sum = 0.0f, denom;
    if (p.softmax) {
        // In index order, as the reference; 32 loads at a time (one by one,
        // each add waits for its load: most of this kernel's time).
        float total = 0.0f;
        uint e = 0;
        for (; e + 32 <= experts; e += 32) {
            float4 v[8];
            threadgroup const float4 *from = (threadgroup const float4 *)(choice + e);
            for (uint j = 0; j < 8; ++j) v[j] = from[j];
            for (uint j = 0; j < 8; ++j) { total += v[j].x; total += v[j].y; total += v[j].z; total += v[j].w; }
        }
        for (; e < experts; ++e) total += choice[e];
        for (uint k = 0; k < topK; ++k) { w[k] = choice[chosen[k]] / total; sum += w[k]; }
        denom = p.normalize ? sum : 1.0f;
    } else {
        for (uint k = 0; k < topK; ++k) { w[k] = sigmoid_f(lg[chosen[k]]); sum += w[k]; }
        denom = p.normalize ? (sum + 1e-20f) : 1.0f;
    }
    for (uint k = 0; k < topK; ++k) {
        outIndices[t * topK + k] = int(chosen[k]);
        outWeights[t * topK + k] = (w[k] / denom) * p.scaling;
    }
}

template [[host_name("router_select_flat_f32")]] kernel void router_select_flat<LoadF32>(
    device const float *, device const float *, device int *, device float *, constant RouterParams &, uint, uint);
template [[host_name("router_select_flat_bf16")]] kernel void router_select_flat<LoadBF16>(
    device const float *, device const ushort *, device int *, device float *, constant RouterParams &, uint, uint);
