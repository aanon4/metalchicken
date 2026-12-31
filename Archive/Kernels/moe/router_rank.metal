#include "../include/load.h"
#include "../include/moe.h"
#include "../include/select.h"

// ---- router selection without rounds ----------------------------------------------
//
// router_select_flat's choice and weights (the same bits) for up to 256
// experts without groups: a thread per expert counts the experts before its
// own, so all of the best are known at once instead of one after another. The
// weights are worked out as there, by one thread. M5 Max, 2026-12-30, Qwen4's 256
// experts, best 8, us at 1 to 8 tokens: 12.6 -> 6.2 (1.6 a launch that does nothing).

constant uint kRankExperts = 256;
constant uint kRankTopK = 16;

// Threadgroups: tokens x (experts rounded up to whole simdgroups).
template <typename L>
kernel void router_select_rank(device const float *logits              [[buffer(0)]],
                               device const typename L::storage *bias  [[buffer(1)]],
                               device int *outIndices                  [[buffer(2)]],
                               device float *outWeights                [[buffer(3)]],
                               constant RouterParams &p                [[buffer(4)]],
                               uint t    [[threadgroup_position_in_grid]],
                               uint i    [[thread_index_in_threadgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 score4[kRankExperts / 4], value4[kRankExperts / 4];   // what ranks; what weighs
    threadgroup float *score = (threadgroup float *)score4, *value = (threadgroup float *)value4;
    threadgroup float tops[kRankExperts / 32];
    threadgroup uint picked[kRankExperts / 32];
    const uint experts = p.experts, topK = p.topK, groups = (experts + 31) / 32;
    bool live = i < experts;
    float logit = live ? logits[t * experts + i] : -INFINITY, mine = logit, weighs = 0.0f;
    if (!p.softmax && live) {
        weighs = sigmoid_f(logit);
        mine = weighs + (p.hasBias ? L::load(bias, i) : 0.0f);
    }
    score[i] = mine;
    tops[sg] = simd_max(mine);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Experts before this one (better, select.h). 8 loads at a time: one by one each waits for the last.
    ushort rank = 0;
    for (uint j = 0; j < 8 * groups; j += 8) {
        float4 o[8];
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8; ++q) o[q] = score4[j + q];
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8; ++q) {
            ushort4 e = ushort(4 * (j + q)) + ushort4(0, 1, 2, 3);
            ushort4 before = select(ushort4(0), ushort4(1), o[q] > mine || (o[q] == mine && e < ushort(i)));
            rank += before.x + before.y + before.z + before.w;
        }
    }
    if (p.softmax) weighs = exp(logit - simd_max(lane < groups ? tops[lane] : -INFINITY));
    value[i] = weighs;
    picked[sg] = simd_or(live && rank < topK ? 1u << lane : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i != 0) return;

    // NaNs rank first, all of them: never fewer than topK, and no more are taken.
    uint chosen[kRankTopK], n = 0;
    for (uint g = 0; g < groups; ++g)
        for (uint left = picked[g]; left != 0 && n < topK; left &= left - 1) chosen[n++] = 32 * g + ctz(left);
    float w[kRankTopK], sum = 0.0f, denom;
    if (p.softmax) {
        float total = 0.0f;   // in index order, as the reference (missing experts add 0)
        for (uint g = 0; g < groups; ++g) {
            float4 v[8];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) v[j] = value4[8 * g + j];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) { total += v[j].x; total += v[j].y; total += v[j].z; total += v[j].w; }
        }
        for (uint k = 0; k < topK; ++k) { w[k] = value[chosen[k]] / total; sum += w[k]; }
        denom = p.normalize ? sum : 1.0f;
    } else {
        for (uint k = 0; k < topK; ++k) { w[k] = value[chosen[k]]; sum += w[k]; }
        denom = p.normalize ? (sum + 1e-20f) : 1.0f;
    }
    for (uint k = 0; k < topK; ++k) {
        outIndices[t * topK + k] = int(chosen[k]);
        outWeights[t * topK + k] = (w[k] / denom) * p.scaling;
    }
}

template [[host_name("router_select_rank_f32")]] kernel void router_select_rank<LoadF32>(
    device const float *, device const float *, device int *, device float *, constant RouterParams &, uint, uint, uint, uint);
template [[host_name("router_select_rank_bf16")]] kernel void router_select_rank<LoadBF16>(
    device const float *, device const ushort *, device int *, device float *, constant RouterParams &, uint, uint, uint, uint);
