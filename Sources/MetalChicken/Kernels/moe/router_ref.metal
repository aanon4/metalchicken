#include "../include/moe_ref.h"

// ---- router selection -------------------------------------------------------

// One thread per token. Sigmoid scores; selection uses score + bias; groups
// are ranked by the sum of their top-2 biased scores (transformers'
// DeepseekV3TopkRouter); weights use the unbiased scores.
template <typename L>
kernel void router_select(device const float *logits              [[buffer(0)]],
                          device const typename L::storage *bias  [[buffer(1)]],
                          device int *outIndices                  [[buffer(2)]],
                          device float *outWeights                [[buffer(3)]],
                          constant RouterParams &p                [[buffer(4)]],
                          uint t [[thread_position_in_grid]])
{
    if (t >= p.tokens) return;
    device const float *lg = logits + t * p.experts;
    uint perGroup = p.experts / p.groups;

    if (p.softmax) {
        // Softmax probabilities; selection by logit (same order), lowest
        // index on ties; weights renormalised over the chosen experts if
        // asked. Groups (DeepSeek-V2): topKGroups groups by their best
        // logit, lowest index on ties, then top-k within them.
        float m = -INFINITY;
        for (uint e = 0; e < p.experts; ++e) m = max(m, lg[e]);
        float total = 0.0f;
        for (uint e = 0; e < p.experts; ++e) total += exp(lg[e] - m);
        ulong sMask = (p.groups >= 64) ? ~0ul : ((1ul << p.groups) - 1);
        if (p.topKGroups < p.groups) {
            sMask = 0;
            for (uint pick = 0; pick < p.topKGroups; ++pick) {
                int best = -1;
                float bestScore = -INFINITY;
                for (uint g = 0; g < p.groups; ++g) {
                    if (sMask & (1ul << g)) continue;
                    float s = -INFINITY;
                    for (uint e = g * perGroup; e < (g + 1) * perGroup; ++e) s = max(s, lg[e]);
                    if (best < 0 || s > bestScore) { best = int(g); bestScore = s; }
                }
                sMask |= (1ul << uint(best));
            }
        }
        uint chosen[kMaxTopK];
        for (uint k = 0; k < p.topK; ++k) {
            int best = -1;
            for (uint e = 0; e < p.experts; ++e) {
                if (!(sMask & (1ul << (e / perGroup)))) continue;
                bool taken = false;
                for (uint j = 0; j < k; ++j) taken |= (chosen[j] == e);
                if (!taken && (best < 0 || lg[e] > lg[best])) best = int(e);
            }
            chosen[k] = uint(best);
        }
        for (uint i = 1; i < p.topK; ++i) {
            uint v = chosen[i];
            int j = int(i) - 1;
            while (j >= 0 && chosen[j] > v) { chosen[j + 1] = chosen[j]; --j; }
            chosen[j + 1] = v;
        }
        float w[kMaxTopK];
        float sum = 0.0f;
        for (uint k = 0; k < p.topK; ++k) { w[k] = exp(lg[chosen[k]] - m) / total; sum += w[k]; }
        float denom = p.normalize ? sum : 1.0f;
        for (uint k = 0; k < p.topK; ++k) {
            outIndices[t * p.topK + k] = int(chosen[k]);
            outWeights[t * p.topK + k] = (w[k] / denom) * p.scaling;
        }
        return;
    }

    // Group mask: pick topKGroups groups by top-2 sum, lowest index on ties.
    ulong groupMask = 0;
    if (p.topKGroups >= p.groups) {
        groupMask = (p.groups >= 64) ? ~0ul : ((1ul << p.groups) - 1);
    } else {
        for (uint pick = 0; pick < p.topKGroups; ++pick) {
            int best = -1;
            float bestScore = -INFINITY;
            for (uint g = 0; g < p.groups; ++g) {
                if (groupMask & (1ul << g)) continue;
                float m1 = -INFINITY, m2 = -INFINITY;
                for (uint e = g * perGroup; e < (g + 1) * perGroup; ++e) {
                    float c = sigmoid_f(lg[e]) + (p.hasBias ? L::load(bias, e) : 0.0f);
                    if (c > m1) { m2 = m1; m1 = c; } else if (c > m2) { m2 = c; }
                }
                float s = (perGroup >= 2) ? m1 + m2 : m1;
                if (best < 0 || s > bestScore) { best = int(g); bestScore = s; }
            }
            groupMask |= (1ul << uint(best));
        }
    }

    // Top-k experts within the chosen groups, lowest index on ties.
    uint chosen[kMaxTopK];
    for (uint k = 0; k < p.topK; ++k) {
        int best = -1;
        float bestScore = -INFINITY;
        for (uint e = 0; e < p.experts; ++e) {
            if (!(groupMask & (1ul << (e / perGroup)))) continue;
            bool taken = false;
            for (uint j = 0; j < k; ++j) taken |= (chosen[j] == e);
            if (taken) continue;
            float c = sigmoid_f(lg[e]) + (p.hasBias ? L::load(bias, e) : 0.0f);
            if (best < 0 || c > bestScore) { best = int(e); bestScore = c; }
        }
        chosen[k] = uint(best);
    }

    // Emit sorted by expert index (insertion sort, k is small).
    for (uint i = 1; i < p.topK; ++i) {
        uint v = chosen[i];
        int j = int(i) - 1;
        while (j >= 0 && chosen[j] > v) { chosen[j + 1] = chosen[j]; --j; }
        chosen[j + 1] = v;
    }
    float w[kMaxTopK];
    float sum = 0.0f;
    for (uint k = 0; k < p.topK; ++k) { w[k] = sigmoid_f(lg[chosen[k]]); sum += w[k]; }
    float denom = p.normalize ? (sum + 1e-20f) : 1.0f;
    for (uint k = 0; k < p.topK; ++k) {
        outIndices[t * p.topK + k] = int(chosen[k]);
        outWeights[t * p.topK + k] = (w[k] / denom) * p.scaling;
    }
}

template [[host_name("router_select_f32")]] kernel void router_select<LoadF32>(
    device const float *, device const float *, device int *, device float *, constant RouterParams &, uint);
template [[host_name("router_select_bf16")]] kernel void router_select<LoadBF16>(
    device const float *, device const ushort *, device int *, device float *, constant RouterParams &, uint);
