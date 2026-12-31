#include "../include/load.h"
#include "../include/moe.h"
#include "../include/select.h"

// ---- router selection in registers ----------------------------------------------
//
// router_select's choice and weights (the same bits) without expert groups: one
// simdgroup per token, each lane N neighbouring experts, so that the chosen ones
// come out in order. The softmax's total is added up in index order, as the
// reference does: that is half of the time (M5 Max, Qwen4's 256 experts, best 8).
// us at 64 / 512 / 2048 tokens, 2026-12-31: 4.3 / 6.8 / 20.4; before, a thread per
// expert that counted the experts before its own: 2048 tokens 126.

// Up to 32 N experts. Threadgroups: tokens x 32.
template <typename L, uint N>
kernel void router_select_lanes(device const float *logits              [[buffer(0)]],
                                device const typename L::storage *bias  [[buffer(1)]],
                                device int *outIndices                  [[buffer(2)]],
                                device float *outWeights                [[buffer(3)]],
                                constant RouterParams &p                [[buffer(4)]],
                                uint t    [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]])
{
    // What weighs, and what is left to choose from: -infinity where there is
    // nothing (any more), so scores stay above it, and NaNs come first.
    float value[N], left[N], largest = -INFINITY;
    uint here = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint e = lane * N + i;
        value[i] = 0.0f;
        left[i] = -INFINITY;
        if (e >= p.experts) continue;
        here |= 1u << i;
        float v = logits[t * p.experts + e];
        value[i] = p.softmax ? v : sigmoid_f(v);
        if (!p.softmax) v = value[i] + (p.hasBias ? L::load(bias, e) : 0.0f);
        largest = max(largest, v);
        left[i] = isnan(v) ? INFINITY : max(v, -FLT_MAX);
    }
    uint mask = 0;                                  // of this lane's, the chosen
    for (uint k = 0; k < p.topK; ++k) {
        float best = left[0];
        uint at = 0;
        #pragma clang loop unroll(full)
        for (uint i = 1; i < N; ++i) {              // the lowest of equal ones, as `better`
            bool higher = left[i] > best;
            best = select(best, left[i], higher);
            at = select(at, i, higher);
        }
        if (simd_min(best == simd_max(best) ? lane : 32u) != lane) continue;
        mask |= 1u << at;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) left[i] = select(left[i], -INFINITY, i == at);
    }
    if (p.softmax) {
        largest = simd_max(largest);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) value[i] = here >> i & 1 ? exp(value[i] - largest) : 0.0f;
        float total = 0.0f;
        for (ushort l = 0; l < min((p.experts + N - 1) / N, 32u); ++l) {     // lane by lane
            float s = total;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) s += value[i];
            total = simd_shuffle(s, l);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) value[i] /= total;
    }
    float denom = 1.0f;
    if (p.normalize) {
        denom = 0.0f;
        for (uint lanes = uint(simd_vote::vote_t(simd_ballot(mask != 0))); lanes != 0; lanes &= lanes - 1) {
            float s = denom;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) s = select(s, s + value[i], bool(mask >> i & 1));
            denom = simd_shuffle(s, ushort(ctz(lanes)));
        }
        if (!p.softmax) denom += 1e-20f;
    }
    uint to = t * p.topK + simd_prefix_exclusive_sum(popcount(mask));
    for (uint left = mask; left != 0; left &= left - 1, ++to) {
        uint i = ctz(left);
        outIndices[to] = int(lane * N + i);
        outWeights[to] = (value[i] / denom) * p.scaling;
    }
}

#define INSTANTIATE_SELECT(NAME, L, STORAGE, N)                                                      \
template [[host_name(NAME)]] kernel void router_select_lanes<L, N>(                                \
    device const float *, device const STORAGE *, device int *, device float *, constant RouterParams &, uint, uint);
INSTANTIATE_SELECT("router_select_lanes8_f32", LoadF32, float, 8)
INSTANTIATE_SELECT("router_select_lanes16_f32", LoadF32, float, 16)
INSTANTIATE_SELECT("router_select_lanes32_f32", LoadF32, float, 32)
INSTANTIATE_SELECT("router_select_lanes8_bf16", LoadBF16, ushort, 8)
INSTANTIATE_SELECT("router_select_lanes16_bf16", LoadBF16, ushort, 16)
INSTANTIATE_SELECT("router_select_lanes32_bf16", LoadBF16, ushort, 32)
