#pragma METAL fp math_mode(relaxed)
#include "../include/lanes.h"
#include "../include/indexer.h"

// The indexer in generation steps, for attention/attend_step.

// scores[t, g] as qsa_scores, on the matrix units with float32 accuracy: a tile
// is 32 groups' keys and 8 query heads (8 / heads tokens; 1, 2, 4 or 8 heads),
// rounded to halves in rows 0-7 and what that left in rows 8-15, the keys
// likewise. A token's bits do not depend on the others. dim a multiple of 16.
// Grid: (groups / 32, tokens x heads / 8) x 32, rounded up.
kernel void qsa_scores_step(device const float *q     [[buffer(0)]],   // [tokens, heads, dim]
                            device const float *keys  [[buffer(1)]],   // [groups, dim]
                            device float *scores      [[buffer(2)]],
                            constant ScoreParams &p   [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint li  [[thread_index_in_simdgroup]])
{
    ushort lane = ushort(li);
    ushort2 at = lane_at(lane);
    uint t = (tg.y * 8 + at.y) / p.heads, g0 = tg.x * 32;
    device const float *qr = q + ulong(min(t, p.tokens - 1) * p.heads + at.y % p.heads) * p.dim + at.x;
    device const float *kp = keys + ulong(g0 + at.y) * p.dim + at.x;
    LaneOp op;
    LaneAcc sums;
    xt_clear(sums);
    LaneRows l;
    LaneWeights w;
    for (uint d = 0; d < p.dim; d += 16) {
        float4 f = *(device const packed_float4 *)(qr + d), k[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) k[j] = g0 + at.y + 8 * j < p.groups ? float4(*(device const packed_float4 *)(kp + 8 * j * p.dim + d)) : 0.0f;
        half4 a = half4(f), b = half4(f - float4(a)), u[4], v[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) { u[j] = half4(k[j]); v[j] = half4(k[j] - float4(u[j])); }
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 4; ++e) { l[e] = a[e]; l[4 + e] = b[e]; }
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) w[e] = u[e / 4][e % 4];
        op.run(l, w, sums);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) w[e] = v[e / 4][e % 4];
        op.run(l, w, sums);
    }
    #pragma clang loop unroll(full)
    for (ushort h = 0; h < 2; ++h) {
        float4 r;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) r[i] = max(sums[8 * h + i] + sums[8 * h + 4 + i], 0.0f);
        // A token's heads are neighbouring rows: bits 1, 2 and 4 of the lane (lane_at).
        if (p.heads >= 2) r += simd_shuffle_xor(r, 2);
        if (p.heads >= 4) r += simd_shuffle_xor(r, 4);
        if (p.heads >= 8) r += simd_shuffle_xor(r, 16);
        if (at.y % p.heads != 0 || t >= p.tokens) continue;
        uint complete = (p.startPos + t + 1) / p.ratio, g = g0 + at.x + 16 * h;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i)
            if (g + i < p.groups) scores[t * p.groups + g + i] = g + i < complete ? r[i] * p.scale : -INFINITY;
    }
}

// lists[t] = how many groups token t sees, then which, in order: the ones
// qsa_select picks and the unfinished one. All of them, without a look at the
// scores, while they fit the budget. One threadgroup per token; any number of
// simdgroups gives the same list. budgetGroups at least 4.
kernel void qsa_select_step(device const float *scores [[buffer(0)]],
                            device uint *lists         [[buffer(1)]],
                            constant SelectParams &p   [[buffer(2)]],
                            constant uint &listStride  [[buffer(3)]],
                            uint t    [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint sgs  [[simdgroups_per_threadgroup]])
{
    threadgroup uint4 part[kSelectSimdgroups][4];
    threadgroup uint2 counts[kSelectSimdgroups];
    uint complete = min((p.startPos + t + 1) / p.ratio, p.groups), open = complete * p.ratio <= p.startPos + t ? 1 : 0;
    device const float *row = scores + ulong(t) * p.groups;
    device uint *list = lists + ulong(t) * listStride;
    uint threads = 32 * sgs, tid = 32 * sg + lane;
    if (complete <= p.budgetGroups) {
        for (uint g = tid; g < complete + open; g += threads) list[1 + g] = g;
        if (tid == 0) list[0] = complete + open;
        return;
    }
    uint per = (complete + 128 * sgs - 1) / (128 * sgs) * 128, lo = min(sg * per, complete), hi = min(lo + per, complete);
    uint last = p.groups - 4;   // a load's first group, at most
    uint rank = p.budgetGroups, found = select_cutoff(row, lo, hi, last, rank, part, lane, sg, sgs);
    // How many this simdgroup has of the cut-off score, and of larger ones.
    uint2 n = 0;
    for (uint i = lo + 4 * lane; i < hi; i += 128) {
        uint at = min(i, last);
        uint4 g = at + uint4(0, 1, 2, 3), k = select_keys(row, at);
        bool4 in = g >= i && g < hi;
        uint4 e = uint4(in && k == found), m = uint4(in && k > found);
        n += uint2(e.x + e.y + e.z + e.w, m.x + m.y + m.z + m.w);
    }
    n = simd_sum(n);
    if (lane == 0) counts[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n = simd_sum(lane < sg ? counts[lane] : uint2(0));      // before it
    uint ties = n.x, next = 1 + n.y + min(n.x, rank);
    for (uint i = lo; i < hi; i += 128) {
        uint from = i + 4 * lane, at = min(from, last);
        uint4 g = at + uint4(0, 1, 2, 3), k = select_keys(row, at);
        bool4 in = g >= from && g < hi, tie = in && k == found;
        uint4 e = uint4(tie);
        uint c = e.x + e.y + e.z + e.w, r = ties + simd_prefix_exclusive_sum(c);
        uint4 rs = r + uint4(0, e.x, e.x + e.y, e.x + e.y + e.z);
        bool4 take = (in && k > found) || (tie && rs < rank);
        uint4 u = uint4(take);
        uint taken = u.x + u.y + u.z + u.w, to = next + simd_prefix_exclusive_sum(taken);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) if (take[j]) list[to++] = g[j];
        next += simd_sum(taken);
        ties += simd_sum(c);
    }
    if (tid == 0) {
        list[0] = p.budgetGroups + open;
        if (open) list[1 + p.budgetGroups] = complete;
    }
}
