#include "../include/common.h"

// Batched routed experts (moe/experts_mm.metal, experts_thin, experts_tensor,
// experts_direct, experts_lanes): lists every expert's slots, cuts them into tiles
// and writes the tile kernels' indirect dispatch sizes. A slot is one of a token's
// topK choices, all different. In three launches, by a bit per expert and token:
// no kernel looks through the slots for an expert's own (one simdgroup per expert
// did until 2026-12-31: 55 us of Qwen4's 2048 tokens, now 13; M5 Max).

constant constexpr uint kWorklistMaxExperts = 1024;

struct WorklistParams {
    uint tokens;
    uint topK;
    uint experts;        // those in `indices`
    uint shared;         // 1: one more expert, after them, that takes every token
    uint gateUpTilesX;   // ceil(inter / outputs per tile)
    uint downTilesX;     // ceil(hidden / outputs per tile)
    uint tileRows;       // kEMMRows, or kETRows for thin tiles
};

// Words of 32 tokens per expert, and slots per token.
static inline uint worklist_words(constant WorklistParams &p) { return (p.tokens + 31) / 32; }
static inline uint worklist_slots(constant WorklistParams &p) { return p.topK + p.shared; }

// bits[e][w]: which of tokens 32 w .. 32 w + 31 chose expert e. Threadgroups: words x 128.
kernel void moe_worklist_bits(device const int *indices  [[buffer(0)]],
                              device uint *bits          [[buffer(1)]],
                              constant WorklistParams &p [[buffer(2)]],
                              uint w     [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint nthr  [[threads_per_threadgroup]])
{
    threadgroup atomic_uint chosen[kWorklistMaxExperts];
    for (uint e = tid; e < p.experts; e += nthr) atomic_store_explicit(&chosen[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32 * w * p.topK + tid; s < min(32 * (w + 1), p.tokens) * p.topK; s += nthr)
        atomic_fetch_or_explicit(&chosen[indices[s]], 1u << (s / p.topK % 32), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.experts; e += nthr) bits[e * worklist_words(p) + w] = atomic_load_explicit(&chosen[e], memory_order_relaxed);
}

// ranges[e] = (start in slotList, slots); tiles[] as uint4 (expert, start in slotList,
// rows, 0) in expert order; args[0..2] / args[3..5] as indirect dispatch sizes
// (tiles x, tile count, 1) for gate_up and down. One threadgroup, a thread or more per expert.
kernel void moe_worklist_tiles(device const uint *bits          [[buffer(0)]],
                               device uint2 *ranges             [[buffer(1)]],
                               device uint4 *tiles              [[buffer(2)]],
                               device uint *args                [[buffer(3)]],
                               constant WorklistParams &p       [[buffer(4)]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint nthr  [[threads_per_threadgroup]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup uint2 totals[kWorklistMaxExperts / 32];
    uint words = worklist_words(p), n = 0;
    if (tid < p.experts) {
        device const uint *mine = bits + tid * words;
        uint w = 0;
        for (; w + 16 <= words; w += 16) {          // 16 ahead: one by one each waits for the last
            uint4 some = 0;
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4; ++q) some += popcount(uint4(*(device const packed_uint4 *)(mine + w + 4 * q)));
            n += some.x + some.y + some.z + some.w;
        }
        for (; w < words; ++w) n += popcount(mine[w]);
    }
    uint2 own = uint2(n, (n + p.tileRows - 1) / p.tileRows), at = simd_prefix_exclusive_sum(own), all = 0;
    if (lane == 31) totals[sg] = at + own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < nthr / 32; ++g) {
        if (g < sg) at += totals[g];
        all += totals[g];
    }
    if (tid < p.experts) ranges[tid] = uint2(at.x, n);
    for (uint r = 0, j = at.y; r < n; r += p.tileRows, ++j) tiles[j] = uint4(tid, at.x + r, min(p.tileRows, n - r), 0);
    uint count = all.y;
    if (p.shared != 0) {
        count += (p.tokens + p.tileRows - 1) / p.tileRows;
        for (uint j = all.y + tid, r = tid * p.tileRows; j < count; j += nthr, r += nthr * p.tileRows)
            tiles[j] = uint4(p.experts, all.x + r, min(p.tileRows, p.tokens - r), 0);
    }
    if (tid != 0) return;
    if (p.shared != 0) ranges[p.experts] = uint2(all.x, p.tokens);
    args[0] = p.gateUpTilesX; args[1] = count; args[2] = 1;
    args[3] = p.downTilesX;   args[4] = count; args[5] = 1;
}

// Expert e's slots in order, from its start in slotList, and slotRow[s] = where slot
// s is there; slot k of token t is t * (topK + shared) + k, k by expert.
// Threadgroups: experts + shared, x 32.
kernel void moe_worklist_slots(device const uint *bits          [[buffer(0)]],
                               device const uint2 *ranges       [[buffer(1)]],
                               device const int *indices        [[buffer(2)]],
                               device int *slotList             [[buffer(3)]],
                               device int *slotRow              [[buffer(4)]],
                               constant WorklistParams &p       [[buffer(5)]],
                               uint e     [[threadgroup_position_in_grid]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint start = ranges[e].x, words = worklist_words(p);
    if (e == p.experts) {
        for (uint t = lane; t < p.tokens; t += 32) {
            uint slot = t * worklist_slots(p) + p.topK;
            slotList[start + t] = int(slot);
            slotRow[slot] = int(start + t);
        }
        return;
    }
    if (ranges[e].y == 0) return;
    for (uint base = 0; base < words; base += 32) {
        uint w = base + lane, left = w < words ? bits[e * words + w] : 0, n = popcount(left);
        uint at = start + simd_prefix_exclusive_sum(n);
        start += simd_sum(n);
        for (; left != 0; left &= left - 1, ++at) {
            uint t = 32 * w + ctz(left), k = 0;
            // As many of the token's experts are below this one.
            device const int *chosen = indices + t * p.topK;
            uint i = 0;
            for (; i + 4 <= p.topK; i += 4) {
                uint4 below = uint4(int4(*(device const packed_int4 *)(chosen + i)) < int(e));
                k += below.x + below.y + below.z + below.w;
            }
            for (; i < p.topK; ++i) k += uint(chosen[i] < int(e));
            uint slot = t * worklist_slots(p) + k;
            slotList[at] = int(slot);
            slotRow[slot] = int(at);
        }
    }
}
