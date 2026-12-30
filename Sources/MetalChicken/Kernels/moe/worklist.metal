#include "../include/common.h"

// Batched routed experts (moe/experts_mm.metal, experts_thin, experts_tensor,
// experts_direct): lists every expert's slots, cuts them into tiles and writes
// the tile kernels' indirect dispatch sizes. Until 2026-12-29 one threadgroup,
// so one GPU core, did it all: 380 us per layer for Qwen4's 512 tokens.

constant uint kWorklistMaxExperts = 1024;

struct WorklistParams {
    uint slots;      // tokens * topK, those in `indices`
    uint experts;
    uint gateUpTilesX;   // ceil(inter / outputs per tile)
    uint downTilesX;     // ceil(hidden / outputs per tile)
    uint tileRows;       // kEMMRows, or kETRows for thin tiles
    uint topK;           // 0, or: the last expert takes every token (below)
};

// Expert e's slots, in order, after those of the experts below it, whose
// number it counts itself: experts do not wait for each other. One simdgroup
// per expert, 4 slots per lane at a time (one: 4 times slower); ranges[e] =
// (start in slotList, slots), and slotRow[s] = where slot s is in slotList.
// With p.topK the last of the experts is not in `indices`: each token has one
// more slot for it, so slot k of token t is t * (topK + 1) + k.
kernel void moe_worklist_slots(device const int *indices  [[buffer(0)]],
                               device int *slotList       [[buffer(1)]],
                               device uint2 *ranges       [[buffer(2)]],
                               constant WorklistParams &p [[buffer(3)]],
                               device int *slotRow        [[buffer(4)]],
                               uint e     [[threadgroup_position_in_grid]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    if (p.topK != 0 && e + 1 == p.experts) {
        uint tokens = p.slots / p.topK;
        if (lane == 0) ranges[e] = uint2(p.slots, tokens);
        for (uint t = lane; t < tokens; t += 32) {
            uint slot = t * (p.topK + 1) + p.topK;
            slotList[p.slots + t] = int(slot);
            slotRow[slot] = int(p.slots + t);
        }
        return;
    }
    constexpr uint kWide = 2;                       // loads ahead
    uint quads = (p.slots + 3) / 4;
    // Slots 4 q .. 4 q + 3's experts; past the end none (~0).
    auto quad = [&](uint q) {
        if (q >= quads) return uint4(~0u);
        uint4 at = 4 * q + uint4(0, 1, 2, 3), v;
        if (at.w < p.slots) return uint4(*(device const packed_uint4 *)(indices + 4 * q));
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) v[i] = at[i] < p.slots ? uint(indices[at[i]]) : ~0u;
        return v;
    };
    uint4 below = 0, count = 0;
    for (uint q = lane; q < quads; q += 32 * kWide) {
        #pragma clang loop unroll(full)
        for (uint z = 0; z < kWide; ++z) {
            uint4 v = quad(q + 32 * z);
            below += uint4(v < e);
            count += uint4(v == e);
        }
    }
    uint2 total = simd_sum(uint2(below.x + below.y + below.z + below.w, count.x + count.y + count.z + count.w));
    if (lane == 0) ranges[e] = total;
    if (total.y == 0) return;
    uint start = total.x;
    for (uint base = 0; base < quads; base += 32) {
        uint q = base + lane;
        bool4 mine = quad(q) == e;
        uint n = uint(mine.x) + uint(mine.y) + uint(mine.z) + uint(mine.w);
        uint at = start + simd_prefix_exclusive_sum(n);
        for (ushort i = 0; n > 0 && i < 4; ++i) {
            if (!mine[i]) continue;
            uint slot = 4 * q + i;
            if (p.topK != 0) slot += slot / p.topK;
            slotList[at] = int(slot);
            slotRow[slot] = int(at++);
        }
        start += simd_sum(n);
    }
}

// One threadgroup: tiles[] as uint4 (expert, start in slotList, rows, 0) in
// expert order, and args[0..2] / args[3..5] as indirect dispatch sizes
// (tiles x, tile count, 1) for gate_up and down.
kernel void moe_worklist_tiles(device const uint2 *ranges       [[buffer(0)]],
                               device uint4 *tiles              [[buffer(1)]],
                               device uint *args                [[buffer(2)]],
                               constant WorklistParams &p       [[buffer(3)]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint nthr  [[threads_per_threadgroup]])
{
    threadgroup uint tileStart[kWorklistMaxExperts];
    for (uint e = tid; e < p.experts; e += nthr) tileStart[e] = (ranges[e].y + p.tileRows - 1) / p.tileRows;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint off = 0;
        for (uint e = 0; e < p.experts; ++e) {
            uint n = tileStart[e];
            tileStart[e] = off;
            off += n;
        }
        args[0] = p.gateUpTilesX; args[1] = off; args[2] = 1;
        args[3] = p.downTilesX;   args[4] = off; args[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.experts; e += nthr) {
        uint2 range = ranges[e];
        for (uint r = 0, j = tileStart[e]; r < range.y; r += p.tileRows, ++j)
            tiles[j] = uint4(e, range.x + r, min(p.tileRows, range.y - r), 0);
    }
}
