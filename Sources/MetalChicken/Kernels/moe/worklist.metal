#include "../include/common.h"

// Batched routed experts (moe/experts_mm.metal, experts_thin, experts_tensor,
// experts_direct): lists every expert's slots, cuts them into tiles and writes
// the tile kernels' indirect dispatch sizes. Until 2026-12-29 one threadgroup,
// so one GPU core, did it all: 380 us per layer for Qwen4's 512 tokens.

constant uint kWorklistMaxExperts = 1024;

struct WorklistParams {
    uint slots;      // tokens * topK
    uint experts;
    uint gateUpTilesX;   // ceil(inter / outputs per tile)
    uint downTilesX;     // ceil(hidden / outputs per tile)
    uint tileRows;       // kEMMRows, or kETRows for thin tiles
};

// Expert e's slots, in order, after those of the experts below it, whose
// number it counts itself: experts do not wait for each other. One simdgroup
// per expert; ranges[e] = (start in slotList, slots).
kernel void moe_worklist_slots(device const int *indices  [[buffer(0)]],
                               device int *slotList       [[buffer(1)]],
                               device uint2 *ranges       [[buffer(2)]],
                               constant WorklistParams &p [[buffer(3)]],
                               uint e     [[threadgroup_position_in_grid]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint below = 0, count = 0;
    for (uint s = lane; s < p.slots; s += 32) {
        uint i = uint(indices[s]);
        below += i < e;
        count += i == e;
    }
    uint start = simd_sum(below), total = simd_sum(count);
    if (lane == 0) ranges[e] = uint2(start, total);
    if (total == 0) return;
    uint at = start;
    for (uint base = 0; base < p.slots; base += 32) {
        uint s = base + lane;
        uint mine = s < p.slots && uint(indices[s]) == e;
        uint before = simd_prefix_exclusive_sum(mine);
        if (mine) slotList[at + before] = int(s);
        at += simd_sum(mine);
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
