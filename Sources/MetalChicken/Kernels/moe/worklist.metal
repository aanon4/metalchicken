#include "../include/common.h"

// Batched routed experts (moe/experts_mm.metal, moe/experts_thin.metal):
// lists every expert's slots and cuts them into tiles, then writes the
// tile kernels' indirect dispatch sizes.

constant uint kWorklistMaxExperts = 1024;

struct WorklistParams {
    uint slots;      // tokens * topK
    uint experts;
    uint gateUpTilesX;   // ceil(inter / outputs per tile)
    uint downTilesX;     // ceil(hidden / outputs per tile)
    uint tileRows;       // kEMMRows, or kETRows for thin tiles
};

// One threadgroup. Writes slotList[slots], tiles[] as uint4 (expert, start
// in slotList, rows, 0), and args[0..2] / args[3..5] as indirect dispatch
// sizes (tiles x, tile count, 1) for gate_up and down.
kernel void moe_worklist(device const int *indices        [[buffer(0)]],
                         device int *slotList             [[buffer(1)]],
                         device uint4 *tiles              [[buffer(2)]],
                         device uint *args                [[buffer(3)]],
                         constant WorklistParams &p       [[buffer(4)]],
                         uint tid   [[thread_index_in_threadgroup]],
                         uint nthr  [[threads_per_threadgroup]])
{
    threadgroup uint count[kWorklistMaxExperts], start[kWorklistMaxExperts], tileStart[kWorklistMaxExperts];
    for (uint e = tid; e < p.experts; e += nthr) {
        uint c = 0;
        for (uint s = 0; s < p.slots; ++s) c += uint(indices[s]) == e;
        count[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint off = 0, toff = 0;
        for (uint e = 0; e < p.experts; ++e) {
            start[e] = off;
            tileStart[e] = toff;
            off += count[e];
            toff += (count[e] + p.tileRows - 1) / p.tileRows;
        }
        args[0] = p.gateUpTilesX; args[1] = toff; args[2] = 1;
        args[3] = p.downTilesX;   args[4] = toff; args[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.experts; e += nthr) {
        uint o = start[e];
        for (uint s = 0; s < p.slots; ++s)
            if (uint(indices[s]) == e) slotList[o++] = int(s);
        for (uint r = 0, j = 0; r < count[e]; r += p.tileRows, ++j)
            tiles[tileStart[e] + j] = uint4(e, start[e] + r, min(p.tileRows, count[e] - r), 0);
    }
}
