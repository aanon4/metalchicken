#include "../include/block_draft.h"

// The start of a draft model's pass that was sent behind a step before anyone knew which of the step's
// guesses are right: as StepRunner does, those are counted that the sampled tokens repeat; the block starts
// with the token after them. Its ids, its positions, and the tables of where its rows lie in the caches
// (written by the host for a block at the cache's first row). Grid: blocks.
kernel void draft_follow(device const DraftFollow *follow   [[buffer(0)]],
                         device const int *checked          [[buffer(1)]],   // the step's input ids
                         device int *ids                    [[buffer(2)]],
                         device int *positions              [[buffer(3)]],
                         device QSASequence *sequences      [[buffer(4)]],   // [layers, blocks, p.sequences]
                         device ScatterTarget *targets      [[buffer(5)]],   // [layers, keys and values, blocks]
                         constant DraftFollowParams &p      [[buffer(6)]],
                         uint b [[thread_position_in_grid]])
{
    if (b >= p.blocks) return;
    DraftFollow f = follow[b];
    device const int *sampled = (device const int *)f.generated;
    uint kept = 0;
    if (f.verify != 0) while (kept + 1 < f.tokens && sampled[kept] == checked[f.row + kept + 1]) ++kept;
    uint at = f.start + (f.verify != 0 ? kept + 1 : f.tokens), rows = at - f.base;
    for (uint j = 0; j < p.block; ++j) {
        ids[b * p.block + j] = j == 0 ? sampled[kept] : int(p.mask);
        positions[b * p.block + j] = int(at + j);
    }
    for (uint l = 0; l < p.layers; ++l) {
        for (uint i = 0; i < p.sequences; ++i) sequences[(l * p.blocks + b) * p.sequences + i].startPos += rows;
        for (uint i = 0; i < 2; ++i) targets[(2 * l + i) * p.blocks + b].dst += ulong(rows) * p.rowBytes;
    }
}
