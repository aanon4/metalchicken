#include "../include/common.h"
#include "../include/whole.h"
#include "../include/indexer.h"

// qsa_scores for prefill chunks, on simdgroup matrices: a tile of 32 tokens x
// 32 groups per simdgroup, one head after another. qsa_scores takes one
// simdgroup per (token, group): 5.6 ms per layer for 512 tokens of Qwen4 at
// 32k tokens of context (M5 Max).
//
// scores[t, g] = scale * sum_h relu(q[t, h] . key[g]) for complete groups
// (g < (pos + 1) / ratio), else -inf. Requires dim % 8 == 0, at least 8 tokens
// and 32 groups. A score's bits do not depend on its place in a tile.
// Threadgroups: (ceil(groups / 32), ceil(tokens / 32)) x 32 threads.
kernel void qsa_scores_mm(device const float *q      [[buffer(0)]],
                          device const float *keys   [[buffer(1)]],
                          device float *scores       [[buffer(2)]],
                          constant ScoreParams &p    [[buffer(3)]],
                          uint2 tg  [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]])
{
    const uint rows = 8 * kWholeRows, cols = 8 * kWholeCols;
    uint r0 = tg.y * rows, g0 = min(tg.x * cols, p.groups - cols);
    WholeAcc acc, total;
    whole_clear(total);
    for (uint h = 0; h < p.heads; ++h) {
        whole_clear(acc);
        whole_scores(acc, q + h * p.dim, p.heads * p.dim, r0, p.tokens, keys + ulong(g0) * p.dim, p.dim, p.dim);
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j)
#pragma clang loop unroll(full)
                for (uint e = 0; e < 2; ++e) total[i][j].thread_elements()[e] += max(acc[i][j].thread_elements()[e], 0.0f);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j)
#pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) total[i][j].thread_elements()[e] *= p.scale;
    whole_store(total, scores, p.groups, r0, p.tokens, g0, p.groups);
    // The groups a token cannot see yet. Tiles that share rows or columns each
    // write the score first and this last, so for all rows they store, those
    // of the tile before too: left out there, some scores came through at 1025
    // tokens from 8000, but only when the last tile ended last (no test can
    // rely on it).
    simdgroup_barrier(mem_flags::mem_device);
    uint end = min(r0 + rows, p.tokens);
    for (uint t = min(r0, p.tokens - 8); t < end; ++t) {
        uint first = max((p.startPos + t + 1) / p.ratio, g0), g = first + lane;
        if (g < g0 + cols) scores[ulong(t) * p.groups + g] = -INFINITY;
    }
}
