#include "../include/attend_tensor.h"
#include "../include/indexer.h"

// The indexer's scores and choice for prompt chunks on the matrix units
// (Engine/ChunkIndexer.swift), for attention/attend_tensor and attend_int8:
// queries and keys rounded to halves (numerics.tensorHalves 1), scores kept as
// halves, the choice as a bit per group. What they pick differs from float32's
// in near-ties at the cut-off only. 2048 tokens at 16k of context, Qwen4, ms for
// all layers (M5 Max): scores 9.5 -> 1.9, the speed of the products alone, choice
// 5.7 -> 1.0.

// keys[g], rounded. Grid: groups x dim / 4 threads.
kernel void qsa_index_keys(device const float4 *keys [[buffer(0)]],
                           device half4 *rounded     [[buffer(1)]],
                           constant float &scale     [[buffer(2)]],
                           uint i [[thread_position_in_grid]])
{
    rounded[i] = half4(keys[i] * scale);
}

// scores[t, g] = scale * sum_h relu(q[t, h] . key[g]), whether token t has completed
// group g or not. One simdgroup per 16 tokens x 32 groups, one head after another,
// the operands read in place. At least 16 tokens; `stride` (the groups rounded up to
// 32) keys and columns must exist. A score's bits do not depend on its tile.
// Threadgroups: (stride / 32, ceil(tokens / 16)) x 32.
template <uint DIM>
kernel void qsa_index_scores(device half *q                  [[buffer(0)]],   // [tokens, heads, DIM]
                             device half *keys               [[buffer(1)]],   // [stride, DIM]
                             device half *scores             [[buffer(2)]],   // [tokens, stride]
                             constant ChunkScoreParams &p    [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]])
{
    constexpr ushort ROWS = 16, COLS = 32;
    typedef matmul2d<matmul2d_descriptor(ROWS, COLS, DIM, false, true, false, matmul2d_descriptor::mode::multiply),
                     execution_simdgroup> ScoreOp;
    uint t0 = min(tg.y * ROWS, p.tokens - ROWS), g0 = tg.x * COLS, step = p.heads * DIM;
    auto rows = [&](uint h) { return tensor(q + ulong(t0) * step + h * DIM, extents<int, DIM, ROWS>(), array<int, 2>{1, int(step)}); };
    auto key = tensor(keys + ulong(g0) * DIM, extents<int, DIM, COLS>(), array<int, 2>{1, int(DIM)});
    ScoreOp op;
    auto dots = op.template get_destination_cooperative_tensor<decltype(rows(0)), decltype(key), float>();
    float4 total[4] = {};
    #pragma clang loop unroll(disable)
    for (uint h = 0; h < p.heads; ++h) {
        auto x = rows(h);
        op.run(x, key, dots);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) total[e / 4][e % 4] += max(dots[e], 0.0f);
    }
    // Runs of four neighbouring groups (MetalContext.hasLaneLayout).
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 4; ++e) {
        auto at = dots.get_multidimensional_index(4 * e);
        *(device half4 *)(scores + ulong(t0 + at[1]) * p.stride + g0 + at[0]) = half4(total[e] * p.scale);
    }
}
#define INSTANTIATE_INDEX_SCORES(NAME, DIM)                                                             \
template [[host_name(NAME)]] kernel void qsa_index_scores<DIM>(                   \
    device half *, device half *, device half *, constant ChunkScoreParams &, uint2);
INSTANTIATE_INDEX_SCORES("qsa_index_scores_d32", 32)
INSTANTIATE_INDEX_SCORES("qsa_index_scores_d64", 64)
INSTANTIATE_INDEX_SCORES("qsa_index_scores_d128", 128)

constant constexpr uint kPickBits = 8, kPickBins = 1u << kPickBits;   // of a half's 15 bits first, then the rest

// bits[t], stride / 32 words: the budgetGroups (>= 1) best of the groups token t has
// completed, of equal scores the first; all of them while they fit. Two histograms,
// of the scores' upper bits and of the lower ones of those at the cut-off, then a look
// at each group. Scores are not negative. One threadgroup per token, at most 32
// simdgroups: counts only, so any number of them gives the same bits.
kernel void qsa_index_pick(device const ushort *scores     [[buffer(0)]],
                           device uint *bits               [[buffer(1)]],
                           constant ChunkScoreParams &p    [[buffer(2)]],
                           uint t     [[threadgroup_position_in_grid]],
                           uint lane  [[thread_index_in_simdgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint sgs   [[simdgroups_per_threadgroup]])
{
    threadgroup atomic_uint count[kPickBins];
    threadgroup uint part[kSelectSimdgroups], found[2];
    uint n = min((p.startPos + t + 1) / p.ratio, p.groups), words = p.stride / 32;
    uint per = (words + sgs - 1) / sgs, w0 = sg * per, w1 = min(w0 + per, words);
    device const ushort *row = scores + ulong(t) * p.stride;
    device uint *out = bits + ulong(t) * words;
    if (n <= p.budgetGroups) {
        for (uint w = w0 + lane; w < w1; w += 32) out[w] = 32 * w + 32 <= n ? ~0u : 32 * w < n ? (1u << (n - 32 * w)) - 1 : 0;
        return;
    }
    uint tid = 32 * sg + lane, threads = 32 * sgs, rank = p.budgetGroups, top = 0, cut = 0;
    for (ushort pass = 0; pass < 2; ++pass) {
        uint shift = pass == 0 ? 15 - kPickBits : 0, bins = pass == 0 ? kPickBins : 1u << (15 - kPickBits);
        for (uint i = tid; i < bins; i += threads) atomic_store_explicit(&count[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 4 * tid; i < n; i += 4 * threads) {
            ushort4 v = *(device const ushort4 *)(row + i) & 0x7fff;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j)
                if (i + j < n && (pass == 0 || (v[j] >> (15 - kPickBits)) == top))
                    atomic_fetch_add_explicit(&count[(v[j] >> shift) & (bins - 1)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The bin that holds the rank-th score, from the top: each simdgroup a run of 32s.
        uint run = (bins / 32 + sgs - 1) / sgs * 32, b0 = sg * run, b1 = min(b0 + run, bins), mine = 0;
        for (uint i = b0; i < b1; i += 32) mine += simd_sum(atomic_load_explicit(&count[bins - 1 - i - lane], memory_order_relaxed));
        if (lane == 0) part[sg] = mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above = simd_sum(lane < sg ? part[lane] : 0);
        for (uint i = b0; i < b1 && above < rank; i += 32) {
            uint c = atomic_load_explicit(&count[bins - 1 - i - lane], memory_order_relaxed), to = above + simd_prefix_inclusive_sum(c);
            if (to >= rank && to - c < rank) { found[0] = bins - 1 - i - lane; found[1] = rank - (to - c); }
            above += simd_sum(c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass == 0) top = found[0]; else cut = top << (15 - kPickBits) | found[0];
        rank = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // All above the cut-off, and the first `rank` of those equal to it.
    uint ties = 0;
    for (uint w = w0; w < w1; ++w) {
        uint g = 32 * w + lane, v = g < n ? row[g] & 0x7fff : 0;
        ties += simd_sum(uint(g < n && v == cut));
        uint word = uint(ulong(simd_ballot(g < n && v > cut)));
        if (lane == 0) out[w] = word;
    }
    if (lane == 0) part[sg] = ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = simd_sum(lane < sg ? part[lane] : 0);
    if (ties == 0 || before >= rank) return;
    for (uint w = w0; w < w1; ++w) {
        uint g = 32 * w + lane, tie = g < n && (row[g] & 0x7fff) == cut ? 1 : 0;
        uint word = uint(ulong(simd_ballot(tie != 0 && before + simd_prefix_exclusive_sum(tie) < rank)));
        if (lane == 0) out[w] |= word;
        before += simd_sum(tie);
    }
}

// qsa_tile_blocks (attention/attend_tensor) from these bits; p.groups: the words per token.
// Grid: tiles x 32.
kernel void qsa_tile_blocks_bits(device const uint *bits     [[buffer(0)]],
                                 device uint *lists          [[buffer(1)]],
                                 constant AttendParams &p    [[buffer(2)]],
                                 uint tile  [[threadgroup_position_in_grid]],
                                 uint lane  [[thread_index_in_simdgroup]])
{
    uint t0 = tile * p.tileTokens, t1 = min(t0 + p.tileTokens, p.tokens), blocks = (p.startPos + t1 - 1) / kAttendBlock + 1, n = 0;
    device uint *list = lists + ulong(tile) * p.listStride;
    for (uint w = 0; 32 * w < blocks; ++w) {
        uint b = 32 * w + lane, mask = 0;
        for (uint t = t0; t < t1; ++t) {
            uint pos = p.startPos + t;
            bool seen = b < (pos + 1) / kAttendBlock ? (bits[t * p.groups + w] >> lane) & 1 : b * kAttendBlock <= pos;
            mask |= uint(seen) << (t - t0);
        }
        uint any = mask != 0 ? 1 : 0, at = 1 + n + simd_prefix_exclusive_sum(any);
        if (any) list[at] = b << 8 | mask;
        n += simd_sum(any);
    }
    if (lane == 0) list[0] = n;
}
