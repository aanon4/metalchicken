// The indexer's group scores (attention/indexer, attention/indexer_matrix).
struct ScoreParams {
    uint tokens;
    uint heads;       // indexer query heads
    uint dim;
    uint ratio;
    uint groups;      // groups scored per token (row width of scores)
    uint startPos;    // position of token 0
    float scale;      // dim^-0.5
};

// The selection of groups (attention/indexer, attention/indexer_step).
struct SelectParams {
    uint tokens;
    uint groups;
    uint budgetGroups;
    uint startPos;
    uint ratio;
};

// Scores and choice of a prompt chunk in 16 bits (attention/indexer_chunk).
struct ChunkScoreParams {
    uint tokens;
    uint heads;
    uint groups;      // complete at the chunk's end
    uint stride;      // groups rounded up to 32: row width of the scores, 32 times that of the bits
    uint budgetGroups;
    uint startPos;
    uint ratio;
    float scale;      // any power of two gives the same choice; so that scores fit a half
};

constant uint kSelectSimdgroups = 32;   // at most (Ops.selectSimdgroups)

// Larger for larger scores (-0 as 0).
static inline uint4 select_keys(device const float *row, uint i) {
    uint4 b = as_type<uint4>(float4(row[i], row[i + 1], row[i + 2], row[i + 3]));
    b = select(b, uint4(0), b == 0x80000000u);
    return select(b | 0x80000000u, ~b, b >= 0x80000000u);
}

// The key (select_keys) of the rank-th largest of a token's scores, found 4 bits
// at a time from the top: counts of the 16 next digits among the scores that
// share the bits found so far. `rank` becomes how many of the scores equal to it
// are taken. This simdgroup's scores are lo ..< hi, loads start at `last` at most.
static inline uint select_cutoff(device const float *row, uint lo, uint hi, uint last, thread uint &rank,
                                 threadgroup uint4 (&part)[kSelectSimdgroups][4], uint lane, uint sg, uint sgs)
{
    uint found = 0;
    for (int shift = 28; shift >= 0; shift -= 4) {
        uint4 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (uint i = lo + 4 * lane; i < hi; i += 128) {
            uint at = min(i, last);
            uint4 g = at + uint4(0, 1, 2, 3), k = select_keys(row, at);
            bool4 in = g >= i && g < hi;
            if (shift < 28) in = in && (k >> (shift + 4)) == found;
            uint4 d = select(uint4(16), (k >> shift) & 15, in);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                c0 += uint4(d[j] == uint4(0, 1, 2, 3));
                c1 += uint4(d[j] == uint4(4, 5, 6, 7));
                c2 += uint4(d[j] == uint4(8, 9, 10, 11));
                c3 += uint4(d[j] == uint4(12, 13, 14, 15));
            }
        }
        c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3);
        if (sgs > 1) {
            if (lane == 0) { part[sg][0] = c0; part[sg][1] = c1; part[sg][2] = c2; part[sg][3] = c3; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool any = lane < sgs;
            c0 = simd_sum(any ? part[lane][0] : uint4(0)); c1 = simd_sum(any ? part[lane][1] : uint4(0));
            c2 = simd_sum(any ? part[lane][2] : uint4(0)); c3 = simd_sum(any ? part[lane][3] : uint4(0));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint c[16] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w};
        uint d = 15;
        while (d > 0 && rank > c[d]) { rank -= c[d]; --d; }
        found = (found << 4) | d;
    }
    return found;
}
