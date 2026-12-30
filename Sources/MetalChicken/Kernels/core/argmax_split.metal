#include "../include/sample.h"

// ---- argmax_sample over many GPU cores -------------------------------------------
//
// argmax_sample (core/sample.metal) runs a row in one threadgroup, so on one
// GPU core, and a launch per row: checking 32 tokens of a 248k vocabulary took
// 32 scans one after another. Here every row of a step is in one launch, each cut
// into 32 runs of ids, a threadgroup each; a second launch picks among them. The
// largest logit with the lowest id does not depend on the order of the scan, so
// the token is argmax_sample's. Used where `performance.sampleSplitFrom` says so.

constant uint kArgmaxParts = 32;

struct ArgmaxRow {
    ulong nextId;      // device int *: the next step's input
    ulong generated;   // device int *: the session's generated tokens
    ulong mask;        // device const uint *: allowed ids, one bit each (0: all)
    uint logitsRow;
    uint outIndex;
};

struct ArgmaxSplitParams { uint vocab, stride, part; };   // part: ids per run, a multiple of 32

// A run's largest logit and its lowest id (~0: nothing but NaNs or ids left out).
struct ArgmaxBest { float value; uint id; };

// Of the lanes' bests, the largest value with the lowest id.
static inline ArgmaxBest argmax_lanes(float v, uint id) {
    float m = simd_max(v);
    return {m, simd_min(v == m ? id : ~0u)};
}

// Threadgroups: (kArgmaxParts, rows) x 32. A lane walks its run in steps of 128 ids, 4 at a time.
kernel void argmax_split_scan(device const float *logits       [[buffer(0)]],
                              constant ArgmaxRow *rows         [[buffer(1)]],
                              constant ArgmaxSplitParams &p    [[buffer(2)]],
                              device ArgmaxBest *best          [[buffer(3)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    constant ArgmaxRow &r = rows[tg.y];
    device const float *l = logits + ulong(r.logitsRow) * p.stride;
    device const uint *mask = reinterpret_cast<device const uint *>(r.mask);
    float4 bv = -INFINITY;
    uint4 bi = ~0u;
    uint end = min((tg.x + 1) * p.part, p.vocab);
    for (uint i = tg.x * p.part + 4 * lane; i < end; i += 128) {
        float4 v = NAN;
        if (i + 4 <= p.vocab) v = *(device const packed_float4 *)(l + i);
        else for (uint c = 0; c < p.vocab - i; ++c) v[c] = l[i + c];
        if (mask != nullptr) v = select(float4(NAN), v, ((uint4(mask[i >> 5] >> (i & 31u)) >> uint4(0, 1, 2, 3)) & 1u) != 0u);
        // Ids go up, so an equal value never replaces one; -inf counts, a NaN never does.
        bool4 wins = v > bv || (v == bv && bi == ~0u);
        bv = select(bv, v, wins);
        bi = select(bi, i + uint4(0, 1, 2, 3), wins);
    }
    float v = bv[0];
    uint id = bi[0];
    for (uint c = 1; c < 4; ++c) if (better(bv[c], bi[c], v, id)) { v = bv[c]; id = bi[c]; }
    ArgmaxBest b = argmax_lanes(v, id);
    if (lane == 0) best[tg.y * kArgmaxParts + tg.x] = b;
}

// Threadgroups: rows x 32 (a lane per run).
kernel void argmax_split_pick(constant ArgmaxRow *rows         [[buffer(0)]],
                              device const ArgmaxBest *best    [[buffer(1)]],
                              uint row   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    ArgmaxBest b = best[row * kArgmaxParts + lane];
    b = argmax_lanes(b.value, b.id);
    if (lane != 0) return;
    constant ArgmaxRow &r = rows[row];
    int token = b.id == ~0u ? 0 : int(b.id);   // nothing to choose: token 0, as argmax_sample
    *reinterpret_cast<device int *>(r.nextId) = token;
    reinterpret_cast<device int *>(r.generated)[r.outIndex] = token;
}
