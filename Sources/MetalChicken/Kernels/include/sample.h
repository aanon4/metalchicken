#include "core.h"
#include "select.h"

// Shared by the samplers (core/sample.metal) and token_logprobs
// (core/logprobs.metal).

constant uint kMaxSimdgroups = 32;

// The float sums run over 1024 fixed lanes (lane j: indices j, j + 1024,
// ... in order; then a shuffle tree per 32 lanes, then those 32 sums in
// order), covered by however many threads the threadgroup has (a power of
// two from 32), so a row's token never depends on the threadgroup size.
constant uint kSampleLanes = 1024;
constant uint kSampleLaneGroups = kSampleLanes / 32;

// Logit i, or NaN where `mask` (one bit per id; null: none) leaves id i
// out: the samplers skip NaNs, so a masked id is never chosen, and rows
// without a mask read exactly what they read before.
static inline float masked_logit(device const float *l, device const uint *mask, uint i) {
    float v = l[i];
    return (mask == nullptr || ((mask[i >> 5] >> (i & 31u)) & 1u)) ? v : NAN;
}

// One row to sample: where its logits are, where its token goes, and how.
struct SampleRow {
    ulong nextId;      // device int *: the next step's input
    ulong generated;   // device int *: the session's generated tokens
    ulong mask;        // device const uint *: allowed ids, one bit each (0: all)
    uint logitsRow;
    uint outIndex;
    float invTemperature;
    uint topK;         // 0: off
    float topP;        // 1: off
    uint seedLo, seedHi;
    uint position;     // the sampled token's position in its sequence
};

// SplitMix64's finalizer (with its increment): the counter-based generator.
static inline ulong sample_mix(ulong z) {
    z += 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

// Order-preserving key of a non-NaN float (-0 counts as +0).
static inline uint sample_key(float v) {
    uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Bucket of `key` for the 16 candidates t | (c << shift), c = 0..15 (t's
// bits at and below shift + 3 are zero): key >= candidate c exactly when
// bucket >= c; -1 when key < t.
static inline int sample_bucket(uint key, uint t, uint shift) {
    ulong hi = ulong(key) >> (shift + 4), thi = ulong(t) >> (shift + 4);
    if (hi != thi) return hi > thi ? 15 : -1;
    return int((key >> shift) & 15u);
}

// Token `i`'s Gumbel-max score at temperature 1 / invT: its logit (less the
// largest, m) plus noise from (rowKey, i).
static inline ulong sample_row_key(uint seedLo, uint seedHi, uint position) {
    return sample_mix(sample_mix((ulong(seedHi) << 32) | ulong(seedLo)) ^ ulong(position));
}
static inline float sample_score(float v, float m, float invT, ulong rowKey, uint i) {
    ulong h = sample_mix(rowKey ^ ulong(i));
    float u = (float(uint(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    return (v - m) * invT - log(-log(u));
}

// One step of sample_threshold: from the 16 buckets' sums of every lane
// group (tb), the next threshold (t with 4 more bits) and target.
template <typename P>
static inline void sample_advance(P tb, uint shift, bool targetIsShare, thread uint &t, thread float &target) {
    float sums[16];
    float suffix = 0.0f;
    for (int c = 15; c >= 0; --c) {
        float x = 0.0f;
        for (uint g = 0; g < kSampleLaneGroups; ++g) x += tb[g * 16 + uint(c)];
        suffix += x;          // weight with key >= candidate c
        sums[c] = suffix;
    }
    if (shift == 28 && targetIsShare) target *= sums[0];
    uint best = 0;
    for (uint c = 15; c >= 1; --c) if (sums[c] >= target) { best = c; break; }
    t |= best << shift;
}

// Adds each bucket's sums up over the simdgroup, in a fixed order: lane 0
// gets the lane group's.
static inline void sample_bucket_tree(thread float *acc, uint lane) {
    for (uint c = 0; c < 16; ++c) {
        float x = acc[c];
        for (ushort off = 16; off > 0; off >>= 1) {
            float o = simd_shuffle_down(x, off);
            if (lane + off < 32) x += o;
        }
        acc[c] = x;
    }
}
