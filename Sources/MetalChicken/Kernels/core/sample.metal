#include "../include/sample.h"

// ---- greedy sampler -----------------------------------------------------------

struct ArgmaxParams {
    uint vocab;
    uint outIndex;   // where to record the token in `generated`
    uint masked;     // 1: `mask` holds the allowed ids
};

// Logit i, or NaN where `mask` (one bit per id; null: none) leaves id i
// out: the samplers skip NaNs, so a masked id is never chosen, and rows
// without a mask read exactly what they read before.
static inline float masked_logit(device const float *l, device const uint *mask, uint i) {
    float v = l[i];
    return (mask == nullptr || ((mask[i >> 5] >> (i & 31u)) & 1u)) ? v : NAN;
}

// Deterministic argmax over one logits row (lowest index wins ties). Writes
// the token to nextId[0] (the next step's input) and generated[outIndex].
// One threadgroup whose size is a multiple of 32 (at most 1024); the result
// does not depend on the size. Ids `mask` leaves out (if p.masked) are
// never chosen.
kernel void argmax_sample(device const float *logits   [[buffer(0)]],
                          device int *nextId           [[buffer(1)]],
                          device int *generated        [[buffer(2)]],
                          constant ArgmaxParams &p     [[buffer(3)]],
                          device const uint *maskBuf   [[buffer(4)]],
                          uint tid      [[thread_index_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]],
                          uint lane     [[thread_index_in_simdgroup]],
                          uint sg       [[simdgroup_index_in_threadgroup]],
                          uint nsg      [[simdgroups_per_threadgroup]])
{
    float bv = NAN;
    uint bi = 0xffffffffu;
    device const uint *mask = p.masked ? maskBuf : nullptr;
    for (uint i = tid; i < p.vocab; i += nthreads) {
        float v = masked_logit(logits, mask, i);
        if (better_skip_nan(v, i, bv, bi)) { bv = v; bi = i; }
    }
    // Reduce within the simdgroup, then across simdgroups, in fixed order.
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint oi = simd_shuffle_down(bi, off);
        if (lane + off < 32 && better_skip_nan(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    threadgroup float tv[kMaxSimdgroups];
    threadgroup uint ti[kMaxSimdgroups];
    if (lane == 0) { tv[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = tv[0];
        uint idx = ti[0];
        for (uint s = 1; s < nsg; ++s)
            if (better_skip_nan(tv[s], ti[s], v, idx)) { v = tv[s]; idx = ti[s]; }
        int tok = (idx == 0xffffffffu) ? 0 : int(idx);   // all NaN: token 0
        nextId[0] = tok;
        generated[p.outIndex] = tok;
    }
}

// ---- temperature / top-k / top-p sampler ------------------------------------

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

// The largest threshold t (a key) whose logits among the kept ones (key
// >= floor) with key >= t weigh at least `target` (times their total, if
// targetIsShare), found 4 bits per pass: each pass sums every kept
// logit's weight (1 to count, else its probability mass) into its bucket
// of the 16 candidates, then takes the largest candidate whose suffix sum
// reaches the target.
template <bool Mass>
static uint sample_threshold(device const float *logits, device const uint *mask, uint vocab, float m, float invT, uint floor,
                             float target, bool targetIsShare, threadgroup float *tb,
                             threadgroup uint *tt, uint tid, uint nthreads, uint lane) {
    uint t = 0;
    for (int shift = 28; shift >= 0; shift -= 4) {
        for (uint base = 0; base < kSampleLanes; base += nthreads) {
            uint vlane = base + tid;
            float acc[16];
            for (uint c = 0; c < 16; ++c) acc[c] = 0.0f;
            for (uint i = vlane; i < vocab; i += kSampleLanes) {
                float v = masked_logit(logits, mask, i);
                if (isnan(v)) continue;
                uint key = sample_key(v);
                if (key < floor) continue;
                int b = sample_bucket(key, t, uint(shift));
                if (b < 0) continue;
                float w = Mass ? exp((v - m) * invT) : 1.0f;
                for (int c = 0; c < 16; ++c) if (c == b) acc[c] += w;
            }
            for (uint c = 0; c < 16; ++c) {
                float x = acc[c];
                for (ushort off = 16; off > 0; off >>= 1) {
                    float o = simd_shuffle_down(x, off);
                    if (lane + off < 32) x += o;
                }
                if (lane == 0) tb[(vlane / 32) * 16 + c] = x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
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
            tt[0] = t | (best << uint(shift));
            tt[1] = as_type<uint>(target);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t = tt[0];
        target = as_type<float>(tt[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return t;
}

// Samples rows as transformers' warpers do (temperature, then top-k, then
// top-p; ties at a cut-off are kept), one threadgroup per row, by the Gumbel-max trick: the token is the argmax over kept
// logits of (logit - max) / T + G, with G = -log(-log(u)) and u from a
// counter-based hash of (seed, position, token id). The cut-offs are
// logit thresholds (the largest key keeping at least k tokens / at least
// topP of the top-k set's mass), so nothing is sorted. A row's token
// depends only on its logits and parameters, not on other rows. Writes it
// to the row's nextId[0] and generated[outIndex]; all-NaN rows give 0.
// Ids the row's mask leaves out count as NaN logits (before temperature
// and the cut-offs, as vLLM's structured output).
kernel void sample_tokens(device const float *logits    [[buffer(0)]],
                          constant SampleRow *rows      [[buffer(1)]],
                          constant uint &vocab          [[buffer(2)]],
                          constant uint &stride         [[buffer(3)]],
                          uint row      [[threadgroup_position_in_grid]],
                          uint tid      [[thread_index_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]],
                          uint lane     [[thread_index_in_simdgroup]],
                          uint sg       [[simdgroup_index_in_threadgroup]],
                          uint nsg      [[simdgroups_per_threadgroup]])
{
    threadgroup float tb[kSampleLaneGroups * 16];
    threadgroup uint tt[2];
    threadgroup float tm[kMaxSimdgroups];
    threadgroup uint ti[kMaxSimdgroups];
    const SampleRow r = rows[row];
    device const float *l = logits + ulong(r.logitsRow) * stride;
    device const uint *mask = (device const uint *)r.mask;

    // Largest logit (order-independent).
    float m = -INFINITY;
    for (uint i = tid; i < vocab; i += nthreads) {
        float v = masked_logit(l, mask, i);
        if (!isnan(v)) m = max(m, v);
    }
    m = simd_max(m);
    if (lane == 0) tm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = tm[0];
    for (uint s = 1; s < nsg; ++s) m = max(m, tm[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint th = 0;
    if (r.topK > 0 && r.topK < vocab)
        th = sample_threshold<false>(l, mask, vocab, m, r.invTemperature, 0, float(r.topK), false, tb, tt, tid, nthreads, lane);
    if (r.topP < 1.0f)
        th = max(th, sample_threshold<true>(l, mask, vocab, m, r.invTemperature, th, r.topP, true, tb, tt, tid, nthreads, lane));

    // Gumbel-max draw over the kept tokens.
    ulong rowKey = sample_mix(sample_mix((ulong(r.seedHi) << 32) | ulong(r.seedLo)) ^ ulong(r.position));
    float bv = NAN;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < vocab; i += nthreads) {
        float v = masked_logit(l, mask, i);
        if (isnan(v) || sample_key(v) < th) continue;
        ulong h = sample_mix(rowKey ^ ulong(i));
        float u = (float(uint(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
        float score = (v - m) * r.invTemperature - log(-log(u));
        if (better_skip_nan(score, i, bv, bi)) { bv = score; bi = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint oi = simd_shuffle_down(bi, off);
        if (lane + off < 32 && better_skip_nan(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { tm[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = tm[0];
        uint idx = ti[0];
        for (uint s = 1; s < nsg; ++s)
            if (better_skip_nan(tm[s], ti[s], v, idx)) { v = tm[s]; idx = ti[s]; }
        int tok = (idx == 0xffffffffu) ? 0 : int(idx);
        ((device int *)r.nextId)[0] = tok;
        ((device int *)r.generated)[r.outIndex] = tok;
    }
}

// ---- log-probabilities -------------------------------------------------------
