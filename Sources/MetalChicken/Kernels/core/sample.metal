#include "../include/sample.h"

// ---- greedy sampler -----------------------------------------------------------

struct ArgmaxParams {
    uint vocab;
    uint outIndex;   // where to record the token in `generated`
    uint masked;     // 1: `mask` holds the allowed ids
};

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

// One lane's 16 bucket sums over indices vlane, vlane + kSampleLanes, ...
// (each kept logit's weight: 1, or with Mass its probability mass), added
// up over the simdgroup: lane 0 gets the lane group's sums.
template <bool Mass>
static inline void sample_buckets(device const float *logits, device const uint *mask, uint vocab, float m, float invT,
                                  uint floor, uint t, uint shift, uint vlane, uint lane, thread float *acc) {
    for (uint c = 0; c < 16; ++c) acc[c] = 0.0f;
    for (uint i = vlane; i < vocab; i += kSampleLanes) {
        float v = masked_logit(logits, mask, i);
        if (isnan(v)) continue;
        uint key = sample_key(v);
        if (key < floor) continue;
        int b = sample_bucket(key, t, shift);
        if (b < 0) continue;
        float w = Mass ? exp((v - m) * invT) : 1.0f;
        for (int c = 0; c < 16; ++c) if (c == b) acc[c] += w;
    }
    sample_bucket_tree(acc, lane);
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
            sample_buckets<Mass>(logits, mask, vocab, m, invT, floor, t, uint(shift), vlane, lane, acc);
            if (lane == 0) for (uint c = 0; c < 16; ++c) tb[(vlane / 32) * 16 + c] = acc[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint nt = t;
            sample_advance(tb, uint(shift), targetIsShare, nt, target);
            tt[0] = nt;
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
    ulong rowKey = sample_row_key(r.seedLo, r.seedHi, r.position);
    float bv = NAN;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < vocab; i += nthreads) {
        float v = masked_logit(l, mask, i);
        if (isnan(v) || sample_key(v) < th) continue;
        float score = sample_score(v, m, r.invTemperature, rowKey, i);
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
