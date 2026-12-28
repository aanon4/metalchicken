#include "../include/sample.h"

// ---- logprobs ------------------------------------------------------------------

constant uint kMaxTopLogprobs = 20;
constant uint kLogprobWords = 1 + 2 * kMaxTopLogprobs;

// One row for `token_logprobs`: its logits row, the token chosen for it
// (already written by the sampler in this command buffer), how many
// alternatives to report, and its row of the results.
struct LogprobRow {
    ulong chosen;      // device const int *
    uint logitsRow;
    uint top;          // <= kMaxTopLogprobs
    uint out;
};

// Argmax of the non-NaN logits of `l` worse than (pv, pi) in the tie order
// (pi = 0xffffffff: no bound), returned to every thread (lowest index wins
// ties; 0xffffffff when there is none).
static void logprob_pick(device const float *l, uint vocab, float pv, uint pi, thread float &v, thread uint &idx,
                         threadgroup float *tv, threadgroup uint *ti,
                         uint tid, uint nthreads, uint lane, uint sg, uint nsg) {
    float bv = NAN;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < vocab; i += nthreads) {
        float x = l[i];
        if (pi != 0xffffffffu && !better(pv, pi, x, i)) continue;
        if (better_skip_nan(x, i, bv, bi)) { bv = x; bi = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint oi = simd_shuffle_down(bi, off);
        if (lane + off < 32 && better_skip_nan(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { tv[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = tv[0];
    idx = ti[0];
    for (uint s = 1; s < nsg; ++s)
        if (better_skip_nan(tv[s], ti[s], v, idx)) { v = tv[s]; idx = ti[s]; }
}

// Log-probabilities of the raw logits (log softmax, no temperature or
// filters): out[0] = the chosen token's, then `top` ids of the most likely
// tokens (larger logit first, ties to the lower id; -1 past the non-NaN
// ones) and their log-probabilities. The sum of exp(logit - max) runs over
// 1024 fixed lanes (lane j: indices j, j + 1024, ... in order; 32 groups of
// 32 lanes summed in order, then the groups in order), so nothing depends
// on the threadgroup size (a multiple of 32, at most 1024). Rows are
// `stride` logits apart; the first `vocab` of each count.
kernel void token_logprobs(device const float *logits   [[buffer(0)]],
                           constant LogprobRow *rows    [[buffer(1)]],
                           constant uint &vocab         [[buffer(2)]],
                           device uint *results         [[buffer(3)]],
                           constant uint &stride        [[buffer(4)]],
                           uint row      [[threadgroup_position_in_grid]],
                           uint tid      [[thread_index_in_threadgroup]],
                           uint nthreads [[threads_per_threadgroup]],
                           uint lane     [[thread_index_in_simdgroup]],
                           uint sg       [[simdgroup_index_in_threadgroup]],
                           uint nsg      [[simdgroups_per_threadgroup]])
{
    const LogprobRow r = rows[row];
    device const float *l = logits + ulong(r.logitsRow) * stride;
    device uint *out = results + ulong(r.out) * kLogprobWords;
    threadgroup float tv[kMaxSimdgroups];
    threadgroup uint ti[kMaxSimdgroups];
    threadgroup float lanes[kSampleLanes];
    threadgroup float shared[2];

    float m;
    uint mi;
    logprob_pick(l, vocab, 0.0f, 0xffffffffu, m, mi, tv, ti, tid, nthreads, lane, sg, nsg);
    // Sum of exp(logit - max) by fixed lanes.
    for (uint j = tid; j < kSampleLanes; j += nthreads) {
        float s = 0.0f;
        for (uint i = j; i < vocab; i += kSampleLanes) {
            float x = l[i];
            if (!isnan(x)) s += exp(x - m);
        }
        lanes[j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kSampleLaneGroups) {
        float s = 0.0f;
        for (uint j = 0; j < 32; ++j) s += lanes[tid * 32 + j];
        lanes[tid * 32] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint g = 0; g < kSampleLaneGroups; ++g) s += lanes[g * 32];
        shared[0] = m + log(s);   // log-sum-exp (NaN when every logit is NaN)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lse = shared[0];
    if (tid == 0) {
        int c = *((device const int *)r.chosen);
        out[0] = as_type<uint>(c >= 0 && uint(c) < vocab ? l[c] - lse : NAN);
    }
    float pv = 0.0f;
    uint pi = 0xffffffffu;
    for (uint k = 0; k < r.top; ++k) {
        float v;
        uint idx;
        logprob_pick(l, vocab, pv, pi, v, idx, tv, ti, tid, nthreads, lane, sg, nsg);
        if (tid == 0) {
            out[1 + k] = idx == 0xffffffffu ? 0xffffffffu : idx;
            out[1 + kMaxTopLogprobs + k] = as_type<uint>(idx == 0xffffffffu ? -INFINITY : v - lse);
        }
        if (idx == 0xffffffffu) {
            for (uint q = k + 1 + tid; q < r.top; q += nthreads) {
                out[1 + q] = 0xffffffffu;
                out[1 + kMaxTopLogprobs + q] = as_type<uint>(-INFINITY);
            }
            break;
        }
        pv = v;
        pi = idx;
    }
}
