#include "../include/core.h"

// ---- greedy sampler -----------------------------------------------------------

struct ArgmaxParams {
    uint vocab;
    uint outIndex;   // where to record the token in `generated`
};

constant uint kMaxSimdgroups = 32;

// Better candidate: larger value, or equal value at a lower index. NaN never wins.
static inline bool better(float v, uint i, float bv, uint bi) {
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    return v > bv || (v == bv && i < bi);
}

// Deterministic argmax over one logits row (lowest index wins ties). Writes
// the token to nextId[0] (the next step's input) and generated[outIndex].
// One threadgroup whose size is a multiple of 32 (at most 1024); the result
// does not depend on the size.
kernel void argmax_sample(device const float *logits   [[buffer(0)]],
                          device int *nextId           [[buffer(1)]],
                          device int *generated        [[buffer(2)]],
                          constant ArgmaxParams &p     [[buffer(3)]],
                          uint tid      [[thread_index_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]],
                          uint lane     [[thread_index_in_simdgroup]],
                          uint sg       [[simdgroup_index_in_threadgroup]],
                          uint nsg      [[simdgroups_per_threadgroup]])
{
    float bv = NAN;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < p.vocab; i += nthreads) {
        float v = logits[i];
        if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    // Reduce within the simdgroup, then across simdgroups, in fixed order.
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint oi = simd_shuffle_down(bi, off);
        if (lane + off < 32 && better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    threadgroup float tv[kMaxSimdgroups];
    threadgroup uint ti[kMaxSimdgroups];
    if (lane == 0) { tv[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = tv[0];
        uint idx = ti[0];
        for (uint s = 1; s < nsg; ++s)
            if (better(tv[s], ti[s], v, idx)) { v = tv[s]; idx = ti[s]; }
        int tok = (idx == 0xffffffffu) ? 0 : int(idx);   // all NaN: token 0
        nextId[0] = tok;
        generated[p.outIndex] = tok;
    }
}
