#include "core.h"
#include "load8.h"

// Dot-product loops of the decode linears (core/linear.metal), shared with
// kernels fused around them (hybrid/hyper.metal) so a fused output is
// computed with exactly the same operations, hence the same bits.

constant uint kLinRows = 8;                 // rows per block
constant uint kLinOutsPerGroup = 4;         // linear_fast: simdgroups per threadgroup
constant uint kLinWideThreads = 256;        // linear_wide: threads per output
constant uint kLinWideSimdgroups = kLinWideThreads / 32;

// This thread's partial sums of w[base ..] . x[r0 + r] for rows r < nr, over
// 8-element words first, first + step, ... (acc has kLinRows entries).
template <typename L>
static inline void lin_partials(device const float *x, device const typename L::storage *w, uint base, uint words,
                                uint inStride, uint r0, uint nr, uint first, uint step, thread float *acc) {
    for (uint r = 0; r < kLinRows; ++r) acc[r] = 0.0f;
    float wv[8];
    for (uint k = first; k < words; k += step) {
        L::load8(w, base + 8 * k, wv);
        for (uint r = 0; r < nr; ++r) {
            device const float *xr = x + (r0 + r) * inStride + 8 * k;
            float a = acc[r];
            for (uint j = 0; j < 8; ++j) a = fma(wv[j], xr[j], a);
            acc[r] = a;
        }
    }
}

// linear_wide's reduction: per row, simd_sum of the lanes, then simdgroup 0
// adds the simdgroups' sums in index order. Every thread of the threadgroup
// calls it; the result is row `lane`'s sum in simdgroup 0 lanes < nr.
static inline float lin_wide_reduce(thread float *acc, uint nr, threadgroup float (*partial)[kLinWideSimdgroups],
                                    uint sg, uint lane) {
    for (uint r = 0; r < nr; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0) partial[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    if (sg == 0 && lane < nr) {
        for (uint g = 0; g < kLinWideSimdgroups; ++g) s += partial[lane][g];
    }
    return s;
}
