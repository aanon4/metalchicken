#include "load.h"

// Per-row reductions shared by the row-wise kernels (norms, gated norms,
// the indexer's key compression): one threadgroup of kRowThreads per row.

// From the tuning (numerics.normThreads: it fixes the order of the sum).
#ifndef ROW_THREADS
#define ROW_THREADS 256u
#endif
constant uint kRowThreads = ROW_THREADS;

// Sum over a threadgroup of kRowThreads threads, in a fixed order.
static inline float row_sum(float v, threadgroup float *partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kRowThreads / 32; ++s) total += partial[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}
