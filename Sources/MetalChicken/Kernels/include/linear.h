#include "core.h"
#include "load8.h"

// Dot-product loops of the decode linears (core/linear.metal), shared with
// kernels fused around them (hyper/hyper.metal) so a fused output is
// computed with exactly the same operations, hence the same bits.

constant uint kLinRows = 8;                 // rows per block
constant uint kLinOutsPerGroup = 4;         // linear_fast: simdgroups per threadgroup
// Outputs per simdgroup of linear_fast(_multi) and linear_swiglu_fast: from
// the tuning (KernelTuning.kernelMacros), the same bits for every value.
#ifndef LIN_FAST_OUTS
#define LIN_FAST_OUTS 4u
#endif
#ifndef LIN_GLU_OUTS
#define LIN_GLU_OUTS 4u
#endif
// lin_partials_outs for 2 outputs and 4 or 8 rows: load every row's x word,
// then step through its elements with the rows inside. Same fma sequence per
// (output, row), so the same bits.
#ifndef LIN_ROWS_INSIDE
#define LIN_ROWS_INSIDE 0
#endif
constant uint kLinFastOuts = LIN_FAST_OUTS;
constant uint kLinGluOuts = LIN_GLU_OUTS;
constant uint kLinWideThreads = 256;        // linear_wide: threads per output
constant uint kLinWideSimdgroups = kLinWideThreads / 32;

// This thread's partial sums of w[base ..] . x[r0 + r] for rows r < nr, over
// 8-element words first, first + step, ... (acc has kLinRows entries).
// `s` / `gs`: int4 scales and log2 group size (float loaders ignore them).
template <typename L>
static inline void lin_partials(device const float *x, device const typename L::storage *w,
                                device const ushort *s, uint gs, uint base, uint words,
                                uint inStride, uint r0, uint nr, uint first, uint step, thread float *acc) {
    for (uint r = 0; r < kLinRows; ++r) acc[r] = 0.0f;
    float wv[8];
    for (uint k = first; k < words; k += step) {
        L::load8(w, s, base + 8 * k, gs, wv);
        for (uint r = 0; r < nr; ++r) {
            device const float *xr = x + (r0 + r) * inStride + 8 * k;
            float a = acc[r];
            for (uint j = 0; j < 8; ++j) a = fma(wv[j], xr[j], a);
            acc[r] = a;
        }
    }
}

// lin_partials for `outs` (<= OUTS) consecutive outputs from `o0` and
// blocks of R rows (`nr` <= R real), lanes over words lane, lane + 32, ...
// Each x word is loaded once and applied to every output: per (output, row)
// the operations are exactly lin_partials' (same words, same fma order), so
// the sums are bit-identical; only fewer x reads. R and OUTS are compile
// time so acc stays in registers (rows past nr re-read row nr - 1, outputs
// past `outs` re-read the last; their sums are not stored). M1 Pro, Qwen4
// shapes: 8 rows of 8192 x 2048 626 -> 314 us, 65536 x 2048 5.7 -> 2.4 ms;
// one row as fast or faster (512 x 2048 27 -> 8 us).
template <typename L, uint OUTS, uint R>
static inline void lin_partials_outs(device const float *x, device const typename L::storage *w,
                                     device const ushort *s, uint gs, uint o0, uint outs,
                                     uint wStride, uint words, uint inStride, uint r0, uint nr, uint lane,
                                     thread float (*acc)[R]) {
    for (uint c = 0; c < OUTS; ++c) for (uint r = 0; r < R; ++r) acc[c][r] = 0.0f;
    for (uint k = lane; k < words; k += 32) {
        float wv[OUTS][8];
        for (uint c = 0; c < OUTS; ++c) L::load8(w, s, (o0 + min(c, outs - 1)) * wStride + 8 * k, gs, wv[c]);
        if (LIN_ROWS_INSIDE && OUTS == 2 && R >= 4) {
            // Vectors: as float xv[R][8] the words spill (3 times slower).
            float4 xa[R], xb[R];
            for (uint r = 0; r < R; ++r) {
                device const packed_float4 *xr = (device const packed_float4 *)(x + (r0 + min(r, nr - 1)) * inStride + 8 * k);
                xa[r] = xr[0];
                xb[r] = xr[1];
            }
            for (uint j = 0; j < 4; ++j)
                for (uint r = 0; r < R; ++r)
                    for (uint c = 0; c < OUTS; ++c) acc[c][r] = fma(wv[c][j], xa[r][j], acc[c][r]);
            for (uint j = 0; j < 4; ++j)
                for (uint r = 0; r < R; ++r)
                    for (uint c = 0; c < OUTS; ++c) acc[c][r] = fma(wv[c][j + 4], xb[r][j], acc[c][r]);
            continue;
        }
        for (uint r = 0; r < R; ++r) {
            device const float *xr = x + (r0 + min(r, nr - 1)) * inStride + 8 * k;
            float xv[8];
            for (uint j = 0; j < 8; ++j) xv[j] = xr[j];
            for (uint c = 0; c < OUTS; ++c) {
                float a = acc[c][r];
                for (uint j = 0; j < 8; ++j) a = fma(wv[c][j], xv[j], a);
                acc[c][r] = a;
            }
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
