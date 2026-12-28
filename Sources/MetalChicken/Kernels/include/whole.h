#include "fragment.h"

// Attention over all keys at once (mla/attention_whole, attention/whole):
// the matrix products of a tile of kWholeRows x kWholeCols 8 x 8 fragments,
// one simdgroup per tile, both operands read straight from their buffers.
//
// A row's sums run over the keys (or dims) in order and masked keys add
// exact zeros, so its bits do not depend on its place in a tile, on the
// tile's other rows or on how far their keys reach.

constant uint kWholeRows = 4;    // MLAAttention.wholeTileRows / 8
constant uint kWholeCols = 4;    // keys, or output columns (wholeTileCols / 8)

typedef simdgroup_float8x8 WholeAcc[kWholeRows][kWholeCols];

// First row (or column) of fragment i of a tile. The last one is moved back
// to end at `total`: rows it shares with the one before get the same bits
// from both. Fragments wholly past the end are computed but not stored.
static inline uint whole_fragment(uint first, uint i, uint total) { return min(first + 8 * i, total - 8); }

static inline void whole_clear(thread WholeAcc &acc) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
}

// acc += Q K^T over `dims` dims: rows r0 .. of q (R in all), the tile's keys from kb.
template <typename T>
static inline void whole_scores(thread WholeAcc &acc, device const float *q, uint qStride, uint r0, uint R,
                                device const T *kb, uint kStride, uint dims) {
    simdgroup_float8x8 a[kWholeRows], b[kWholeCols];
    for (uint c = 0; c < dims; c += 8) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i) simdgroup_load(a[i], q, qStride, ulong2(c, whole_fragment(r0, i, R)));
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) kv_fragment(b[j], kb, kStride, ulong2(c, 8 * j), true);
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}

// acc += P V over keys k0 ..< k1 (k0 a multiple of 8): rows r0 .. of P (R in
// all), columns c0 .. of V (`cols` in all).
template <typename T>
static inline void whole_values(thread WholeAcc &acc, device const float *P, uint pStride, uint r0, uint R,
                                device const T *V, uint vStride, uint c0, uint cols, uint k0, uint k1) {
    simdgroup_float8x8 a[kWholeRows], b[kWholeCols];
    for (uint s = k0; s < k1; s += 8) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i) simdgroup_load(a[i], P, pStride, ulong2(s, whole_fragment(r0, i, R)));
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j)
            kv_fragment(b[j], V, vStride, ulong2(whole_fragment(c0, j, cols), s), false);
#pragma clang loop unroll(full)
        for (uint i = 0; i < kWholeRows; ++i)
#pragma clang loop unroll(full)
            for (uint j = 0; j < kWholeCols; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}

// The tile's results to rows r0 .., columns c0 .. of `out` [R, cols].
static inline void whole_store(thread WholeAcc &acc, device float *out, uint stride, uint r0, uint R, uint c0,
                               uint cols) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < kWholeRows; ++i) {
        if (r0 + 8 * i >= R) break;
#pragma clang loop unroll(full)
        for (uint j = 0; j < kWholeCols; ++j) {
            if (c0 + 8 * j >= cols) break;
            simdgroup_store(acc[i][j], out, stride, ulong2(whole_fragment(c0, j, cols), whole_fragment(r0, i, R)));
        }
    }
}
