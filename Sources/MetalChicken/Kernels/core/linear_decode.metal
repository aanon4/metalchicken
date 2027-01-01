// The activations as elsewhere: before relaxed maths.
#include "../include/core.h"
// As core/linear_lanes.metal: sums may be regrouped, the same way in every run.
#pragma METAL fp math_mode(relaxed)
#include "../include/decode.h"
#pragma METAL fp math_mode(safe)

// ---- decode linears on the matrix units (include/decode.h) --------------------------
//
// M5 Max, 2026-12-30, int4 weights read from memory, us at 1 / 3 / 8 / 16 rows,
// linear_fast -> this (a row's power of two measured; known, 5% less):
// 2048 x 8192 34 / 30 / 58 / 98 -> 29 / 29 / 30 / 44, 2048 x 4096 15 / 17 / 36 / 55 ->
// 16 / 16 / 16 / 23, 4096 x 2048 14 / 16 / 29 / 56 -> 18 / 18 / 19 / 24,
// 2048 x 65536 171 / 199 / 365 / 791 -> 202 / 204 / 211 / 359.
// More runs (32) do not fit the threadgroup memory. A row's weights read whole
// and shuffled to their lanes: a fifth slower.

// y = x w^T. Threadgroups: (ceil(out / 32), ceil(rows / kDecodeTileRows)) x 512 (kTilePairs: 256).
template <typename W, ushort KIND>
kernel void linear_decode(device const float *x                 [[buffer(0)]],
                          device const typename W::storage *w   [[buffer(1)]],
                          device float *y                       [[buffer(2)]],
                          constant LinearParams &p              [[buffer(3)]],
                          device const ushort *s                [[buffer(4)]],
                          constant DecodePowers &powers         [[buffer(5)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint sg    [[simdgroup_index_in_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[kDecodeRuns][2][32];
    uint o0 = min(tg.x * 32, p.outDim - 32), r0 = tg.y * kDecodeTileRows;
    float4 v[2];
    decode_tile<KIND, W>(x, w, s, p, powers.weights, powers.rows, r0, o0, sg, lane, part, v);
    ushort2 at = lane_at(lane);
    if (sg >= 2) return;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < (KIND == kTileOne ? 1 : 2); ++i) {
        uint r = r0 + at.y + 8 * i;
        if (r < p.rows) *(device packed_float4 *)(y + ulong(r) * p.outStride + o0 + at.x + 16 * sg) = v[i];
    }
}
// kTileTwo and kTilePairs: for one product per activation only.
#define INSTANTIATE_LINEAR_DECODE(NAME, W, KIND)                                                            \
template [[host_name(NAME)]] kernel void linear_decode<W, KIND>(                                             \
    device const float *, device const W::storage *, device float *, constant LinearParams &, device const ushort *, \
    constant DecodePowers &, uint2, uint, uint);
INSTANTIATE_LINEAR_DECODE("linear_decode_int4", DecodeInt4, kTileOne)
INSTANTIATE_LINEAR_DECODE("linear_decode_bf16", DecodeBF16, kTileOne)
INSTANTIATE_LINEAR_DECODE("linear_decode_two_int4", DecodeInt4, kTileTwo)
INSTANTIATE_LINEAR_DECODE("linear_decode_two_bf16", DecodeBF16, kTileTwo)
INSTANTIATE_LINEAR_DECODE("linear_decode_pairs_int4", DecodeInt4, kTilePairs)
INSTANTIATE_LINEAR_DECODE("linear_decode_pairs_bf16", DecodeBF16, kTilePairs)

// y = act(x gate^T) * (x up^T), the products as linear_decode's (the same bits),
// one after the other. Threadgroups: (ceil(out / 32), ceil(rows / kDecodeTileRows)) x 512 (kTilePairs: 256).
template <typename W, ushort KIND>
kernel void linear_decode_swiglu(device const float *x                      [[buffer(0)]],
                                 device const typename W::storage *wg       [[buffer(1)]],
                                 device const typename W::storage *wu       [[buffer(2)]],
                                 device float *y                            [[buffer(3)]],
                                 constant LinearParams &p                   [[buffer(4)]],
                                 device const ushort *gateScales            [[buffer(5)]],
                                 device const ushort *upScales              [[buffer(6)]],
                                 constant DecodePowers &powers              [[buffer(7)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint sg    [[simdgroup_index_in_threadgroup]],
                                 uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[kDecodeRuns][2][32];
    uint o0 = min(tg.x * 32, p.outDim - 32), r0 = tg.y * kDecodeTileRows;
    float4 g[2], u[2];
    decode_tile<KIND, W>(x, wg, gateScales, p, powers.weights, powers.rows, r0, o0, sg, lane, part, g);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    decode_tile<KIND, W>(x, wu, upScales, p, powers.second, powers.rows, r0, o0, sg, lane, part, u);
    ushort2 at = lane_at(lane);
    if (sg >= 2) return;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < (KIND == kTileOne ? 1 : 2); ++i) {
        uint r = r0 + at.y + 8 * i;
        if (r >= p.rows) return;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) g[i][j] = glu_act(g[i][j], p.activation);
        *(device packed_float4 *)(y + ulong(r) * p.outStride + o0 + at.x + 16 * sg) = g[i] * u[i];
    }
}
#define INSTANTIATE_DECODE_SWIGLU(NAME, W, KIND)                                                            \
template [[host_name(NAME)]] kernel void linear_decode_swiglu<W, KIND>(                                      \
    device const float *, device const W::storage *, device const W::storage *, device float *, constant LinearParams &, \
    device const ushort *, device const ushort *, constant DecodePowers &, uint2, uint, uint);
INSTANTIATE_DECODE_SWIGLU("linear_decode_swiglu_int4", DecodeInt4, kTileOne)
INSTANTIATE_DECODE_SWIGLU("linear_decode_swiglu_bf16", DecodeBF16, kTileOne)
INSTANTIATE_DECODE_SWIGLU("linear_decode_swiglu_two_int4", DecodeInt4, kTileTwo)
INSTANTIATE_DECODE_SWIGLU("linear_decode_swiglu_two_bf16", DecodeBF16, kTileTwo)
INSTANTIATE_DECODE_SWIGLU("linear_decode_swiglu_pairs_int4", DecodeInt4, kTilePairs)
INSTANTIATE_DECODE_SWIGLU("linear_decode_swiglu_pairs_bf16", DecodeBF16, kTilePairs)

// ok[lane] = 1 where bfloat weights and the rows beside them lie in the registers as lanes.h says.
kernel void linear_decode_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    LaneRowsByFloat l;
    LaneFloatWeights r;
    LaneFloatAcc a;
    ushort2 c = lane_at(lane);
    bool good = l.get_capacity() == 8 && r.get_capacity() == 16 && a.get_capacity() == 16;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < l.get_capacity(); ++i) {
        auto at = l.get_multidimensional_index(i);
        good = good && at[0] == c.x + i % 4 && at[1] == c.y + 8 * (i / 4);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < r.get_capacity(); ++i) {
        auto at = r.get_multidimensional_index(i);
        good = good && at[0] == c.x + i % 4 && at[1] == c.y + 8 * (i / 4);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a.get_capacity(); ++i) {
        auto at = a.get_multidimensional_index(i);
        good = good && a.is_valid_element(i) && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    ok[lane] = good;
}
