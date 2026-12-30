#include "tensor.h"

// Products of 16 rows x 32 outputs over 16 values of k with both operands in
// the registers of one simdgroup ("cooperative tensors"): each lane loads its
// part of the activations and weights straight from their own buffers, so
// nothing is staged in threadgroup memory and no barriers are needed.
//
// A lane holds 4 consecutive k of rows y and y + 8 of the activations, and of
// outputs y, y + 8, y + 16 and y + 24 of the weights, from (k, y) =
// lane_at(lane). Its 16 sums are outputs k and k + 16 (four each) of rows y
// and y + 8: element 8 h + 4 r + i is output k + 16 h + i of row y + 8 r, so
// sums can be the next product's left operand without leaving their lane
// (recurrent/deltanet_tensor.metal). Apple does not document this (the
// documented `linear` layout is 2-3 times slower here, and there is none for
// weights), so
// `moe_lane_layout` checks it on the GPU before these kernels are used
// (`MetalContext.hasLaneLayout`).

typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> LaneOp;
typedef decltype(metal::declval<thread LaneOp &>().template get_left_input_cooperative_tensor<half, half, float>()) LaneRows;
typedef decltype(metal::declval<thread LaneOp &>().template get_right_input_cooperative_tensor<half, half, float>()) LaneWeights;
typedef decltype(metal::declval<thread LaneOp &>()
                     .template get_destination_cooperative_tensor<LaneRows, LaneWeights, float>()) LaneAcc;

static inline ushort2 lane_at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Four int4 values (q + 8 as stored) as the floats q, as int4_value.
static inline float4 lane_int4(uint w) {
    return as_type<float4>(0x4B000000u | ((uint4(w) >> uint4(0, 4, 8, 12)) & 0xFu)) - 8388616.0f;
}

// a0 (rows 0-15), a1 (rows 16-31, if PARTS is 2) += rows x 32 int4 weight rows
// over all cols (a multiple of 32) values of k, in one fixed order, so a
// row's sums do not depend on PARTS or the other rows. row(r), scale(r): a row
// and its power of two (xt_row_scale); each activation is split into two
// halves, both multiplied (tensor.h; one if XT_HALVES is 1). w, s: the first weight row and its
// scales (groups of 2^shift >= 32 values); ws: this lane's outputs' powers of two.
template <ushort PARTS, typename Row, typename Scale>
static inline void lane_walk(Row row, Scale scale, device const uint *w, device const ushort *s, uint cols, uint shift,
                             float4 ws, ushort lane, thread LaneAcc &a0, thread LaneAcc &a1)
{
    LaneOp op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r0 = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto r1 = op.template get_right_input_cooperative_tensor<half, half, float>();
    ushort2 at = lane_at(lane);
    device const float *x[2 * PARTS];
    float xs[2 * PARTS];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 2 * PARTS; ++i) {
        x[i] = row(at.y + 8 * i) + at.x;
        xs[i] = scale(at.y + 8 * i);
    }
    uint words = cols / 4, groups = cols >> shift;          // ushorts and scales per weight row
    device const ushort *wp = (device const ushort *)w + at.y * words + at.x / 4;
    device const ushort *sp = s + at.y * groups;
    auto mul = [&](ushort part, uint k, thread LaneWeights &r, thread LaneAcc &acc) {
        float4 v0 = *(device const float4 *)(x[2 * part] + k) * xs[2 * part];
        float4 v1 = *(device const float4 *)(x[2 * part + 1] + k) * xs[2 * part + 1];
        half4 h0 = half4(v0), h1 = half4(v1);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) { l[i] = h0[i]; l[4 + i] = h1[i]; }
        op.run(l, r, acc);
        if (kXTHalves == 1) return;
        h0 = half4(v0 - float4(h0));
        h1 = half4(v1 - float4(h1));
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) { l[i] = h0[i]; l[4 + i] = h1[i]; }
        op.run(l, r, acc);
    };
    for (uint k = 0; k < cols; k += 32) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            device const ushort *p = wp + 8 * j * words + k / 4;
            float q = bf16(sp[8 * j * groups + (k >> shift)]) * ws[j];
            half4 u = half4(lane_int4(p[0]) * q), v = half4(lane_int4(p[4]) * q);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) { r0[4 * j + i] = u[i]; r1[4 * j + i] = v[i]; }
        }
        mul(0, k, r0, a0);
        mul(0, k + 16, r1, a0);
        if (PARTS == 2) {
            mul(1, k, r0, a1);
            mul(1, k + 16, r1, a1);
        }
    }
}

// The same for n (1 to 32) live rows; row and scale are asked for up to 31.
// Returns the powers of two of all 32 outputs, each in the lane of its number.
template <typename Row, typename Scale>
static inline float lane_products(Row row, Scale scale, uint n, device const uint *w, device const ushort *s, uint cols,
                                  uint shift, ushort lane, thread LaneAcc &a0, thread LaneAcc &a1)
{
    xt_clear(a0);
    xt_clear(a1);
    float mine = xt_weight_scale(s, lane, 32, cols, cols, shift);
    float4 ws;
    ushort y = lane_at(lane).y;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) ws[j] = simd_shuffle(mine, ushort(y + 8 * j));
    if (n <= 16) lane_walk<1>(row, scale, w, s, cols, shift, ws, lane, a0, a1);
    else lane_walk<2>(row, scale, w, s, cols, shift, ws, lane, a0, a1);
    return mine;
}

// fn(row, output, sums) for each four outputs (from `output`) of a row this
// lane holds, the weights' powers of two undone: stored as one float4 (left to
// the compiler, whether it joins four stores depends on trifles: 12% slower).
template <typename Fn>
static inline void lane_sums(thread LaneAcc &a0, thread LaneAcc &a1, float mine, Fn fn) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0.get_capacity(); i += 4) {
        auto at = a0.get_multidimensional_index(i);
        float4 ws, v0, v1;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            ws[j] = simd_shuffle(mine, ushort(at[0] + j));
            v0[j] = a0[i + j];
            v1[j] = a1[i + j];
        }
        fn(uint(at[1]), uint(at[0]), v0 / ws);
        fn(uint(at[1]) + 16, uint(at[0]), v1 / ws);
    }
}
