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

// Four int4 values (q + 8 as stored) as the halves q.
static inline half4 lane_int4(ushort w) {
    return as_type<half4>(ushort4(0x6400) | ((ushort4(w) >> ushort4(0, 4, 8, 12)) & ushort4(15))) - 1032.0h;
}

// a0 (rows 0-15), a1 (rows 16-31, if PARTS is 2) += rows x 32 int4 weight rows
// over k from .. to (multiples of 32; weight rows are cols apart), in one fixed
// order, so a row's sums do not depend on PARTS or the other rows. load(i, z, k): halves
// k .. k + 3 from this lane's first k of its row i (0-3: rows y + 8 i), plane z
// (tensor.h: rounded, then what rounding left if XT_HALVES is 2). w, s: the
// first weight row and its scales (groups of 2^shift >= 32 values); ws: this
// lane's outputs' powers of two.
template <ushort PARTS, typename Load>
static inline void lane_walk(Load load, device const uint *w, device const ushort *s, uint cols, uint from, uint to, uint shift,
                             float4 ws, ushort lane, thread LaneAcc &a0, thread LaneAcc &a1)
{
    LaneOp op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r0 = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto r1 = op.template get_right_input_cooperative_tensor<half, half, float>();
    ushort2 at = lane_at(lane);
    uint words = cols / 4, groups = cols >> shift;          // ushorts and scales per weight row
    device const ushort *wp = (device const ushort *)w + at.y * words + at.x / 4;
    device const ushort *sp = s + at.y * groups;
    auto mul = [&](ushort part, uint k, thread LaneWeights &r, thread LaneAcc &acc) {
        #pragma clang loop unroll(full)
        for (ushort z = 0; z < kXTHalves; ++z) {
            half4 h0 = load(2 * part, z, k), h1 = load(2 * part + 1, z, k);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) { l[i] = h0[i]; l[4 + i] = h1[i]; }
            op.run(l, r, acc);
        }
    };
    for (uint k = from; k < to; k += 32) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            device const ushort *p = wp + 8 * j * words + k / 4;
            half q = half(bf16(sp[8 * j * groups + (k >> shift)]) * ws[j]);     // exact, as the products are
            half4 u = lane_int4(p[0]) * q, v = lane_int4(p[4]) * q;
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

// The same for n (1 to 32) live rows; load is asked for all it may hold.
// Returns the powers of two of all 32 outputs, each in the lane of its number.
template <typename Load>
static inline float lane_products(Load load, uint n, device const uint *w, device const ushort *s, uint cols,
                                  uint shift, ushort lane, thread LaneAcc &a0, thread LaneAcc &a1)
{
    xt_clear(a0);
    xt_clear(a1);
    float mine = xt_weight_scale(s, lane, 32, cols, cols, shift);
    float4 ws;
    ushort y = lane_at(lane).y;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) ws[j] = simd_shuffle(mine, ushort(y + 8 * j));
    if (n <= 16) lane_walk<1>(load, w, s, cols, 0, cols, shift, ws, lane, a0, a1);
    else lane_walk<2>(load, w, s, cols, 0, cols, shift, ws, lane, a0, a1);
    return mine;
}

// fn(row, v0, v1) for each row under n rounded up to 16 this lane holds: its sums of
// outputs x .. x + 3 and x + 16 .. x + 19 (x of lane_at), the weights' powers
// of two undone.
template <typename Fn>
static inline void lane_sums(thread LaneAcc &a0, thread LaneAcc &a1, float mine, ushort lane, uint n, Fn fn) {
    ushort2 c = lane_at(lane);
    float4 w0, w1;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) {
        w0[j] = simd_shuffle(mine, ushort(c.x + j));
        w1[j] = simd_shuffle(mine, ushort(c.x + 16 + j));
    }
    w0 = 1.0f / w0;
    w1 = 1.0f / w1;
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        if (q >= 2 && n <= 16) return;
        float4 v0, v1;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            v0[j] = q < 2 ? a0[4 * (q % 2) + j] : a1[4 * (q % 2) + j];
            v1[j] = q < 2 ? a0[8 + 4 * (q % 2) + j] : a1[8 + 4 * (q % 2) + j];
        }
        fn(uint(c.y + 8 * q), v0 * w0, v1 * w1);
    }
}

// Rows of 16-bit results: every 32 values ("segment") times a power of two of
// their own, kept in `scales` by segment first, so that the threadgroup that
// computes a segment for consecutive rows writes neighbours. (By row first,
// 16 threadgroups wrote into each cache line: 20% of moe_gate_up_lanes.)
static inline ulong lane_segment(ulong row, uint k, uint rows) { return ulong(k / 32) * rows + row; }

// Stores one row's segment o0 .. o0 + 31, of which this lane holds v0 and v1
// as lane_sums gives them: halves in planes of cols values. Every lane calls it, live or not.
static inline void lane_store(device half *to, device float *scale, uint cols, uint o0, ushort lane, bool live,
                              float4 v0, float4 v1)
{
    ushort2 c = lane_at(lane);
    float4 a = max(abs(v0), abs(v1));
    float m = max(max(a.x, a.y), max(a.z, a.w));
    m = max(m, simd_shuffle_xor(m, 1));         // the four lanes that share the row
    m = max(m, simd_shuffle_xor(m, 8));
    if (!live) return;
    float s = m == 0.0f ? 0x1p126f : xt_scale(m, 14);       // zeros leave the row's own scale to the others
    if (c.x == 0) *scale = s;
    v0 *= s;
    v1 *= s;
    half4 h0 = half4(v0), h1 = half4(v1);
    to += o0 + c.x;
    *(device half4 *)to = h0;
    *(device half4 *)(to + 16) = h1;
    if (kXTHalves == 1) return;
    *(device half4 *)(to + cols) = half4(v0 - float4(h0));
    *(device half4 *)(to + cols + 16) = half4(v1 - float4(h1));
}
