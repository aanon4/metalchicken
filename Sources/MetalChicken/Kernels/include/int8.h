#include "lanes.h"

// Int4 weights times activations in 8 bits, both in registers (`numerics.activationBits` 8,
// with one product per activation). The matrix units multiply int8 by int8 about twice as
// fast as halves, exactly, into int32 sums; each 32 values of k then get the weights'
// and activations' scales as floats.
//
// Codes: a row's values as int8, the largest of every 64 (rows an expert reads
// from another: 32) as 127, and a scale to multiply them by. Within every 8
// values the order is 0 2 4 6 1 3 5 7: the low, then the high halves of a weight
// word's bytes, so that unpacking is one mask.
//
// The registers are laid out as include/lanes.h says; `int8_layout` checks it for
// these types (`MetalContext.hasInt8Layout`).

typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> Int8Op;
typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply),
                 execution_simdgroup> Int8First;
typedef decltype(metal::declval<thread Int8Op &>().template get_left_input_cooperative_tensor<int8_t, int8_t, int>()) Int8Rows;
typedef decltype(metal::declval<thread Int8Op &>().template get_right_input_cooperative_tensor<int8_t, int8_t, int>()) Int8Weights;
typedef decltype(metal::declval<thread Int8Op &>()
                     .template get_destination_cooperative_tensor<Int8Rows, Int8Weights, int>()) Int8Acc;

// The low halves of a word's bytes, stored q + 8, as q.
static inline char4 int8_nibbles(uint t) {
    t = (t & 0x0F0F0F0Fu) | 0x80808080u;                      // no borrow between bytes
    return as_type<char4>((t - 0x08080808u) ^ 0x80808080u);
}

// A lane's 16 or 32 sums of a tile: [f][8 h + 4 r + i] is output x + 16 h + i of row
// y + 8 r + 16 f, with (x, y) = lane_at(lane).
typedef float Int8Sums[2][16];

// Those of outputs x + 16 h .. + 3 and its row y + 8 q.
static inline float4 int8_four(thread const Int8Sums &s, ushort q, ushort h) {
    ushort e = 8 * h + 4 * (q % 2);
    return q < 2 ? float4(s[0][e], s[0][e + 1], s[0][e + 2], s[0][e + 3]) : float4(s[1][e], s[1][e + 1], s[1][e + 2], s[1][e + 3]);
}

// sums = 16 PARTS rows x 32 int4 weight rows over all of k (cols, a multiple of 32; the
// weight rows are `stride` values apart, scales per 32). codes(i, k): this lane's 8 codes
// k + 2x .. of its row i (0-3: rows y + 8 i), scale(i, k): theirs. A row's sums depend on
// nothing else. (Pointers in an array would stay in memory: a quarter slower. Hand
// over closures that work out offsets from one pointer.)
template <ushort PARTS, typename Codes, typename Scale>
__attribute__((always_inline))
static inline void int8_walk(Codes codes, Scale scale, device const uint *w, device const ushort *s, uint cols, uint stride,
                             ushort lane, thread Int8Sums &sums)
{
    ushort2 at = lane_at(lane);
    uint words = stride / 8, groups = stride / 32;
    device const uint *wp = w + at.y * words + at.x / 4;      // this lane's weight rows: y + 8 j
    device const ushort *sp = s + at.x * groups;              // its sums' outputs: x + j, x + 16 + j
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) sums[f][e] = 0.0f;
    Int8Op op;
    Int8First first;
    auto l = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto r = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    Int8Acc a0, a1;
    for (uint k = 0; k < cols; k += 32) {
        float ws[8], xs[4];
        uint word[4];
        uint2 x[4];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 8; ++j) ws[j] = bf16(sp[(j % 4 + 16 * (j / 4)) * groups + k / 32]);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2 * PARTS; ++i) { xs[i] = scale(i, k); x[i] = codes(i, k); }
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) word[j] = wp[8 * j * words + k / 8];
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < 2; ++t) {                      // the even, then the odd values of k
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                char4 q = int8_nibbles(word[j] >> (4 * t));
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) r[4 * j + i] = q[i];
            }
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < PARTS; ++f) {
                char4 h0 = as_type<char4>(x[2 * f][t]), h1 = as_type<char4>(x[2 * f + 1][t]);
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) { l[i] = h0[i]; l[4 + i] = h1[i]; }
                if (f == 0) { if (t == 0) first.run(l, r, a0); else op.run(l, r, a0); }
                else { if (t == 0) first.run(l, r, a1); else op.run(l, r, a1); }
            }
        }
        #pragma clang loop unroll(full)
        for (ushort f = 0; f < PARTS; ++f)
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < 16; ++e)
                sums[f][e] = fma(float(f == 0 ? a0[e] : a1[e]), ws[e / 8 * 4 + e % 4] * xs[2 * f + e / 4 % 2], sums[f][e]);
    }
}

// v, this lane's four values of a row, and those of its neighbour (lane ^ 1), as the
// four that are stored at its place in the codes' order.
template <typename V>
static inline V int8_order(V v, bool second) {
    V o = simd_shuffle_xor(v, 1);
    return second ? V(o.y, o.w, v.y, v.w) : V(v.x, v.z, o.x, o.z);
}
