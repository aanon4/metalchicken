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

// The same over 32 values of k: elements of k + 16 .. follow those of k .. (`int8_layout` checks these too).
typedef matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply),
                 execution_simdgroup> Int8Long;
typedef decltype(metal::declval<thread Int8Long &>().template get_left_input_cooperative_tensor<int8_t, int8_t, int>()) Int8LongRows;
typedef decltype(metal::declval<thread Int8Long &>().template get_right_input_cooperative_tensor<int8_t, int8_t, int>()) Int8LongWeights;
typedef decltype(metal::declval<thread Int8Long &>()
                     .template get_destination_cooperative_tensor<Int8LongRows, Int8LongWeights, int>()) Int8LongAcc;

// Four codes from element `at` of an operand (in a loop over v[i]: 5% slower products).
template <typename Operand>
__attribute__((always_inline))
static inline void int8_put(thread Operand &t, ushort at, char4 v) {
    t[at] = v.x; t[at + 1] = v.y; t[at + 2] = v.z; t[at + 3] = v.w;
}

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
// nothing else.
//
// Beside the matrix units, which the products alone keep busy (93 TFLOPS), the time goes
// to unpacking and to the sums' scales, and how that is written matters: 73 TFLOPS so, 67
// with the two scales multiplied first (32 more registers). Pointers in an array
// would stay in memory (a quarter slower): hand over closures that work out 32-bit offsets
// from one pointer.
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
    Int8Long op;
    Int8LongRows l;
    Int8LongWeights r;
    Int8LongAcc a0, a1;
    auto add = [&](ushort f, thread Int8LongAcc &a, float4 w0, float4 w1, float2 x) __attribute__((always_inline)) {
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e)
            sums[f][e] = fma(float(a[e]) * (e < 8 ? w0[e % 4] : w1[e % 4]), x[e / 4 % 2], sums[f][e]);
    };
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < cols; k += 32) {
        device const ushort *sk = sp + k / 32;
        float4 w0 = {bf16(sk[0]), bf16(sk[groups]), bf16(sk[2 * groups]), bf16(sk[3 * groups])};
        float4 w1 = {bf16(sk[16 * groups]), bf16(sk[17 * groups]), bf16(sk[18 * groups]), bf16(sk[19 * groups])};
        float4 xs = {scale(0, k), scale(1, k), PARTS == 2 ? scale(2, k) : 0, PARTS == 2 ? scale(3, k) : 0};
        device const uint *wk = wp + k / 8;
        uint4 word = {wk[0], wk[8 * words], wk[16 * words], wk[24 * words]};
        uint2 c0 = codes(0, k), c1 = codes(1, k), c2 = PARTS == 2 ? codes(2, k) : 0, c3 = PARTS == 2 ? codes(3, k) : 0;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            int8_put(r, 4 * j, int8_nibbles(word[j]));
            int8_put(r, 16 + 4 * j, int8_nibbles(word[j] >> 4));
        }
        auto rows = [&](uint2 a, uint2 b, thread Int8LongAcc &acc) __attribute__((always_inline)) {
            int8_put(l, 0, as_type<char4>(a.x));
            int8_put(l, 4, as_type<char4>(b.x));
            int8_put(l, 8, as_type<char4>(a.y));
            int8_put(l, 12, as_type<char4>(b.y));
            op.run(l, r, acc);
        };
        rows(c0, c1, a0);
        if (PARTS == 2) rows(c2, c3, a1);
        add(0, a0, w0, w1, xs.xy);
        if (PARTS == 2) add(1, a1, w0, w1, xs.zw);
    }
}

// v, this lane's four values of a row, and those of its neighbour (lane ^ 1), as the
// four that are stored at its place in the codes' order.
template <typename V>
static inline V int8_order(V v, bool second) {
    V o = simd_shuffle_xor(v, 1);
    return second ? V(o.y, o.w, v.y, v.w) : V(v.x, v.z, o.x, o.z);
}

// v, values 4 at .. 4 at + 3 of a row of `cols` (nothing past them), as codes with a scale per 64
// values, times `unit`. Lanes of `at` = 32 n + lane, for a row of whole 64s.
__attribute__((always_inline))
static inline void int8_store(float4 v, uint at, uint cols, float unit, device char4 *codes, device float *scales, uint lane) {
    float4 a = abs(v);
    float m = max(max(a.x, a.y), max(a.z, a.w));
    #pragma clang loop unroll(full)
    for (ushort b = 1; b < 16; b *= 2) m = max(m, simd_shuffle_xor(m, b));
    v = int8_order(v, lane % 2);
    if (at >= cols / 4) return;
    codes[at] = char4(rint(v * (m > 0x1p-100f ? 127.0f / m : 0.0f)));
    if (lane % 16 == 0) scales[at / 16] = m / 127.0f * unit;
}
