#include "lanes.h"
#include "core.h"

// Decode-sized products (1 to 16 rows) on the matrix units, with float32
// accuracy: tiles of 32 outputs, both operands in the registers (lanes.h).
//
// An activation is two halves, what it rounds to and what that left. They are
// rows 0-7 and 8-15 of one matmul2d product, so up to 8 rows cost what one does.
// Each lane splits its own activations while loading them, after scaling them
// by a power of two that suits this row over this run of k: nothing is written
// beforehand, and nothing overflows whatever the activations are.
//
// k is summed in a fixed number of runs, each by a simdgroup of its own, added
// in order. So a row gets the same bits whatever the step's other rows and
// however many there are: a step that checks drafts gives the tokens of one
// token at a time (numerics.decodeKernels).

// The registers beside bfloat weights (the left operand's type names the right one's).
typedef decltype(metal::declval<thread LaneOp &>().template get_left_input_cooperative_tensor<half, bfloat, float>()) LaneRowsByFloat;
typedef decltype(metal::declval<thread LaneOp &>().template get_right_input_cooperative_tensor<half, bfloat, float>()) LaneFloatWeights;
typedef decltype(metal::declval<thread LaneOp &>()
                     .template get_destination_cooperative_tensor<LaneRowsByFloat, LaneFloatWeights, float>()) LaneFloatAcc;

// 2^(target - exponent of m), within what can be undone together with a weight's.
static inline float decode_power(float m, int target) {
    return m == 0.0f || !isfinite(m) ? 1.0f : ldexp(1.0f, clamp(target - ilogb(m), -60, 60));
}

// Powers of two: of the weights (int4; the second matrix's, linear_decode_swiglu)
// and of the activations' rows: from a bound the host knows, or 0: measured.
struct DecodePowers { float weights, second, rows; };

// Weights: this lane's 4 values of k and 4 after 16 more, of the outputs y,
// y + 8, y + 16 and y + 24 (lane_at), times `scale`: for int4 the power of two
// that brings the matrix's largest group scale to [2^11, 2^12) (the host's
// GPUTensor.decodePower). q * scale is then exact in half but where a scale is
// under 2^-28 of the largest, and what is lost there under 2^-39 of its products.
struct DecodeInt4 {
    typedef uint storage;
    typedef LaneRows Rows;
    typedef LaneWeights Registers;
    typedef LaneAcc Sums;
    device const ushort *w, *s;
    uint words, groups, shift;
    float scale;
    DecodeInt4(device const uint *weights, device const ushort *scales, constant LinearParams &p, float power, uint o0, ushort2 at) {
        words = p.wStride / 4;
        shift = p.groupShift;
        groups = p.wStride >> shift;
        w = (device const ushort *)(weights + ulong(o0) * (p.wStride / 8)) + at.y * words + at.x / 4;
        s = scales + ulong(o0 + at.y) * groups;
        scale = power;
    }
    void load(uint k, thread Registers &r0, thread Registers &r1) thread {
        ushort u[4], v[4], c[4];                     // every load before the first use: 5-10% faster
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            u[j] = w[8 * j * words + k / 4];
            v[j] = w[8 * j * words + k / 4 + 4];
            c[j] = s[8 * j * groups + (k >> shift)];
        }
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            half q = half(bf16(c[j]) * scale);
            half4 e = lane_int4(u[j]) * q, f = lane_int4(v[j]) * q;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) { r0[4 * j + i] = e[i]; r1[4 * j + i] = f[i]; }
        }
    }
};
struct DecodeBF16 {      // exact as bfloat
    typedef ushort storage;
    typedef LaneRowsByFloat Rows;
    typedef LaneFloatWeights Registers;
    typedef LaneFloatAcc Sums;
    device const ushort *w;
    uint stride;
    float scale;
    DecodeBF16(device const ushort *weights, device const ushort *, constant LinearParams &p, float, uint o0, ushort2 at) {
        stride = p.wStride;
        w = weights + ulong(o0 + at.y) * stride + at.x;
        scale = 1.0f;
    }
    void load(uint k, thread Registers &r0, thread Registers &r1) thread {
        ushort4 u[4], v[4];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            device const packed_ushort4 *p = (device const packed_ushort4 *)(w + 8 * j * stride + k);
            u[j] = p[0];
            v[j] = p[4];
        }
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            bfloat4 e = as_type<bfloat4>(u[j]), f = as_type<bfloat4>(v[j]);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) { r0[4 * j + i] = e[i]; r1[4 * j + i] = f[i]; }
        }
    }
};

// One run: rows r0 .. r0 + 7 times outputs o0 .. o0 + 31 over the run-th of
// `runs` parts of k. load(k): this lane's row's values k .. k + 3. sums[h]: row
// r0 + y, outputs o0 + x + 16 h and the three after, (x, y) = lane_at(lane).
template <typename W, typename X>
static inline void decode_walk(X load, device const typename W::storage *w, device const ushort *s,
                               constant LinearParams &p, float weightPower, float power, uint o0, uint run,
                               uint runs, ushort lane, thread float4 *sums)
{
    ushort2 at = lane_at(lane);
    uint steps = p.inDim / 32, from = run * steps / runs * 32, to = (run + 1) * steps / runs * 32;
    if (power == 0.0f) {
        float4 m = 0.0f;
        for (uint k = from + at.x; k < to; k += 32) m = max(m, max(abs(load(k)), abs(load(k + 16))));
        power = max(max(m.x, m.y), max(m.z, m.w));
        power = max(power, simd_shuffle_xor(power, 1));  // the four lanes of a row
        power = decode_power(max(power, simd_shuffle_xor(power, 8)), 14);
    }

    W weights(w, s, p, weightPower, o0, at);
    LaneOp op;
    typename W::Rows l;
    typename W::Registers b0, b1, b2, b3;
    typename W::Sums a;
    xt_clear(a);
    auto rows = [&](uint k) {
        float4 f = load(k + at.x) * power;
        half4 hi = half4(f), lo = half4(f - float4(hi));
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) { l[i] = hi[i]; l[4 + i] = lo[i]; }
    };
    uint k = from;
    // 64 values at a time: a cache line of BF16. With 32, wide matrices were
    // read a third slower: rows 16 KB apart share their place in the cache,
    // and lines were gone before their second half was used.
    for (; k + 64 <= to; k += 64) {
        weights.load(k, b0, b1);
        weights.load(k + 32, b2, b3);
        rows(k); op.run(l, b0, a);
        rows(k + 16); op.run(l, b1, a);
        rows(k + 32); op.run(l, b2, a);
        rows(k + 48); op.run(l, b3, a);
    }
    for (; k < to; k += 32) {
        weights.load(k, b0, b1);
        rows(k); op.run(l, b0, a);
        rows(k + 16); op.run(l, b1, a);
    }
    float undo = 1.0f / (power * weights.scale);
    #pragma clang loop unroll(full)
    for (ushort h = 0; h < 2; ++h) {
        float4 v;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) v[i] = a[8 * h + i] + a[8 * h + 4 + i];
        sums[h] = v * undo;
    }
}

// As decode_walk, with a power of two of the row for every 64 values of k, found
// while they are loaded: measuring the whole run first held the weights back by
// 5 us (M5 Max, 8192 values). Weights before activations: they come from further away.
template <typename W, typename X>
static inline void decode_walk_scaled(X load, device const typename W::storage *w, device const ushort *s,
                                      constant LinearParams &p, float weightPower, uint o0, uint run,
                                      uint runs, ushort lane, thread float4 *sums)
{
    ushort2 at = lane_at(lane);
    uint steps = p.inDim / 32, from = run * steps / runs * 32, to = (run + 1) * steps / runs * 32;
    W weights(w, s, p, weightPower, o0, at);
    LaneOp op;
    typename W::Rows l;
    typename W::Registers b0, b1, b2, b3;
    typename W::Sums a;
    float4 v[2] = {0.0f, 0.0f};
    for (uint k = from; k < to; k += 64) {
        bool whole = k + 64 <= to;
        weights.load(k, b0, b1);
        if (whole) weights.load(k + 32, b2, b3);
        float4 f[4];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) f[i] = whole || i < 2 ? load(k + 16 * i + at.x) : 0.0f;
        float4 m = max(max(abs(f[0]), abs(f[1])), max(abs(f[2]), abs(f[3])));
        uint e = as_type<uint>(max(max(m.x, m.y), max(m.z, m.w))) >> 23;     // biased exponent
        e = max(e, simd_shuffle_xor(e, 1));          // the four lanes of a row
        e = clamp(max(e, simd_shuffle_xor(e, 8)), 81u, 201u);
        // 2^14 / 2^exponent and its inverse
        float power = as_type<float>((268 - e) << 23), undo = as_type<float>((e - 14) << 23) / weights.scale;
        auto rows = [&](ushort i) {
            float4 g = f[i] * power;
            half4 hi = half4(g), lo = half4(g - float4(hi));
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; ++n) { l[n] = hi[n]; l[4 + n] = lo[n]; }
        };
        xt_clear(a);
        rows(0); op.run(l, b0, a);
        rows(1); op.run(l, b1, a);
        if (whole) {
            rows(2); op.run(l, b2, a);
            rows(3); op.run(l, b3, a);
        }
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            float4 t;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) t[i] = a[8 * h + i] + a[8 * h + 4 + i];
            v[h] += t * undo;
        }
    }
    sums[0] = v[0];
    sums[1] = v[1];
}

// decode_walk over stored rows of activations; rows past the last repeat it.
template <typename W>
static inline void decode_run(device const float *x, device const typename W::storage *w, device const ushort *s,
                              constant LinearParams &p, float weightPower, float power, uint r0, uint o0, uint run,
                              uint runs, ushort lane, thread float4 *sums)
{
    device const float *row = x + ulong(min(r0 + lane_at(lane).y, p.rows - 1)) * p.inStride;
    decode_walk<W>([row](uint k) { return float4(*(device const packed_float4 *)(row + k)); },
                   w, s, p, weightPower, power, o0, run, runs, lane, sums);
}

// The runs' sums of a tile, [run][as decode_run's sums][lane], added in order.
static inline float4 decode_total(threadgroup const float4 (*part)[2][32], uint runs, uint h, uint lane) {
    float4 v = part[0][h][lane];
    for (uint q = 1; q < runs; ++q) v += part[q][h][lane];
    return v;
}

constant constexpr uint kDecodeRuns = 16;            // simdgroups per tile

// A tile of x w^T by all kDecodeRuns simdgroups of a threadgroup: the first two
// get the products as decode_run lays them out (h = sg), the others 0.
template <typename W>
static inline float4 decode_tile(device const float *x, device const typename W::storage *w, device const ushort *s,
                                 constant LinearParams &p, float weightPower, float rowPower, uint r0, uint o0, uint sg, uint lane,
                                 threadgroup float4 (*part)[2][32])
{
    float4 sums[2];
    decode_run<W>(x, w, s, p, weightPower, rowPower, r0, o0, sg, kDecodeRuns, ushort(lane), sums);
    part[sg][0][lane] = sums[0];
    part[sg][1][lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg < 2 ? decode_total(part, kDecodeRuns, sg, lane) : 0.0f;
}
