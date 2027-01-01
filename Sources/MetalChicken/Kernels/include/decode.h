#include "lanes.h"
#include "core.h"

// Decode-sized products (1 to 16 rows) on the matrix units, with float32
// accuracy: tiles of 32 outputs, both operands in the registers (lanes.h).
//
// An activation is two halves, what it rounds to and what that left. They are
// rows 0-7 and 8-15 of one matmul2d product, so up to 8 rows cost what one does.
// Or the first alone (XD_HALVES 1, numerics.decodeHalves; linears only, not the hyper-connections): off by ~4e-4 of a
// product, and a tile is 16 rows. Each lane splits its own activations while loading them, after scaling them
// by a power of two that suits this row over this run of k: nothing is written
// beforehand, and nothing overflows whatever the activations are.
//
// k is summed in a fixed number of runs, each by a simdgroup of its own, added
// in order. So a row gets the same bits whatever the step's other rows and
// however many there are: a step that checks drafts gives the tokens of one
// token at a time (numerics.decodeKernels).

#ifndef XD_HALVES
#define XD_HALVES 2
#endif
constant constexpr ushort kDecodeHalves = XD_HALVES;
constant constexpr uint kDecodeTileRows = 16 / XD_HALVES;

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

// One run: a tile's rows times outputs o0 .. o0 + 31 over the run-th of `runs` parts of k. load(i, k): values
// k .. k + 3 of this lane's row y + 8 i, i < ROWS (two halves: ROWS 1). sums[2 i + h]: that row, outputs
// o0 + x + 16 h and the three after, (x, y) = lane_at(lane). One half: ROWS 1 leaves rows 8-15 zero, the others' bits as with 2.
template <ushort ROWS, typename W, typename X>
static inline void decode_walk(X load, device const typename W::storage *w, device const ushort *s,
                               constant LinearParams &p, float weightPower, float known, uint o0, uint run,
                               uint runs, ushort lane, thread float4 *sums)
{
    ushort2 at = lane_at(lane);
    uint steps = p.inDim / 32, from = run * steps / runs * 32, to = (run + 1) * steps / runs * 32;
    float power[2] = {known, known};
    if (known == 0.0f) {
        float4 m[2] = {0.0f, 0.0f};
        for (uint k = from + at.x; k < to; k += 32)
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < ROWS; ++i) m[i] = max(m[i], max(abs(load(i, k)), abs(load(i, k + 16))));
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < ROWS; ++i) {
            float v = max(max(m[i].x, m[i].y), max(m[i].z, m[i].w));
            v = max(v, simd_shuffle_xor(v, 1));      // the four lanes of a row
            power[i] = decode_power(max(v, simd_shuffle_xor(v, 8)), 14);
        }
    }

    W weights(w, s, p, weightPower, o0, at);
    LaneOp op;
    typename W::Rows l;
    typename W::Registers b0, b1, b2, b3;
    typename W::Sums a;
    xt_clear(a);
    auto rows = [&](uint k) {
        float4 f = load(0, k + at.x) * power[0];
        half4 hi = half4(f), lo = 0.0h;
        if (kDecodeHalves == 2) lo = half4(f - float4(hi));
        else if (ROWS == 2) lo = half4(load(1, k + at.x) * power[1]);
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
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < ROWS; ++r) {
        float undo = 1.0f / (power[r] * weights.scale);
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            float4 v;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) v[i] = kDecodeHalves == 2 ? a[8 * h + i] + a[8 * h + 4 + i] : a[8 * h + 4 * r + i];
            sums[2 * r + h] = v * undo;
        }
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

// The runs' sums of a tile, [run][as decode_run's sums][lane], added in order.
static inline float4 decode_total(threadgroup const float4 (*part)[2][32], uint runs, uint h, uint lane) {
    float4 v = part[0][h][lane];
    for (uint q = 1; q < runs; ++q) v += part[q][h][lane];
    return v;
}

constant constexpr uint kDecodeRuns = 16;            // of k per tile

// a + b as it stands, where the compiler may otherwise regroup sums (relaxed maths).
static inline float4 decode_pair(float4 a, float4 b) {
    #pragma clang fp reassociate(off) contract(off)
    return a + b;
}

// Kinds of tiles, kernels of their own: what a kernel could also do costs registers, 4 to 7% of a one-token step.
constant constexpr ushort kTileOne = 0;      // up to 8 rows (two halves: every number)
constant constexpr ushort kTileTwo = 1;      // 16 rows

// A tile of x w^T (rows from r0) by kDecodeRuns simdgroups. v[i]: of row r0 + y + 8 i (the second not with
// kTileOne) the first two simdgroups get the products as decode_walk lays them out (h = sg), the others nothing.
// The runs are added in pairs, then the pairs in order, so a simdgroup may take a pair (decode_tile_ready).
template <ushort KIND, typename W>
static inline void decode_tile(device const float *x, device const typename W::storage *w, device const ushort *s,
                               constant LinearParams &p, float weightPower, float rowPower, uint r0, uint o0, uint sg, uint lane,
                               threadgroup float4 (*part)[2][32], thread float4 *v)
{
    constexpr ushort ROWS = KIND == kTileOne ? 1 : 2;
    // Rows past the last repeat it.
    uint r = r0 + lane_at(ushort(lane)).y, last = p.rows - 1;
    device const float *row = x + ulong(min(r, last)) * p.inStride;
    ulong second = ulong(min(r + 8, last) - min(r, last)) * p.inStride;
    auto load = [&](ushort i, uint k) { return float4(*(device const packed_float4 *)(row + (i == 0 ? 0 : second) + k)); };
    float4 a[4];
    decode_walk<ROWS, W>(load, w, s, p, weightPower, rowPower, o0, sg, kDecodeRuns, ushort(lane), a);
    // Eight rows after the other: both at once do not fit the threadgroup memory.
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROWS; ++i) {
        if (i > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        part[sg][0][lane] = a[2 * i];
        part[sg][1][lane] = a[2 * i + 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2) continue;
        v[i] = decode_pair(part[0][sg][lane], part[1][sg][lane]);
        for (uint q = 2; q < kDecodeRuns; q += 2) v[i] = decode_pair(v[i], decode_pair(part[q][sg][lane], part[q + 1][sg][lane]));
    }
}

// ---- activations prepared once (linear_decode_rows): one product per activation only ----
//
// Every tile of 32 outputs measured, scaled and rounded the same rows again, and that, not memory, held the matrix
// units at 20 of their 50 TFLOPS with 32 rows. Prepared, x is [rows, inDim] halves, each run of k times its own power of
// two, and undo [rows, kDecodeRuns] the powers' inverses: decode_walk's numbers, so its bits.

// As decode_walk for 16 rows, of a run.
template <typename W>
static inline void decode_walk_ready(device const half *x, device const float *undo, device const typename W::storage *w, device const ushort *s,
                                     constant LinearParams &p, float weightPower, uint r0, uint o0, uint run, ushort lane, thread float4 *sums)
{
    ushort2 at = lane_at(lane);
    uint steps = p.inDim / 32, from = run * steps / kDecodeRuns * 32, to = (run + 1) * steps / kDecodeRuns * 32, last = p.rows - 1;
    uint2 r = min(uint2(r0 + at.y, r0 + at.y + 8), last);           // rows past the last repeat it
    device const half *x0 = x + ulong(r.x) * p.inDim + at.x, *x1 = x + ulong(r.y) * p.inDim + at.x;
    W weights(w, s, p, weightPower, o0, at);
    LaneOp op;
    typename W::Rows l;
    typename W::Registers b0, b1, b2, b3;
    typename W::Sums a;
    xt_clear(a);
    auto rows = [&](uint k) {
        half4 h0 = half4(*(device const packed_half4 *)(x0 + k)), h1 = half4(*(device const packed_half4 *)(x1 + k));
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) { l[i] = h0[i]; l[4 + i] = h1[i]; }
    };
    uint k = from;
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
    float back = 1.0f / weights.scale;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 2; ++i) {
        float u = undo[r[i] * kDecodeRuns + run] * back;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            float4 v;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) v[j] = a[8 * h + 4 * i + j];
            sums[2 * i + h] = v * u;
        }
    }
}

// A tile of 16 such rows by kDecodeRuns / 2 simdgroups, a pair of runs each. The first four get v: of row
// r0 + y + 8 (sg / 2) outputs o0 + x + 16 (sg % 2) and the three after; the others nothing.
template <typename W>
static inline void decode_tile_ready(device const half *x, device const float *undo, device const typename W::storage *w, device const ushort *s,
                                     constant LinearParams &p, float weightPower, uint r0, uint o0, uint sg, uint lane,
                                     threadgroup float4 (*part)[4][32], thread float4 &v)
{
    float4 a[4], b[4];
    decode_walk_ready<W>(x, undo, w, s, p, weightPower, r0, o0, 2 * sg, ushort(lane), a);
    decode_walk_ready<W>(x, undo, w, s, p, weightPower, r0, o0, 2 * sg + 1, ushort(lane), b);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) part[sg][i][lane] = decode_pair(a[i], b[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 4) return;
    v = part[0][sg][lane];
    for (uint q = 1; q < kDecodeRuns / 2; ++q) v = decode_pair(v, part[q][sg][lane]);
}
