#include "../include/hyper.h"

// Hyper-connection reads of decode steps on the matrix units (include/decode.h),
// in two stages: hc_norm_decode and hc_down_decode side by side, then
// hc_up_mix_decode. A stream's RMS norm is one factor of its values, so the down
// projection runs on streams not scaled yet, one part per stream, and
// hc_up_mix_decode scales the parts while adding them. Both of the first stage read
// the streams and the last block's output; only the second writes the streams.
//
// M5 Max, 81 reads of Qwen4's (8.4 MB of weights each), us per read at 1 / 8 rows:
// norm, then down, then up 35.5 / 36.0; this 29 / 30.2; only reading the weights 21.2.
// No help: more or fewer runs of k; asking for the weights beforehand (up's while
// down runs: 0.5). After a block that wrote a lot, 2 to 4 us more.

struct HyperDecodeParams {
    uint rows, hidden, streams;
    uint write;      // 1: first streams += y * 2 sigmoid(logits / streams), as hc_write
    uint inject;     // 1: the inject logits
    float eps, offset;
    float scale;     // of the down projection, before its SiLU
};

constant constexpr uint kHDThreads = 256;            // per stream and row of hc_norm_decode
constant constexpr uint kHDRuns = 4;                 // runs of k per stream of the down projection, a simdgroup each

// What the last block's output is added to stream s of row r with.
static inline float hd_weight(device const float *logits, constant HyperDecodeParams &p, uint r, uint s) {
    return p.write ? 2.0f * sigmoid_f(logits[r * p.streams + s] / float(p.streams)) : 0.0f;
}

// A stream's values with the last block's output added: the bits of hc_write (safe maths, also
// where the products below call it).
static inline float4 hd_added(float4 x, float4 y, float old) { return x + y * old; }

// One stream of one row: parts = [rows, streams] what it adds to each inject logit, then [rows,
// streams] its norm's factor, then what y is to be added with (the logits are replaced meanwhile).
// N: values of four per thread (hidden = 4 * 256 * N at most).
// Threadgroups: (streams, rows) x 256.
template <typename L, uint N>
kernel void hc_norm_decode(device const float *streams             [[buffer(0)]],
                           device const float *y                   [[buffer(1)]],
                           device const float *logits              [[buffer(2)]],
                           device const typename L::storage *norm  [[buffer(3)]],
                           device const typename L::storage *wi    [[buffer(4)]],
                           device float4 *parts                    [[buffer(5)]],
                           constant HyperDecodeParams &p           [[buffer(6)]],
                           uint2 tg   [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float squares[kHDThreads / 32];
    threadgroup float4 dots[kHDThreads / 32];
    uint s = tg.x, r = tg.y, count = p.hidden / 4, from = s * count, width = p.streams * p.hidden;
    device const float4 *x = (device const float4 *)(streams + ulong(r) * width) + from;
    float old = hd_weight(logits, p, r, s), ss = 0.0f;
    float4 d = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHDThreads + tid;
        if (at >= count) continue;
        float4 v = x[at];
        if (p.write) v = hd_added(v, ((device const float4 *)(y + ulong(r) * p.hidden))[at], old);
        ss += dot(v, v);
        if (!p.inject) continue;
        v *= p.offset + L::load4(norm, from + at);
        for (uint j = 0; j < p.streams; ++j) d[j] += dot(L::load4(wi, j * (width / 4) + from + at), v);
    }
    ss = simd_sum(ss);
    d = simd_sum(d);
    if (lane == 0) {
        squares[sg] = ss;
        dots[sg] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    ss = squares[0];
    d = dots[0];
    for (uint i = 1; i < kHDThreads / 32; ++i) {
        ss += squares[i];
        d += dots[i];
    }
    float rms = rsqrt(ss / float(p.hidden) + p.eps);
    parts[r * p.streams + s] = d * rms;
    device float *factors = (device float *)(parts + p.rows * p.streams) + r * p.streams + s;
    factors[0] = rms;
    factors[p.rows * p.streams] = old;
}
#define INSTANTIATE_HC_NORM(NAME, L, T, NS, N)                                                                 \
template [[host_name("hc_norm_decode_n" NS "_" NAME)]] kernel void hc_norm_decode<L, N>(                      \
    device const float *, device const float *, device const float *, device const T *, device const T *,     \
    device float4 *, constant HyperDecodeParams &, uint2, uint, uint, uint);
INSTANTIATE_HC_NORM("bf16", LoadBF16, ushort, "1", 1)
INSTANTIATE_HC_NORM("bf16", LoadBF16, ushort, "2", 2)
INSTANTIATE_HC_NORM("bf16", LoadBF16, ushort, "4", 4)
INSTANTIATE_HC_NORM("bf16", LoadBF16, ushort, "8", 8)
INSTANTIATE_HC_NORM("f32", LoadF32, float, "1", 1)
INSTANTIATE_HC_NORM("f32", LoadF32, float, "2", 2)
INSTANTIATE_HC_NORM("f32", LoadF32, float, "4", 4)
INSTANTIATE_HC_NORM("f32", LoadF32, float, "8", 8)

// The products, with sums the compiler may regroup.
#pragma METAL fp math_mode(relaxed)
#include "../include/decode.h"
#include "../include/hyper_codes.h"

// Weights in 8 bits (include/hyper_codes.h).
typedef decltype(metal::declval<thread LaneOp &>().template get_left_input_cooperative_tensor<half, int8_t, float>()) LaneRowsByInt8;
typedef decltype(metal::declval<thread LaneOp &>().template get_right_input_cooperative_tensor<half, int8_t, float>()) LaneInt8Weights;
typedef decltype(metal::declval<thread LaneOp &>()
                     .template get_destination_cooperative_tensor<LaneRowsByInt8, LaneInt8Weights, float>()) LaneInt8Acc;
struct DecodeInt8 { typedef char storage; };

// decode_walk_scaled over weights W; those in 8 bits have a scale per output and 64
// values of k, for their sums. Written out: as one of its W's, with the weights in
// members, it took 27 us per read instead of 22 (M5 Max).
template <typename W>
struct HyperWalk {
    template <typename X>
    static void run(X load, device const typename W::storage *w, device const ushort *s, constant LinearParams &q, float power,
                    uint o0, uint part, uint parts, ushort lane, thread float4 *sums) {
        decode_walk_scaled<W>(load, w, s, q, power, o0, part, parts, lane, sums);
    }
};
template <>
struct HyperWalk<DecodeInt8> {
    template <typename X>
    static void run(X load, device const char *codes, device const ushort *scales, constant LinearParams &q, float,
                    uint o0, uint part, uint parts, ushort lane, thread float4 *sums) {
        ushort2 at = lane_at(lane);
        uint tiles = q.inDim / kHCGroup, from = part * tiles / parts, to = (part + 1) * tiles / parts;
        device const char *w = codes + ulong(o0) * q.inDim + at.y * kHCGroup + at.x;
        device const ushort *sp = scales + ulong(o0) * tiles + at.x;
        LaneOp op;
        LaneRowsByInt8 l;
        LaneInt8Weights b0, b1, b2, b3;
        LaneInt8Acc a;
        float4 v[2] = {0.0f, 0.0f};
        for (uint g = from; g < to; ++g) {
            char4 u[4][4];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j)
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < 4; ++t) u[t][j] = *(device const packed_char4 *)(w + g * kHCTile * kHCGroup + 8 * j * kHCGroup + 16 * t);
            ushort c[8];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 8; ++j) c[j] = sp[g * kHCTile + j % 4 + 16 * (j / 4)];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j)
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) {
                    b0[4 * j + i] = u[0][j][i];
                    b1[4 * j + i] = u[1][j][i];
                    b2[4 * j + i] = u[2][j][i];
                    b3[4 * j + i] = u[3][j][i];
                }
            float4 f[4];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) f[i] = load(g * kHCGroup + 16 * i + at.x);
            float4 m = max(max(abs(f[0]), abs(f[1])), max(abs(f[2]), abs(f[3])));
            uint e = as_type<uint>(max(max(m.x, m.y), max(m.z, m.w))) >> 23;     // as decode_walk_scaled
            e = max(e, simd_shuffle_xor(e, 1));
            e = clamp(max(e, simd_shuffle_xor(e, 8)), 81u, 201u);
            float power = as_type<float>((268 - e) << 23), undo = as_type<float>((e - 14) << 23);
            auto rows = [&](ushort i) {
                float4 g = f[i] * power;
                half4 hi = half4(g), lo = half4(g - float4(hi));
                #pragma clang loop unroll(full)
                for (ushort n = 0; n < 4; ++n) { l[n] = hi[n]; l[4 + n] = lo[n]; }
            };
            xt_clear(a);
            rows(0); op.run(l, b0, a);
            rows(1); op.run(l, b1, a);
            rows(2); op.run(l, b2, a);
            rows(3); op.run(l, b3, a);
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h) {
                float4 t, by;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) { t[i] = a[8 * h + i] + a[8 * h + 4 + i]; by[i] = bf16(c[4 * h + i]); }
                v[h] += t * by * undo;
            }
        }
        sums[0] = v[0];
        sums[1] = v[1];
    }
};

// ok[lane] = 1 where these lie in the registers as lanes.h says (`MetalContext.hasHyperLayout`).
kernel void hc_int8_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    LaneRowsByInt8 l;
    LaneInt8Weights r;
    LaneInt8Acc a;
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

// Four weights of a norm, from any value on.
static inline float4 hd_norm4(device const ushort *w, ulong i) {
    return float4(as_type<bfloat4>(ushort4(*(device const packed_ushort4 *)(w + i))));
}
static inline float4 hd_norm4(device const float *w, ulong i) { return float4(*(device const packed_float4 *)(w + i)); }

// down[s, r, o] = (stream s with y added, times the norm's weights) wd^T: hc_norm_decode's factor is missing.
// Threadgroups: (ceil(rank / 32), streams, ceil(rows / 8)) x 32 * kHDRuns.
template <typename W, typename T>
kernel void hc_down_decode(device const float *streams          [[buffer(0)]],
                           device const typename W::storage *w  [[buffer(1)]],
                           device float *down                   [[buffer(2)]],
                           constant LinearParams &q             [[buffer(3)]],
                           device const ushort *scales          [[buffer(4)]],
                           constant DecodePowers &powers        [[buffer(5)]],
                           device const float *y                [[buffer(6)]],
                           device const float *logits           [[buffer(7)]],
                           device const T *norm                 [[buffer(8)]],
                           constant HyperDecodeParams &p        [[buffer(9)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[kHDRuns][2][32];
    ushort2 at = lane_at(lane);
    uint o0 = tg.x * 32, s = tg.y, own = tg.z * 8 + at.y, r = min(own, p.rows - 1), first = s * p.hidden;
    device const float *x = streams + ulong(r) * q.inDim, *add = y + ulong(r) * p.hidden;
    float old = hd_weight(logits, p, r, s);
    float4 sums[2];
    HyperWalk<W>::run([&](uint k) {
        float4 v = float4(*(device const packed_float4 *)(x + k));
        if (p.write) v = hd_added(v, float4(*(device const packed_float4 *)(add + (k - first))), old);
        return v * (p.offset + hd_norm4(norm, k));
    }, w, scales, q, powers.weights, o0, s * kHDRuns + sg, p.streams * kHDRuns, ushort(lane), sums);
    part[sg][0][lane] = sums[0];
    part[sg][1][lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2 || own >= p.rows) return;
    *(device packed_float4 *)(down + ulong(s * p.rows + r) * q.outDim + o0 + at.x + 16 * sg) = decode_total(part, kHDRuns, sg, lane);
}

// The streams with y added (if p.write), the row's inject logits, and
// mixed[r, j] = mean over streams of sigmoid(wu[s * h + j] . silu(scale * down[r])) * normed[r, s * h + j].
// Two runs of k per stream; q.outDim = streams * hidden, streams <= 4. Always four
// streams, the last again with factor 0 where there are fewer: loops over
// p.streams, or a test for it, took 4 to 5 us more per read.
// Threadgroups: (hidden / 32, ceil(rows / 8)) x 64 * streams.
template <typename W, typename T>
kernel void hc_up_mix_decode(device const float *down               [[buffer(0)]],
                             device const typename W::storage *w    [[buffer(1)]],
                             device const float *y                  [[buffer(2)]],
                             device float *mixed                    [[buffer(3)]],
                             constant LinearParams &q               [[buffer(4)]],
                             constant HyperDecodeParams &p          [[buffer(5)]],
                             device const ushort *scales            [[buffer(6)]],
                             constant DecodePowers &powers          [[buffer(7)]],
                             device const float4 *parts             [[buffer(8)]],
                             device float *logits                   [[buffer(9)]],
                             device float *streams                  [[buffer(10)]],
                             device const T *norm                   [[buffer(11)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[8][2][32];               // [stream, run]
    ushort2 at = lane_at(lane);
    uint j0 = tg.x * 32, r0 = tg.y * 8, own = r0 + at.y, r = min(own, q.rows - 1);
    device const float *row = down + ulong(r) * q.inDim;
    device const float *rms = (device const float *)(parts + p.rows * p.streams) + r * p.streams;
    float4 factor = 0.0f, lowFactor = 0.0f, old = 0.0f;
    uint4 stream = min(uint4(0, 1, 2, 3), p.streams - 1), lowAt = stream * q.rows * q.inDim;
    for (uint n = 0; n < p.streams; ++n) {
        factor[n] = rms[n];
        lowFactor[n] = rms[n] * p.scale;
    }
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4; ++n) old[n] = rms[p.rows * p.streams + stream[n]];
    auto low = [&](uint k) {
        float4 v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 4; ++n) v += float4(*(device const packed_float4 *)(row + lowAt[n] + k)) * lowFactor[n];
        return v * (1.0f / (1.0f + exp(-v)));
    };
    float4 sums[2];
    HyperWalk<W>::run(low, w, scales, q, powers.weights, sg / 2 * p.hidden + j0, sg % 2, 2, ushort(lane), sums);
    part[sg][0][lane] = sums[0];
    part[sg][1][lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.inject && tg.x == 0 && sg == 0 && lane < p.streams)
        for (uint i = r0; i < min(r0 + 8, q.rows); ++i) {
            float d = 0.0f;
            for (uint n = 0; n < p.streams; ++n) d += parts[i * p.streams + n][lane];
            logits[i * p.streams + lane] = d;
        }
    if (sg >= 2 || own >= q.rows) return;
    uint j = j0 + at.x + 16 * sg;
    ulong first = ulong(r) * p.streams * p.hidden + j;
    float4 fresh[4];
    float4 mix = 0.0f, add = p.write ? float4(*(device const packed_float4 *)(y + ulong(r) * p.hidden + j)) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4; ++n) {
        uint i = stream[n] * p.hidden;
        float4 u = decode_total(part + 2 * stream[n], 2, sg, lane), v = float4(*(device const packed_float4 *)(streams + first + i));
        if (p.write) {
            v = hd_added(v, add, old[n]);
            fresh[n] = v;
        }
        mix += 1.0f / (1.0f + exp(-u)) * (v * (factor[n] * (p.offset + hd_norm4(norm, i + j))));
    }
    *(device packed_float4 *)(mixed + ulong(r) * p.hidden + j) = mix / float(p.streams);
    // After every load: with fewer than four streams the last is loaded, and stored, more than once.
    if (!p.write) return;
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4; ++n) *(device packed_float4 *)(streams + first + stream[n] * p.hidden) = fresh[n];
}
// NN, T: the norm's format.
#define INSTANTIATE_HC_PRODUCTS(NN, T, NAME, W)                                                               \
template [[host_name("hc_down_decode_" NN "_" NAME)]] kernel void hc_down_decode<W, T>(                       \
    device const float *, device const W::storage *, device float *, constant LinearParams &,                 \
    device const ushort *, constant DecodePowers &, device const float *, device const float *,               \
    device const T *, constant HyperDecodeParams &, uint3, uint, uint);                                       \
template [[host_name("hc_up_mix_decode_" NN "_" NAME)]] kernel void hc_up_mix_decode<W, T>(                   \
    device const float *, device const W::storage *, device const float *, device float *,                    \
    constant LinearParams &, constant HyperDecodeParams &, device const ushort *, constant DecodePowers &,    \
    device const float4 *, device float *, device float *, device const T *, uint2, uint, uint);
INSTANTIATE_HC_PRODUCTS("bf16", ushort, "bf16", DecodeBF16)
INSTANTIATE_HC_PRODUCTS("f32", float, "bf16", DecodeBF16)
INSTANTIATE_HC_PRODUCTS("bf16", ushort, "int8", DecodeInt8)
