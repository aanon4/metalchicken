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
    decode_walk_scaled<W>([&](uint k) {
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
    decode_walk_scaled<W>(low, w, scales, q, powers.weights, sg / 2 * p.hidden + j0, sg % 2, 2, ushort(lane), sums);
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
INSTANTIATE_HC_PRODUCTS("bf16", ushort, "int4", DecodeInt4)
INSTANTIATE_HC_PRODUCTS("f32", float, "bf16", DecodeBF16)
INSTANTIATE_HC_PRODUCTS("f32", float, "int4", DecodeInt4)
