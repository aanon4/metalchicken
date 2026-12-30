#include "../include/hyper.h"

// Hyper-connection reads of decode steps on the matrix units (include/decode.h),
// in three launches: hc_norm_decode ([write], norm, inject logits), hc_down_decode
// and hc_up_mix_decode. Sums that need every core (the inject logits by stream,
// the down projection by parts of k) are left in parts for hc_up_mix_decode to
// add, in a fixed order.

struct HyperDecodeParams {
    uint rows, hidden, streams;
    uint write;      // 1: first streams += y * 2 sigmoid(logits / streams), as hc_write
    uint inject;     // 1: the inject logits
    float eps, offset;
    float scale;     // of the down projection, before its SiLU
};

constant constexpr uint kHDThreads = 256;            // per stream and row of hc_norm_decode
constant constexpr uint kHDParts = 4;                // parts of k of the down projection, a threadgroup each
constant constexpr uint kHDRuns = 4;                 // runs of k per part, a simdgroup each

// Sum over the threadgroup's lanes, in a fixed order.
static inline float4 hd_sum(float4 v, threadgroup float4 *partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = partial[0];
    for (uint s = 1; s < kHDThreads / 32; ++s) total += partial[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// One stream of one row: [the last block's output into it, the bits of hc_write], its RMS norm, and
// what it adds to each inject logit (parts [rows, streams of xn, logits]).
// N: values of four per thread (hidden = 4 * 256 * N at most).
// Threadgroups: (streams, rows) x 256.
template <typename L, uint N>
kernel void hc_norm_decode(device float *streams                   [[buffer(0)]],
                           device const float *y                   [[buffer(1)]],
                           device const float *logits              [[buffer(2)]],
                           device const typename L::storage *norm  [[buffer(3)]],
                           device const typename L::storage *wi    [[buffer(4)]],
                           device float *xn                        [[buffer(5)]],
                           device float *parts                     [[buffer(6)]],
                           constant HyperDecodeParams &p           [[buffer(7)]],
                           uint2 tg   [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 partial[kHDThreads / 32];
    uint s = tg.x, r = tg.y, count = p.hidden / 4, from = s * count, width = p.streams * p.hidden;
    device float4 *x = (device float4 *)(streams + ulong(r) * width) + from;
    device float4 *out = (device float4 *)(xn + ulong(r) * width) + from;
    float old = p.write ? 2.0f * sigmoid_f(logits[r * p.streams + s] / float(p.streams)) : 0.0f;
    float4 v[N], ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHDThreads + tid;
        v[i] = 0.0f;
        if (at >= count) continue;
        v[i] = x[at];
        if (p.write) {
            v[i] += ((device const float4 *)(y + ulong(r) * p.hidden))[at] * old;
            x[at] = v[i];
        }
        ss.x += dot(v[i], v[i]);
    }
    float rms = rsqrt(hd_sum(ss, partial, lane, sg).x / float(p.hidden) + p.eps);
    float4 d = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHDThreads + tid;
        if (at >= count) continue;
        v[i] = (v[i] * rms) * (p.offset + L::load4(norm, from + at));
        out[at] = v[i];
        if (p.inject)
            for (uint j = 0; j < p.streams; ++j) d[j] += dot(L::load4(wi, j * (width / 4) + from + at), v[i]);
    }
    if (!p.inject) return;
    d = hd_sum(d, partial, lane, sg);
    if (tid == 0) ((device float4 *)parts)[r * p.streams + s] = d;
}
#define INSTANTIATE_HC_NORM(NAME, L, T, NS, N)                                                                 \
template [[host_name("hc_norm_decode_n" NS "_" NAME)]] kernel void hc_norm_decode<L, N>(                      \
    device float *, device const float *, device const float *, device const T *, device const T *,           \
    device float *, device float *, constant HyperDecodeParams &, uint2, uint, uint, uint);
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

// down[part, r, o] = xn wd^T over a part of k.
// Threadgroups: (ceil(rank / 32), kHDParts, ceil(rows / 8)) x 32 * kHDRuns.
template <typename W>
kernel void hc_down_decode(device const float *xn                [[buffer(0)]],
                           device const typename W::storage *w   [[buffer(1)]],
                           device float *down                    [[buffer(2)]],
                           constant LinearParams &p              [[buffer(3)]],
                           device const ushort *s                [[buffer(4)]],
                           constant DecodePowers &powers         [[buffer(5)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[kHDRuns][2][32];
    uint o0 = tg.x * 32, r0 = tg.z * 8;
    float4 sums[2];
    decode_run<W>(xn, w, s, p, powers.weights, powers.rows, r0, o0, tg.y * kHDRuns + sg, kHDParts * kHDRuns, ushort(lane), sums);
    part[sg][0][lane] = sums[0];
    part[sg][1][lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort2 at = lane_at(lane);
    uint r = r0 + at.y;
    if (sg >= 2 || r >= p.rows) return;
    *(device packed_float4 *)(down + ulong(tg.y * p.rows + r) * p.outDim + o0 + at.x + 16 * sg) = decode_total(part, kHDRuns, sg, lane);
}
template [[host_name("hc_down_decode_bf16")]] kernel void hc_down_decode<DecodeBF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, device const ushort *, constant DecodePowers &, uint3, uint, uint);
template [[host_name("hc_down_decode_int4")]] kernel void hc_down_decode<DecodeInt4>(
    device const float *, device const uint *, device float *, constant LinearParams &, device const ushort *, constant DecodePowers &, uint3, uint, uint);

// mixed[r, j] = mean over streams of sigmoid(wu[s * h + j] . silu(scale * down[r])) * xn[r, s * h + j],
// and the row's inject logits. Two runs of k per stream; q.outDim = streams *
// hidden, streams <= 4. Threadgroups: (hidden / 32, ceil(rows / 8)) x 64 * streams.
template <typename W>
kernel void hc_up_mix_decode(device const float *down               [[buffer(0)]],
                             device const typename W::storage *w    [[buffer(1)]],
                             device const float *xn                 [[buffer(2)]],
                             device float *mixed                    [[buffer(3)]],
                             constant LinearParams &q               [[buffer(4)]],
                             constant HyperDecodeParams &p          [[buffer(5)]],
                             device const ushort *s                 [[buffer(6)]],
                             constant DecodePowers &powers          [[buffer(7)]],
                             device const float4 *parts             [[buffer(8)]],
                             device float *logits                   [[buffer(9)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[8][2][32];               // [stream, run]
    uint j0 = tg.x * 32, r0 = tg.y * 8;
    ushort2 at = lane_at(lane);
    uint r = r0 + at.y;
    device const float *row = down + ulong(min(r, q.rows - 1)) * q.inDim;
    auto low = [&](uint k) {
        float4 v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < kHDParts; ++i) v += float4(*(device const packed_float4 *)(row + i * q.rows * q.inDim + k));
        v *= p.scale;
        return v * (1.0f / (1.0f + exp(-v)));
    };
    float4 sums[2];
    decode_walk<W>(low, w, s, q, powers.weights, powers.rows, sg / 2 * p.hidden + j0, sg % 2, 2, ushort(lane), sums);
    part[sg][0][lane] = sums[0];
    part[sg][1][lane] = sums[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.inject && tg.x == 0 && sg == 0 && lane < p.streams)
        for (uint i = r0; i < min(r0 + 8, q.rows); ++i) {
            float d = 0.0f;
            for (uint n = 0; n < p.streams; ++n) d += parts[i * p.streams + n][lane];
            logits[i * p.streams + lane] = d;
        }
    if (sg >= 2 || r >= q.rows) return;
    uint j = j0 + at.x + 16 * sg;
    float4 mix = 0.0f;
    device const float *x = xn + ulong(r) * p.streams * p.hidden + j;
    for (uint n = 0; n < p.streams; ++n) {
        float4 u = decode_total(part + 2 * n, 2, sg, lane);
        mix += 1.0f / (1.0f + exp(-u)) * float4(*(device const packed_float4 *)(x + n * p.hidden));
    }
    *(device packed_float4 *)(mixed + ulong(r) * p.hidden + j) = mix / float(p.streams);
}
#define INSTANTIATE_HC_UP_DECODE(NAME, W, T)                                                                  \
template [[host_name("hc_up_mix_decode_" NAME)]] kernel void hc_up_mix_decode<W>(                             \
    device const float *, device const T *, device const float *, device float *, constant LinearParams &,    \
    constant HyperDecodeParams &, device const ushort *, constant DecodePowers &, device const float4 *,      \
    device float *, uint2, uint, uint);
INSTANTIATE_HC_UP_DECODE("bf16", DecodeBF16, ushort)
INSTANTIATE_HC_UP_DECODE("int4", DecodeInt4, uint)
