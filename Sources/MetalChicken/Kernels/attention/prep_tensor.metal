#include "../include/linear_tensor.h"
#include "../include/rows.h"
#include "../include/attend_codes.h"
#include "../include/int8.h"

// What stands between the linears and the products of a prompt chunk's
// attention, written as the split rows the next product reads
// (include/tensor.h) instead of in float32 for linear_split_rows to read again.

struct AttendPrepParams {
    uint qHeads, kHeads;
    uint qStride;        // elements between q's heads in the source (k's: headDim)
    uint ropeDim;        // % 8 == 0
    float eps, offset, attnFactor;
    float splitScale;    // the bound's power of two for q's rows; 0: no split rows
    uint floats;         // 1: q in float32 too
    uint codes;          // 1: q in 8 bits (include/attend_codes.h) in place of split rows, its scales in place of the power
    uint halves;         // 1: qSrc holds halves
};

// One head of one token: its RMS norm and rope (pairs i, i + ropeDim / 2), as
// norm_rows and rope up to rounding, whichever way q is written. Units
// [0, qHeads) are q's heads, the rest k's (kDst may be kSrc). Split rows are
// one head each, hi only (attention/attend_tensor needs kXTHalves 1). Also the
// indexer's queries, without k (kHeads 0; Engine/ChunkIndexer.swift).
// Threadgroups: (qHeads + kHeads, rows) x 32.
template <typename L, uint HD>
kernel void qsa_prep(device const float *qSrc              [[buffer(0)]],
                     device float *qDst                    [[buffer(1)]],
                     device const float *kSrc              [[buffer(2)]],
                     device float *kDst                    [[buffer(3)]],
                     device const typename L::storage *qw  [[buffer(4)]],
                     device const typename L::storage *kw  [[buffer(5)]],
                     device const int *positions           [[buffer(6)]],
                     device const float *invFreq           [[buffer(7)]],
                     device half *split                    [[buffer(8)]],
                     device float *scale                   [[buffer(9)]],
                     constant AttendPrepParams &p          [[buffer(10)]],
                     uint2 tg   [[threadgroup_position_in_grid]],
                     uint lane  [[thread_index_in_simdgroup]])
{
    constexpr uint F = HD / 4, N = (F + 31) / 32;    // values of four: per head, per lane
    threadgroup float4 normed[F];
    bool isQ = tg.x < p.qHeads;
    uint row = isQ ? tg.y * p.qHeads + tg.x : tg.y * p.kHeads + tg.x - p.qHeads;
    bool halves = isQ && p.halves;
    ulong first = ulong(row) * (isQ ? p.qStride : HD) / 4;
    device const float4 *src = (device const float4 *)(isQ ? qSrc : kSrc) + first;
    device const half4 *src16 = (device const half4 *)qSrc + first;
    device const typename L::storage *w = isQ ? qw : kw;
    float4 v[N];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = 32 * i + lane;
        v[i] = at >= F ? 0.0f : halves ? float4(src16[at]) : src[at];
        ss += dot(v[i], v[i]);
    }
    float inv = rsqrt(simd_sum(ss) / float(HD) + p.eps);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = 32 * i + lane;
        if (at < F) normed[at] = v[i] = (v[i] * inv) * (p.offset + L::load4(w, at));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint pairs = p.ropeDim / 8;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = 32 * i + lane;
        if (at < 2 * pairs) {
            bool first = at < pairs;
            float4 other = normed[first ? at + pairs : at - pairs];
            float4 angle = float(positions[tg.y]) * ((device const float4 *)invFreq)[first ? at : at - pairs];
            float4 c = cos(angle) * p.attnFactor, s = sin(angle) * p.attnFactor;
            v[i] = first ? v[i] * c - other * s : v[i] * c + other * s;
        }
        if (at >= F) continue;
        if (!isQ) {
            ((device float4 *)(kDst + ulong(row) * HD))[at] = v[i];
            continue;
        }
        if (p.floats) ((device float4 *)(qDst + ulong(row) * HD))[at] = v[i];
        if (p.splitScale != 0.0f && !p.codes) ((device half4 *)(split + ulong(row) * HD))[at] = half4(v[i] * p.splitScale);
    }
    float unit = p.splitScale;
    if (isQ && p.codes) unit = store_codes<N>(v, (device char4 *)split + ulong(row) * F, F, lane);
    if (isQ && lane == 0 && (p.codes || unit != 0.0f)) scale[row] = unit;
}

struct GateSplitParams { uint width, headDim, gateStride, halves; };   // gateStride: elements between g's heads; halves: x and g hold those

constant constexpr uint kGSGroups = 16;                        // simdgroups per row

// x[r, h, i] sigmoid(g[r, h, i]) as split rows of `width` values:
// mul_sigmoid and linear_split_rows in one pass, the same bits. CODES: in 8 bits instead (include/int8.h),
// for a projection that reads them so: `split` holds the codes, `scale` their scales.
// N: values of four per lane (width at most 2048 N). Threadgroups: rows x 512.
template <uint N, bool CODES>
kernel void qsa_gate_split(device const float *x            [[buffer(0)]],
                           device const float *g            [[buffer(1)]],
                           device half *split               [[buffer(2)]],
                           device float *scale              [[buffer(3)]],
                           device float *sums               [[buffer(4)]],
                           constant GateSplitParams &p      [[buffer(5)]],
                           uint r     [[threadgroup_position_in_grid]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float largest[kGSGroups];
    uint cols = p.width / 4, per = p.headDim / 4;
    ulong x0 = ulong(r) * cols, g0 = ulong(r) * (p.width / p.headDim) * p.gateStride / 4;
    device const float4 *xr = (device const float4 *)x + x0, *gr = (device const float4 *)g + g0;
    device const half4 *xh = (device const half4 *)x + x0, *gh = (device const half4 *)g + g0;
    float4 v[N];
    float m = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = (i * kGSGroups + sg) * 32 + lane;
        v[i] = 0.0f;
        if (at >= cols) continue;
        uint to = at / per * (p.gateStride / 4) + at % per;
        float4 b = p.halves ? float4(gh[to]) : gr[to];
        v[i] = (p.halves ? float4(xh[at]) : xr[at]) * (1.0f / (1.0f + exp(-b)));
        float4 a = abs(v[i]);
        m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
    }
    if (CODES) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i)
            int8_store(v[i], (i * kGSGroups + sg) * 32 + lane, p.width, 1.0f, (device char4 *)split + ulong(r) * cols,
                       scale + ulong(r) * (p.width / 64), lane);
        return;
    }
    m = simd_max(m);
    if (lane == 0) largest[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < kGSGroups; ++s) m = max(m, largest[s]);
    float sc = xt_scale(m, 14);
    if (sg == 0 && lane == 0) scale[r] = sc;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i)
        xl_store_split(v[i] * sc, (i * kGSGroups + sg) * 32 + lane, r, p.width, lane, split, sums);
}

#define INSTANTIATE_QSA_PREP(SUFFIX, L, T, HD)                                                              \
template [[host_name("qsa_prep_" SUFFIX)]] kernel void qsa_prep<L, HD>(                                    \
    device const float *, device float *, device const float *, device float *, device const T *,         \
    device const T *, device const int *, device const float *, device half *, device float *,            \
    constant AttendPrepParams &, uint2, uint);
INSTANTIATE_QSA_PREP("d32_f32", LoadF32, float, 32)
INSTANTIATE_QSA_PREP("d32_bf16", LoadBF16, ushort, 32)
INSTANTIATE_QSA_PREP("d64_f32", LoadF32, float, 64)
INSTANTIATE_QSA_PREP("d128_f32", LoadF32, float, 128)
INSTANTIATE_QSA_PREP("d256_f32", LoadF32, float, 256)
INSTANTIATE_QSA_PREP("d64_bf16", LoadBF16, ushort, 64)
INSTANTIATE_QSA_PREP("d128_bf16", LoadBF16, ushort, 128)
INSTANTIATE_QSA_PREP("d256_bf16", LoadBF16, ushort, 256)

#define INSTANTIATE_GATE_SPLIT(NAME, N, CODES)                                                             \
template [[host_name(NAME)]] kernel void qsa_gate_split<N, CODES>(                                        \
    device const float *, device const float *, device half *, device float *, device float *,            \
    constant GateSplitParams &, uint, uint, uint);
INSTANTIATE_GATE_SPLIT("qsa_gate_split_n1", 1, false)
INSTANTIATE_GATE_SPLIT("qsa_gate_split_n2", 2, false)
INSTANTIATE_GATE_SPLIT("qsa_gate_split_n4", 4, false)
INSTANTIATE_GATE_SPLIT("qsa_gate_codes_n1", 1, true)
INSTANTIATE_GATE_SPLIT("qsa_gate_codes_n2", 2, true)
INSTANTIATE_GATE_SPLIT("qsa_gate_codes_n4", 4, true)
