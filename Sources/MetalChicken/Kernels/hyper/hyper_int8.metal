// Sums may be regrouped by the compiler (infinities and NaNs still count). The
// same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/hyper_codes.h"
#include "../include/linear_tensor.h"
#include "../include/hyper.h"
#include "../include/expert_sum.h"

// Hyper-connection reads of prompt chunks in 8 bits (`numerics.hyperBits` 8): the normed
// streams, the down projection's result and both projections' weights as int8, the
// streams themselves in BF16 (rows of their own, `HybridScratch.streams16`).
// hc_norm_int8, hc_down_int8, hc_up_mix_int8 instead of hyper_tensor.metal's four.
// Large chunks run at the speed of memory: a row's 32 KB of streams were read
// and written for every block, its 16 KB of normed halves written and read twice.
// Learnt from Splash 1.9.2 (github.com/incoai/splash).

constant constexpr uint kHIThreads = 512;            // per row of hc_norm_int8
constant constexpr uint kHILow = 32;                 // values of the down projection's result per scale

struct HyperInt8Params {
    uint rows, hidden, streams, rank;
    uint write;      // 1: the last block's output goes into the streams first
    uint inject;     // 1: the row's inject logits
    float eps, offset;
    uint mixed;      // hc_up_mix_int8: 1: the result in float32; not 0: as split rows ...
    float splitScale;// ... with this power of two
};

// One row: [the last block's output into the streams], each stream's RMS
// norm times the norm's weights as codes (a scale per 64 values, the norm's factor in it), and the
// inject logits. N: values of four per thread (streams * hidden = 4 * 512 * N at most).
// y(i): values 4 i .. 4 i + 3 of that output. Threadgroups: rows x 512.
template <uint N, typename Output>
static inline void hi_norm(device ushort *streams, Output y, device float *logits, device const ushort *norm, device const ushort *wi,
                           device char4 *codes, device float *scales, constant HyperInt8Params &p, threadgroup float4 *squares,
                           threadgroup float4x4 *dots, uint r, uint tid, uint sg, uint lane)
{
    uint width = p.streams * p.hidden, hidden4 = p.hidden / 4;
    device ushort4 *x = (device ushort4 *)(streams + ulong(r) * width);
    float4 old = 0.0f;
    if (p.write)
        for (uint s = 0; s < p.streams; ++s) old[s] = 2.0f * sigmoid_f(logits[r * p.streams + s] / float(p.streams));
    float4 v[N], ss = 0.0f;
    float4x4 d = float4x4(0.0f);                      // [stream][logit]
    uint stream[N], have = ~0u;
    float4 output = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHIThreads + tid;
        stream[i] = at / hidden4;
        v[i] = 0.0f;
        if (at >= width / 4) continue;
        v[i] = bf16x4((device const ushort *)(x + at));
        if (p.write) {
            if (at % hidden4 != have) {               // (the streams' same place often is one thread's)
                have = at % hidden4;
                output = y(have);
            }
            bfloat4 fresh = bfloat4(v[i] + output * old[stream[i]]);
            x[at] = as_type<ushort4>(fresh);
            v[i] = float4(fresh);
        }
        ss[stream[i]] += dot(v[i], v[i]);
        v[i] *= p.offset + bf16x4(norm + at * 4);
        if (p.inject)
            for (uint j = 0; j < p.streams; ++j) d[stream[i]][j] += dot(bf16x4(wi + j * width + at * 4), v[i]);
    }
    ss = simd_sum(ss);
    for (uint s = 0; s < 4; ++s) d[s] = simd_sum(d[s]);
    if (lane == 0) {
        squares[sg] = ss;
        dots[sg] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = squares[0];
    for (uint i = 1; i < kHIThreads / 32; ++i) ss += squares[i];
    float4 rms = rsqrt(ss / float(p.hidden) + p.eps);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHIThreads + tid;
        float m;
        char4 c = hc_code<kHCGroup / 4>(v[i], m);
        if (at >= width / 4) continue;
        codes[ulong(r) * (width / 4) + at] = c;
        if (lane % (kHCGroup / 4) == 0) scales[(ulong(r) * width + at * 4) / kHCGroup] = m / 127.0f * rms[stream[i]];
    }
    if (!p.inject || tid >= p.streams) return;
    float t = 0.0f;
    for (uint s = 0; s < p.streams; ++s)
        for (uint i = 0; i < kHIThreads / 32; ++i) t += dots[i][s][tid] * rms[s];
    logits[r * p.streams + tid] = t;
}

template <uint N>
kernel void hc_norm_int8(device ushort *streams             [[buffer(0)]],
                         device const float *y              [[buffer(1)]],
                         device float *logits               [[buffer(2)]],
                         device const ushort *norm          [[buffer(3)]],
                         device const ushort *wi            [[buffer(4)]],
                         device char4 *codes                [[buffer(5)]],
                         device float *scales               [[buffer(6)]],
                         constant HyperInt8Params &p        [[buffer(7)]],
                         uint r     [[threadgroup_position_in_grid]],
                         uint tid   [[thread_index_in_threadgroup]],
                         uint sg    [[simdgroup_index_in_threadgroup]],
                         uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 squares[kHIThreads / 32];
    threadgroup float4x4 dots[kHIThreads / 32];
    device const float4 *row = (device const float4 *)y + ulong(r) * (p.hidden / 4);
    hi_norm<N>(streams, [&](uint i) { return row[i]; }, logits, norm, wi, codes, scales, p, squares, dots, r, tid, sg, lane);
}

// The same where the last block's output is still the experts' rows: moe_combine_codes and
// hc_norm_int8 in one, without 16 KB per row written and read back.
template <uint N>
kernel void hc_norm_experts(device ushort *streams             [[buffer(0)]],
                            device const char *y               [[buffer(1)]],
                            device float *logits               [[buffer(2)]],
                            device const ushort *norm          [[buffer(3)]],
                            device const ushort *wi            [[buffer(4)]],
                            device char4 *codes                [[buffer(5)]],
                            device float *scales               [[buffer(6)]],
                            constant HyperInt8Params &p        [[buffer(7)]],
                            device const ushort *yScales       [[buffer(8)]],
                            device const int *slotRow          [[buffer(9)]],
                            device const float *weights        [[buffer(10)]],
                            device const float *sharedGate     [[buffer(11)]],
                            constant uint3 &slots              [[buffer(12)]],   // routed, shared, gated: ExpertSum
                            uint r     [[threadgroup_position_in_grid]],
                            uint tid   [[thread_index_in_threadgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]],
                            uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 squares[kHIThreads / 32];
    threadgroup float4x4 dots[kHIThreads / 32];
    ExpertSum e = {y, yScales, slotRow, weights, sharedGate, p.rows, p.hidden, slots.x, slots.y, slots.z};
    hi_norm<N>(streams, [&](uint i) { return expert_sum(e, r, 4 * i); }, logits, norm, wi, codes, scales, p, squares, dots, r, tid, sg, lane);
}

// low = silu(factor * normed . down) as codes, a scale per 32. k in RUNS runs, a simdgroup each,
// added in order: other bits for other RUNS. Always 32 rows a tile: `low` has room for as many.
// Threadgroups: (rank / 32, ceil(rows / 32)) x 32 * RUNS.
template <uint RUNS>
kernel void hc_down_int8(device const char *x               [[buffer(0)]],
                         device const float *xs             [[buffer(1)]],
                         device const uint *w               [[buffer(2)]],
                         device const ushort *ws            [[buffer(3)]],
                         device char *low                   [[buffer(4)]],
                         device float *lows                 [[buffer(5)]],
                         constant HyperInt8Params &p        [[buffer(6)]],
                         uint2 tg    [[threadgroup_position_in_grid]],
                         uint sg     [[simdgroup_index_in_threadgroup]],
                         uint lane   [[thread_index_in_simdgroup]])
{
    threadgroup float4x4 part[RUNS][2][32];
    ushort2 at = lane_at(lane);
    uint width = p.streams * p.hidden, tiles = width / kHCGroup, r0 = min(tg.y * 32, max(p.rows, 32u) - 32);
    Int8Sums sums;
    hc_codes_walk<64>(x + ulong(r0 + at.y) * width + at.x, width, xs + ulong(r0 + at.y) * tiles, tiles, w + tg.x * tiles * 512,
                      ws + tg.x * tiles * 32, sg * tiles / RUNS, (sg + 1) * tiles / RUNS, lane, sums);
    float4 v[4][2];
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q)
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) v[q][h] = int8_four(sums, q, h);
    if (RUNS > 1) {
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) part[sg][h][lane] = float4x4(v[0][h], v[1][h], v[2][h], v[3][h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            float4x4 t = part[0][h][lane];
            #pragma clang loop unroll(full)
            for (uint i = 1; i < RUNS; ++i) t += part[i][h][lane];
            #pragma clang loop unroll(full)
            for (ushort q = 0; q < 4; ++q) v[q][h] = t[q];
        }
    }
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        uint r = r0 + at.y + 8 * q;
        float4 a = v[q][0] / float(p.streams), b = v[q][1] / float(p.streams);
        a = a * (1.0f / (1.0f + exp(-a)));
        b = b * (1.0f / (1.0f + exp(-b)));
        float4 c = max(abs(a), abs(b));
        float m = max(max(c.x, c.y), max(c.z, c.w));
        m = max(m, simd_shuffle_xor(m, 1));          // the four lanes of a row
        m = max(m, simd_shuffle_xor(m, 8));
        float f = m > 0.0f ? 127.0f / m : 0.0f;
        *(device char4 *)(low + r * p.rank + tg.x * 32 + at.x) = char4(rint(a * f));
        *(device char4 *)(low + r * p.rank + tg.x * 32 + at.x + 16) = char4(rint(b * f));
        if (at.x == 0) lows[r * (p.rank / kHILow) + tg.x] = m / 127.0f;
    }
}

// mixed[r, j] = mean over s of sigmoid(low[r] . up[s * h + j]) * normed[r, s * h + j].
// One simdgroup per stream. Threadgroups: (hidden / 32, ceil(rows / 32)) x 32 * streams.
kernel void hc_up_mix_int8(device const char *low           [[buffer(0)]],
                           device const float *lows         [[buffer(1)]],
                           device const uint *w             [[buffer(2)]],
                           device const ushort *ws          [[buffer(3)]],
                           device const char *x             [[buffer(4)]],
                           device const float *xs           [[buffer(5)]],
                           device float *mixed              [[buffer(6)]],
                           device half *split               [[buffer(7)]],
                           device float *splitScale         [[buffer(8)]],
                           device float *splitSums          [[buffer(9)]],
                           constant HyperInt8Params &p      [[buffer(10)]],
                           uint2 tg    [[threadgroup_position_in_grid]],
                           uint sg     [[simdgroup_index_in_threadgroup]],
                           uint lane   [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[4][32][8];
    ushort2 at = lane_at(lane);
    uint tiles = p.rank / kHCGroup, width = p.streams * p.hidden, j0 = tg.x * 32, o0 = sg * p.hidden + j0;
    uint r0 = min(tg.y * 32, max(p.rows, 32u) - 32), t0 = o0 / 32 * tiles;
    Int8Sums sums;
    hc_codes_walk<32>(low + (r0 + at.y) * p.rank + at.x, p.rank, lows + (r0 + at.y) * (p.rank / kHILow), p.rank / kHILow,
                      w + t0 * 512, ws + t0 * 32, 0, tiles, lane, sums);
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        ulong r = r0 + at.y + 8 * q;
        float s = xs[r * (width / kHCGroup) + o0 / kHCGroup];
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            float4 u = int8_four(sums, q, h);
            part[sg][at.y + 8 * q][at.x / 4 + 4 * h] = float4(*(device const char4 *)(x + r * width + o0 + at.x + 16 * h)) * s / (1.0f + exp(-u));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32 + lane; i < 256; i += p.streams * 32) {
        uint r = r0 + i / 8;
        if (r >= p.rows) break;
        float4 v = part[0][i / 8][i % 8];
        for (uint s = 1; s < p.streams; ++s) v += part[s][i / 8][i % 8];
        v = v / float(p.streams);
        uint c = j0 / 4 + i % 8;
        if (p.mixed) ((device float4 *)(mixed + ulong(r) * p.hidden))[c] = v;
        if (p.splitScale == 0.0f) continue;
        xl_store_split(v * p.splitScale, c, r, p.hidden, lane, split, splitSums);
        if (c == 0) splitScale[r] = p.splitScale;
    }
}

// streams[t, s*h + j] = x[t, j], in BF16. Grid: (streams * hidden, tokens).
kernel void hc_expand_bf16(device const float *x [[buffer(0)]], device bfloat *streams [[buffer(1)]], constant HyperParams &p [[buffer(2)]],
                           uint2 at [[thread_position_in_grid]])
{
    streams[at.y * p.streams * p.hidden + at.x] = bfloat(x[at.y * p.hidden + at.x % p.hidden]);
}

// Rows of streams between float32 and BF16. Threads: values.
kernel void hc_to_bf16(device const float *x [[buffer(0)]], device bfloat *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = bfloat(x[i]); }
kernel void hc_from_bf16(device const bfloat *x [[buffer(0)]], device float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = float(x[i]); }

#define INSTANTIATE_HC_NORM_INT8(NAME, N)                                                                         \
template [[host_name("hc_norm_int8_" NAME)]] kernel void hc_norm_int8<N>(                                        \
    device ushort *, device const float *, device float *, device const ushort *, device const ushort *,         \
    device char4 *, device float *, constant HyperInt8Params &, uint, uint, uint, uint);                          \
template [[host_name("hc_norm_experts_" NAME)]] kernel void hc_norm_experts<N>(                                  \
    device ushort *, device const char *, device float *, device const ushort *, device const ushort *,          \
    device char4 *, device float *, constant HyperInt8Params &, device const ushort *, device const int *,       \
    device const float *, device const float *, constant uint3 &, uint, uint, uint, uint);
INSTANTIATE_HC_NORM_INT8("n1", 1)
INSTANTIATE_HC_NORM_INT8("n4", 4)
INSTANTIATE_HC_NORM_INT8("n8", 8)

#define INSTANTIATE_HC_DOWN_INT8(NAME, RUNS)                                                                      \
template [[host_name("hc_down_int8_" NAME)]] kernel void hc_down_int8<RUNS>(                                     \
    device const char *, device const float *, device const uint *, device const ushort *, device char *,       \
    device float *, constant HyperInt8Params &, uint2, uint, uint);
INSTANTIATE_HC_DOWN_INT8("r1", 1)
INSTANTIATE_HC_DOWN_INT8("r4", 4)
