// Sums may be regrouped by the compiler (infinities and NaNs still count). The
// same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/int8.h"
#include "../include/moe_lanes.h"
#include "../include/expert_sum.h"

// ---- prefill: int4 routed experts with activations in 8 bits (include/int8.h) ----------
//
// The tiles and slots of moe/experts_lanes.metal (which has the comments), its x, h and
// y as codes: x by int8_rows, a scale per 64 values; h and y here, a scale per 32,
// measured, an expert's rows side by side in slotList's order; h's scales
// after all of its codes. Scale groups of 32.

// h = expert_glu(x . gate, x . up). Threadgroups (indirect): (ceil(inter / 128), tiles) x 256, for
// kGateColumns pieces of 32 outputs side by side, simdgroups 0-3 their gates and 4-7 their ups: they
// share the rows they read (with one piece per threadgroup 10% slower; 8: slower again). Gated false
// (up only, expert_glu(u, u)): (ceil(inter / 64), tiles) x 64.
constant constexpr ushort kGateColumns = 4;

template <bool Gated>
kernel void moe_gate_up_codes(device const char *x                           [[buffer(0)]],
                              device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                              device const int *slotList                     [[buffer(2)]],
                              device const uint4 *tiles                      [[buffer(3)]],
                              device char *h                                 [[buffer(4)]],
                              constant ExpertParams &p                       [[buffer(5)]],
                              device const float *xScales                    [[buffer(6)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 gates[kGateColumns][32][8];       // floats: 3% slower, h 0.2% different
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    ushort column = sg % kGateColumns;
    uint o0 = (Gated ? tg.x * kGateColumns + column : 2 * tg.x + sg) * 32, n = tile.z;
    bool some = o0 < p.inter;                   // without outputs a simdgroup still has to reach the barrier
    if (!Gated && !some) return;
    device const int *slots = slotList + tile.y;
    device float *hScales = (device float *)(h + ulong(p.tokens) * p.topK * p.inter);
    ushort2 at = lane_at(lane);
    uint4 token;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) token[i] = uint(slots[min(uint(at.y + 8 * i), n - 1)]) / p.topK;
    uint4 from = token * p.hidden + 2 * at.x, scaleFrom = token * (p.hidden / 64);
    auto load = [&](ushort i, uint k) { return *(device const uint2 *)(x + (from[i] + k)); };
    auto scale = [&](ushort i, uint k) { return xScales[scaleFrom[i] + k / 64]; };
    bool gate = Gated && sg < kGateColumns;
    device const uint *w = (gate ? e.gate : e.up) + ulong(o0) * (p.hidden / 8);
    device const ushort *s = (gate ? e.gateScale : e.upScale) + ulong(o0) * (p.hidden / 32);
    Int8Sums sums;
    if (!some) {}
    else if (n <= 16) int8_walk<1>(load, scale, w, s, p.hidden, p.hidden, lane, sums);
    else int8_walk<2>(load, scale, w, s, p.hidden, p.hidden, lane, sums);
    if (Gated) {
        if (gate && some) {
            #pragma clang loop unroll(full)
            for (ushort q = 0; q < 4; ++q) {
                gates[column][at.y + 8 * q][at.x / 4] = half4(clamp(int8_four(sums, q, 0), -65504.0f, 65504.0f));
                gates[column][at.y + 8 * q][at.x / 4 + 4] = half4(clamp(int8_four(sums, q, 1), -65504.0f, 65504.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gate || !some) return;
    }
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        uint r = at.y + 8 * q;
        float4 u0 = int8_four(sums, q, 0), u1 = int8_four(sums, q, 1);
        float4 g0 = Gated ? float4(gates[column][r][at.x / 4]) : u0, g1 = Gated ? float4(gates[column][r][at.x / 4 + 4]) : u1, v0, v1;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            v0[j] = expert_glu(e, o0 + at.x + j, g0[j], u0[j], p);
            v1[j] = expert_glu(e, o0 + at.x + 16 + j, g1[j], u1[j], p);
        }
        float4 a = max(abs(v0), abs(v1));
        float m = max(max(a.x, a.y), max(a.z, a.w));
        m = max(m, simd_shuffle_xor(m, 1));     // the four lanes that share the row
        m = max(m, simd_shuffle_xor(m, 8));
        v0 = int8_order(v0, at.x & 4);
        v1 = int8_order(v1, at.x & 4);
        if (r >= n) continue;
        float f = m > 0x1p-100f ? 127.0f / m : 0.0f;
        ulong row = tile.y + r;
        device char *to = h + row * p.inter + o0 + at.x;
        *(device char4 *)to = char4(rint(v0 * f));
        *(device char4 *)(to + 16) = char4(rint(v1 * f));
        if (at.x == 0) hScales[row * (p.inter / 32) + o0 / 32] = m / 127.0f;
    }
}

// y[row, o] = h[row, :] . down_e[o, :] (zeros if not owned), as moe_down_lanes_int4.
// Threadgroups (indirect): (any number, tiles) x 64.
kernel void moe_down_codes_int4(device const char *h                           [[buffer(0)]],
                                device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                                device const int *slotList                     [[buffer(2)]],
                                device const uint4 *tiles                      [[buffer(3)]],
                                device char *y                                 [[buffer(4)]],
                                constant ExpertParams &p                       [[buffer(5)]],
                                device ushort *yScales                         [[buffer(8)]],
                                uint2 tg    [[threadgroup_position_in_grid]],
                                uint2 grid  [[threadgroups_per_grid]],
                                uint lane   [[thread_index_in_simdgroup]],
                                uint sg     [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    uint n = tile.z, slots = p.tokens * p.topK, outTiles = (p.hidden + 63) / 64, each = (outTiles + grid.x - 1) / grid.x;
    device const float *hScales = (device const float *)(h + ulong(slots) * p.inter);
    ushort2 at = lane_at(lane);
    bool owned = e.down != nullptr;
    uint4 row = tile.y + min(at.y + uint4(0, 8, 16, 24), n - 1);
    uint4 from = row * p.inter + 2 * at.x, scaleFrom = row * (p.inter / 32);
    auto load = [&](ushort i, uint k) { return *(device const uint2 *)(h + (from[i] + k)); };
    auto scale = [&](ushort i, uint k) { return hScales[scaleFrom[i] + k / 32]; };
    for (uint q = tg.x * each; q < min((tg.x + 1) * each, outTiles); ++q) {
        uint o0 = (2 * q + sg) * 32;
        if (o0 >= p.hidden) return;
        Int8Sums sums;
        device const uint *w = e.down + ulong(o0) * (p.inter / 8);
        device const ushort *s = e.downScale + ulong(o0) * (p.inter / 32);
        if (!owned) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) sums[i / 16][i % 16] = 0.0f;
        } else if (n <= 16) int8_walk<1>(load, scale, w, s, p.inter, p.inter, lane, sums);
        else int8_walk<2>(load, scale, w, s, p.inter, p.inter, lane, sums);
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < 4; ++c) {
            uint r = at.y + 8 * c;
            float4 v0 = int8_four(sums, c, 0), v1 = int8_four(sums, c, 1), a = max(abs(v0), abs(v1));
            float m = max(max(a.x, a.y), max(a.z, a.w));
            m = max(m, simd_shuffle_xor(m, 1));     // the four lanes that share the row
            m = max(m, simd_shuffle_xor(m, 8));
            if (r >= n) continue;
            bfloat scale = bfloat(m * (1.01f / 127.0f));     // rounded, never less than m / 127
            float f = m > 0x1p-100f ? 1.0f / float(scale) : 0.0f;
            ulong row = tile.y + r;
            device char *to = y + row * p.hidden + o0 + at.x;
            *(device char4 *)to = char4(rint(v0 * f));
            *(device char4 *)(to + 16) = char4(rint(v1 * f));
            if (at.x == 0) yScales[expert_segment(row, o0, slots)] = as_type<ushort>(scale);
        }
    }
}

// out[t] = the experts' rows by their weights, plus the shared expert's: a slot of each token's (p.topK counts
// it), or from `shared`. mode as moe_combine_lanes. Threadgroups: (ceil(hidden / 128), tokens) x 32.
kernel void moe_combine_codes(device const char *y            [[buffer(0)]],
                              device const float *weights     [[buffer(1)]],
                              device const float *shared      [[buffer(2)]],
                              device float *out               [[buffer(3)]],
                              constant ExpertParams &p        [[buffer(4)]],
                              constant uint2 &mode            [[buffer(5)]],
                              device const float *sharedGate  [[buffer(6)]],
                              device const ushort *yScales    [[buffer(7)]],
                              device const int *slotRow       [[buffer(8)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint o = 128 * tg.x + 4 * lane, t = tg.y, last = mode.x == 2 ? 1 : 0;
    if (o >= p.hidden) return;
    ExpertSum e = {y, yScales, slotRow, weights, sharedGate, p.tokens, p.hidden, p.topK - last, last, mode.y};
    float4 sum = expert_sum(e, t, o);
    if (mode.x == 1) {
        float4 v = *(device const float4 *)(shared + ulong(t) * p.hidden + o);
        sum += mode.y ? sigmoid_f(sharedGate[t]) * v : v;
    }
    *(device float4 *)(out + ulong(t) * p.hidden + o) = sum;
}

#define INSTANTIATE_CODES(NAME, GATED)                                                                 \
template [[host_name(NAME)]] kernel void moe_gate_up_codes<GATED>(                                    \
    device const char *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *,  \
    device char *, constant ExpertParams &, device const float *, uint2, uint, uint);
INSTANTIATE_CODES("moe_gate_up_codes_int4", true)
INSTANTIATE_CODES("moe_up_codes_int4", false)
