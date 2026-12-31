// Sums may be regrouped by the compiler (infinities and NaNs still count). The
// same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/int8.h"
#include "../include/moe_lanes.h"

// ---- prefill: int4 routed experts with activations in 8 bits (include/int8.h) ----------
//
// The tiles, slots and y of moe/experts_lanes.metal (which has the comments), its x and
// h as codes: x by int8_rows, a scale per 64 values; h here, a scale per 32,
// measured, an expert's rows side by side in slotList's order and the scales
// after all of its codes. Scale groups of 32.

// h = expert_glu(x . gate, x . up). Threadgroups (indirect): (inter / 32, tiles) x 64, a
// simdgroup per matrix; Gated false (up only, expert_glu(u, u)): (ceil(inter / 64), tiles) x 64.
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
    threadgroup float4 gates[32][8];
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    uint o0 = Gated ? tg.x * 32 : (2 * tg.x + sg) * 32, n = tile.z;
    if (o0 >= p.inter) return;
    device const int *slots = slotList + tile.y;
    device float *hScales = (device float *)(h + ulong(p.tokens) * p.topK * p.inter);
    ushort2 at = lane_at(lane);
    uint4 token;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) token[i] = uint(slots[min(uint(at.y + 8 * i), n - 1)]) / p.topK;
    uint4 from = token * p.hidden + 2 * at.x, scaleFrom = token * (p.hidden / 64);
    auto load = [&](ushort i, uint k) { return *(device const uint2 *)(x + (from[i] + k)); };
    auto scale = [&](ushort i, uint k) { return xScales[scaleFrom[i] + k / 64]; };
    bool gate = Gated && sg == 0;
    device const uint *w = (gate ? e.gate : e.up) + ulong(o0) * (p.hidden / 8);
    device const ushort *s = (gate ? e.gateScale : e.upScale) + ulong(o0) * (p.hidden / 32);
    Int8Sums sums;
    if (n <= 16) int8_walk<1>(load, scale, w, s, p.hidden, p.hidden, lane, sums);
    else int8_walk<2>(load, scale, w, s, p.hidden, p.hidden, lane, sums);
    if (Gated) {
        if (gate) {
            #pragma clang loop unroll(full)
            for (ushort q = 0; q < 4; ++q) {
                gates[at.y + 8 * q][at.x / 4] = int8_four(sums, q, 0);
                gates[at.y + 8 * q][at.x / 4 + 4] = int8_four(sums, q, 1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gate) return;
    }
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        uint r = at.y + 8 * q;
        float4 u0 = int8_four(sums, q, 0), u1 = int8_four(sums, q, 1);
        float4 g0 = Gated ? gates[r][at.x / 4] : u0, g1 = Gated ? gates[r][at.x / 4 + 4] : u1, v0, v1;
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
                                device half *y                                 [[buffer(4)]],
                                constant ExpertParams &p                       [[buffer(5)]],
                                device float *yInverse                         [[buffer(8)]],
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
            ulong to = tile.y + min(r, n - 1);
            lane_store_y(y + to * p.hidden, yInverse + lane_segment(to, o0, slots), o0, at, r < n, int8_four(sums, c, 0), int8_four(sums, c, 1));
        }
    }
}

#define INSTANTIATE_CODES(NAME, GATED)                                                                 \
template [[host_name(NAME)]] kernel void moe_gate_up_codes<GATED>(                                    \
    device const char *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *,  \
    device char *, constant ExpertParams &, device const float *, uint2, uint, uint);
INSTANTIATE_CODES("moe_gate_up_codes_int4", true)
INSTANTIATE_CODES("moe_up_codes_int4", false)
