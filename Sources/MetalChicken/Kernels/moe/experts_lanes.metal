#include "../include/lanes.h"
#include "../include/moe.h"

// ---- prefill: int4 routed experts, operands in registers (include/lanes.h) ------------
//
// The work, buffers and accuracy of moe/experts_tensor.metal, which stages both
// operands in threadgroup memory and remains for other shapes: here inter and
// hidden are multiples of 32 and scale groups at least 32. A simdgroup computes
// 32 outputs of a tile's up to 32 rows; tiles of at most 16 rows do half the
// products. M5 Max, 2026-12-29, Qwen4's shape, ms for all products at 128 /
// 512 / 1024 / 2048 tokens: 1.46 / 2.44 / 3.85 / 6.69 -> 1.09 / 1.84 / 2.97 / 5.11.
// Rounding activations to one half (error 4e-4 instead of 6e-7) or one bfloat
// (3e-3) saved another 11-15% in an earlier version.

constant constexpr uint kLaneOuts = 32, kLaneTileRows = 32;

// ok[lane] = 1 where the registers hold what include/lanes.h assumes.
kernel void moe_lane_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    LaneOp op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    ushort2 c = lane_at(lane);
    bool good = l.get_capacity() == 8 && r.get_capacity() == 16;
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
    LaneAcc a;
    good = good && a.get_capacity() == 16;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a.get_capacity(); ++i) {
        auto first = a.get_multidimensional_index(ushort(i & ~3)), at = a.get_multidimensional_index(i);
        good = good && a.is_valid_element(i) && at[0] == first[0] + i % 4 && at[1] == first[1];
    }
    ok[lane] = good;
}

// h[slot, i] = expert_glu(x[t] . gate_e[i], x[t] . up_e[i]): one simdgroup per
// matrix. Threadgroups (indirect): (inter / 32, tiles) x 64. Gated false
// (moe_up_lanes_*): up only, expert_glu(u, u), each simdgroup 32 of its
// threadgroup's 64 outputs: (ceil(inter / 64), tiles) x 64.
template <bool Gated>
kernel void moe_gate_up_lanes(device const float *x                          [[buffer(0)]],
                              device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                              device const int *slotList                     [[buffer(2)]],
                              device const uint4 *tiles                      [[buffer(3)]],
                              device float *h                                [[buffer(4)]],
                              constant ExpertParams &p                       [[buffer(5)]],
                              device const float *xScale                     [[buffer(6)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 gates[kLaneTileRows * kLaneOuts / 4];
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    uint o0 = Gated ? tg.x * kLaneOuts : (2 * tg.x + sg) * kLaneOuts, n = tile.z, shift = ctz(p.group);
    if (o0 >= p.inter) return;
    device const int *slots = slotList + tile.y;
    auto token = [&](uint r) { return uint(slots[min(r, n - 1)]) / p.topK; };
    auto row = [&](uint r) { return x + ulong(token(r)) * p.hidden; };
    auto scale = [&](uint r) { return xScale[token(r)]; };
    bool gate = !Gated || sg == 0;
    LaneAcc a0, a1;
    float ws = lane_products(row, scale, n, (gate ? e.gate : e.up) + ulong(o0) * (p.hidden / 8),
                             (gate ? e.gateScale : e.upScale) + ulong(o0) * (p.hidden >> shift), p.hidden, shift, lane, a0, a1);
    auto store = [&](uint r, uint o, float4 g, float4 u) {
        float4 v;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) v[j] = expert_glu(e, o0 + o + j, g[j], u[j], p);
        *(device float4 *)(h + ulong(slots[r]) * p.inter + o0 + o) = v;
    };
    if (!Gated) {
        lane_sums(a0, a1, ws, [&](uint r, uint o, float4 v) {
            if (r >= n) return;
            v /= scale(r);
            store(r, o, v, v);
        });
        return;
    }
    if (sg == 0) lane_sums(a0, a1, ws, [&](uint r, uint o, float4 v) { gates[r * kLaneOuts / 4 + o / 4] = v; });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1) lane_sums(a0, a1, ws, [&](uint r, uint o, float4 v) {
        if (r >= n) return;
        float s = scale(r);
        store(r, o, gates[r * kLaneOuts / 4 + o / 4] / s, v / s);
    });
}

// y[slot, o] = h[slot, :] . down_e[o, :] (zeros if not owned). Threadgroups
// (indirect): (any number, tiles) x 64; each computes its share of the
// hidden / 64 output tiles in turn.
kernel void moe_down_lanes_int4(device const float *h                          [[buffer(0)]],
                                device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                                device const int *slotList                     [[buffer(2)]],
                                device const uint4 *tiles                      [[buffer(3)]],
                                device float *y                                [[buffer(4)]],
                                constant ExpertParams &p                       [[buffer(5)]],
                                device const float *hScale                     [[buffer(6)]],
                                uint2 tg    [[threadgroup_position_in_grid]],
                                uint2 grid  [[threadgroups_per_grid]],
                                uint lane   [[thread_index_in_simdgroup]],
                                uint sg     [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    uint n = tile.z, shift = ctz(p.group);
    uint outTiles = (p.hidden + 2 * kLaneOuts - 1) / (2 * kLaneOuts), each = (outTiles + grid.x - 1) / grid.x;
    device const int *slots = slotList + tile.y;
    auto row = [&](uint r) { return h + ulong(slots[min(r, n - 1)]) * p.inter; };
    auto scale = [&](uint r) { return hScale[slots[min(r, n - 1)]]; };
    for (uint q = tg.x * each; q < min((tg.x + 1) * each, outTiles); ++q) {
        uint o0 = (2 * q + sg) * kLaneOuts;
        if (o0 >= p.hidden) return;
        if (e.down == nullptr) {
            for (uint r = 0; r < n; ++r) y[ulong(slots[r]) * p.hidden + o0 + lane] = 0.0f;
            continue;
        }
        LaneAcc a0, a1;
        float ws = lane_products(row, scale, n, e.down + ulong(o0) * (p.inter / 8),
                                 e.downScale + ulong(o0) * (p.inter >> shift), p.inter, shift, lane, a0, a1);
        lane_sums(a0, a1, ws, [&](uint r, uint o, float4 v) {
            if (r >= n) return;
            v /= scale(r);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) v[j] = expert_down(e, o0 + o + j, v[j]);
            *(device float4 *)(y + ulong(slots[r]) * p.hidden + o0 + o) = v;
        });
    }
}

#define INSTANTIATE_LANES(NAME, GATED)                                                                 \
template [[host_name(NAME)]] kernel void moe_gate_up_lanes<GATED>(                                    \
    device const float *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, device const float *, uint2, uint, uint);
INSTANTIATE_LANES("moe_gate_up_lanes_int4", true)
INSTANTIATE_LANES("moe_up_lanes_int4", false)
