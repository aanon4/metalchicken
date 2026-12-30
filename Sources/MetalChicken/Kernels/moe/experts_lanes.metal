#include "../include/lanes.h"
#include "../include/moe.h"

// ---- prefill: int4 routed experts, operands in registers (include/lanes.h) ------------
//
// The products of moe/experts_tensor.metal, which stages both operands in
// threadgroup memory and remains for other shapes: here inter and hidden are
// multiples of 32 and scale groups at least 32. A simdgroup computes 32
// outputs of a tile's up to 32 rows; tiles of at most 16 rows do half the products.
//
// Everything between the kernels is in 16 bits (planes and powers of two of
// include/tensor.h): x from linear_split_rows (powers of two per row); h and
// y a power of two per 32 values, the rows of an expert side by side in
// slotList's order. A tile's rows are read once per 32 outputs, so in float32
// they were 4 times the bytes of the 4-bit weights. M5 Max, 2026-12-29, Qwen4's
// shape and choices, ms per layer with worklist and sum at 512 / 2048 tokens:
// float32 1.47 / 4.36, now 1.22 / 3.34.
//
// Weights already in the cache would make it 0.99 / 3.17 (the products, their
// latency, half empty tiles). Weights stored in blocks of 32 rows x 32
// values, in the order a tile reads them, with one block loaded ahead: 1.08 /
// 3.17; one-token steps the same (they read at the memory's limit).
// Reading whole lines of the published order into threadgroup memory helped
// only experts with one tile (11-14%), into registers spilled; short tiles
// computing gate and up in one simdgroup, tiles in another order and wider
// threadgroups: no gain.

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
        auto at = a.get_multidimensional_index(i);
        good = good && a.is_valid_element(i) && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    ok[lane] = good;
}

// h[row, i] = expert_glu(x[t] . gate_e[i], x[t] . up_e[i]) for the slots
// slotList[row]: one simdgroup per matrix. Threadgroups (indirect): (inter / 32, tiles) x 64. Gated false
// (moe_up_lanes_*): up only, expert_glu(u, u), each simdgroup 32 of its
// threadgroup's 64 outputs: (ceil(inter / 64), tiles) x 64.
template <bool Gated>
kernel void moe_gate_up_lanes(device const half *x                           [[buffer(0)]],
                              device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                              device const int *slotList                     [[buffer(2)]],
                              device const uint4 *tiles                      [[buffer(3)]],
                              device half *h                                 [[buffer(4)]],
                              constant ExpertParams &p                       [[buffer(5)]],
                              device const float *xScale                     [[buffer(6)]],
                              device float *hScale                           [[buffer(7)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 gates[kLaneTileRows][kLaneOuts / 4];
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    uint o0 = Gated ? tg.x * kLaneOuts : (2 * tg.x + sg) * kLaneOuts, n = tile.z, shift = ctz(p.group);
    if (o0 >= p.inter) return;
    device const int *slots = slotList + tile.y;
    ushort2 at = lane_at(lane);
    device const half *rows[4];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i)
        rows[i] = x + ulong(uint(slots[min(uint(at.y + 8 * i), n - 1)]) / p.topK) * kXTHalves * p.hidden + at.x;
    auto load = [&](ushort i, ushort z, uint k) { return *(device const half4 *)(rows[i] + z * p.hidden + k); };
    bool gate = !Gated || sg == 0;
    LaneAcc a0, a1;
    float ws = lane_products(load, n, (gate ? e.gate : e.up) + ulong(o0) * (p.hidden / 8),
                             (gate ? e.gateScale : e.upScale) + ulong(o0) * (p.hidden >> shift), p.hidden, shift, lane, a0, a1);
    auto finish = [&](uint r, float4 g0, float4 g1, float4 u0, float4 u1) {
        float4 v0 = 0.0f, v1 = 0.0f;
        bool live = r < n;
        ulong to = tile.y + min(r, n - 1);
        if (live) {
            float s = 1.0f / xScale[uint(slots[r]) / p.topK];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                v0[j] = expert_glu(e, o0 + at.x + j, g0[j] * s, u0[j] * s, p);
                v1[j] = expert_glu(e, o0 + at.x + 16 + j, g1[j] * s, u1[j] * s, p);
            }
        }
        lane_store(h + to * kXTHalves * p.inter, hScale + lane_segment(to, o0, p.tokens * p.topK), p.inter, o0, lane, live, v0, v1);
    };
    if (!Gated) {
        lane_sums(a0, a1, ws, lane, n, [&](uint r, float4 v0, float4 v1) { finish(r, v0, v1, v0, v1); });
        return;
    }
    if (sg == 0) lane_sums(a0, a1, ws, lane, n, [&](uint r, float4 v0, float4 v1) {
        gates[r][at.x / 4] = v0;
        gates[r][at.x / 4 + 4] = v1;
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1) lane_sums(a0, a1, ws, lane, n, [&](uint r, float4 v0, float4 v1) {
        finish(r, gates[r][at.x / 4], gates[r][at.x / 4 + 4], v0, v1);
    });
}

// y[row, o] = h[row, :] . down_e[o, :] (zeros if not owned). Threadgroups
// (indirect): (any number, tiles) x 64; each computes its share of the
// hidden / 64 output tiles in turn.
kernel void moe_down_lanes_int4(device const half *h                           [[buffer(0)]],
                                device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                                device const uint4 *tiles                      [[buffer(3)]],
                                device half *y                                 [[buffer(4)]],
                                constant ExpertParams &p                       [[buffer(5)]],
                                device const float *hScale                     [[buffer(6)]],
                                device float *yScale                           [[buffer(7)]],
                                uint2 tg    [[threadgroup_position_in_grid]],
                                uint2 grid  [[threadgroups_per_grid]],
                                uint lane   [[thread_index_in_simdgroup]],
                                uint sg     [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    uint n = tile.z, shift = ctz(p.group), slots = p.tokens * p.topK;
    uint outTiles = (p.hidden + 2 * kLaneOuts - 1) / (2 * kLaneOuts), each = (outTiles + grid.x - 1) / grid.x;
    ushort2 at = lane_at(lane);
    bool owned = e.down != nullptr;
    // One power of two per row: that of its largest segment.
    float mine = INFINITY;
    if (owned) for (uint k = 0; k < p.inter; k += 32) mine = min(mine, hScale[lane_segment(tile.y + min(lane, n - 1), k, slots)]);
    device const half *rows[4];
    device const float *segments[4];
    float4 s;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        uint r = at.y + 8 * i;
        ulong from = tile.y + min(r, n - 1);
        rows[i] = h + from * kXTHalves * p.inter + at.x;
        segments[i] = hScale + from;
        s[i] = simd_shuffle(mine, ushort(r));
    }
    auto load = [&](ushort i, ushort z, uint k) {
        return *(device const half4 *)(rows[i] + z * p.inter + k) * half(s[i] / segments[i][k / 32 * slots]);
    };
    for (uint q = tg.x * each; q < min((tg.x + 1) * each, outTiles); ++q) {
        uint o0 = (2 * q + sg) * kLaneOuts;
        if (o0 >= p.hidden) return;
        LaneAcc a0, a1;
        float ws = 1.0f;
        if (owned) ws = lane_products(load, n, e.down + ulong(o0) * (p.inter / 8), e.downScale + ulong(o0) * (p.inter >> shift),
                                      p.inter, shift, lane, a0, a1);
        else { xt_clear(a0); xt_clear(a1); }
        lane_sums(a0, a1, ws, lane, n, [&](uint r, float4 v0, float4 v1) {
            bool live = r < n;
            ulong to = tile.y + min(r, n - 1);
            if (owned) {
                float t = 1.0f / s[r / 8];
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) {
                    v0[j] = expert_down(e, o0 + at.x + j, v0[j] * t);
                    v1[j] = expert_down(e, o0 + at.x + 16 + j, v1[j] * t);
                }
            }
            lane_store(y + to * kXTHalves * p.hidden, yScale + lane_segment(to, o0, slots), p.hidden, o0, lane, live, v0, v1);
        });
    }
}

// moe_combine (moe/experts_ref.metal) of moe_down_lanes' rows; slotRow[slot]:
// where a slot's row is. Threadgroups: (ceil(hidden / 128), tokens) x 32.
kernel void moe_combine_lanes(device const half *y           [[buffer(0)]],
                              device const float *weights    [[buffer(1)]],
                              device const float *shared     [[buffer(2)]],
                              device float *out              [[buffer(3)]],
                              constant ExpertParams &p       [[buffer(4)]],
                              constant uint2 &sharedMode     [[buffer(5)]],
                              device const float *sharedGate [[buffer(6)]],
                              device const float *yScale     [[buffer(7)]],
                              device const int *slotRow      [[buffer(8)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint o = 128 * tg.x + 4 * lane, t = tg.y;
    if (o >= p.hidden) return;
    float4 acc = 0.0f;
    for (uint k = 0; k < p.topK; ++k) {
        ulong row = slotRow[t * p.topK + k];
        device const half *from = y + row * kXTHalves * p.hidden + o;
        float4 v = float4(*(device const half4 *)from);
        if (kXTHalves == 2) v += float4(*(device const half4 *)(from + p.hidden));
        acc += weights[t * p.topK + k] * (v / yScale[lane_segment(row, o, p.tokens * p.topK)]);
    }
    if (sharedMode.x) {
        float4 v = *(device const float4 *)(shared + ulong(t) * p.hidden + o);
        acc += sharedMode.y ? sigmoid_f(sharedGate[t]) * v : v;
    }
    *(device float4 *)(out + ulong(t) * p.hidden + o) = acc;
}

#define INSTANTIATE_LANES(NAME, GATED)                                                                 \
template [[host_name(NAME)]] kernel void moe_gate_up_lanes<GATED>(                                    \
    device const half *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *,  \
    device half *, constant ExpertParams &, device const float *, device float *, uint2, uint, uint);
INSTANTIATE_LANES("moe_gate_up_lanes_int4", true)
INSTANTIATE_LANES("moe_up_lanes_int4", false)
