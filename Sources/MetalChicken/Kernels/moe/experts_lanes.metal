// Sums may be regrouped by the compiler (Metal's default is more; infinities
// and NaNs still count): 5% faster on M5 Max. The same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/lanes.h"
#include "../include/moe.h"

// ---- prefill: int4 routed experts, operands in registers (include/lanes.h) ------------
//
// The products of moe/experts_tensor.metal, which stages both operands in
// threadgroup memory and remains for other shapes: here inter and hidden are
// multiples of 32 and scale groups at least 32. A simdgroup computes 32
// outputs of a tile's up to 32 rows; tiles of at most 16 rows do half the products.
//
// Between the kernels rows are in 16 bits (read once per 32 outputs, in float32
// they were 4 times the bytes of the 4-bit weights), an expert's side by side
// in slotList's order:
//   x from linear_split_rows: a power of two per row.
//   h a power of two per row that no value can exceed whatever the
//     activations are, from the sums of the expert's weights (LaneBounds): nothing is
//     measured or stored, both kernels work it out (lane_h_scale).
//   y a power of two per 32 values, measured: outputs differ too much in size
//     for one. (XT_HALVES 2: float32, as many bytes as two halves.)
// Where the shared expert is as wide as the others and int4 too, it is one more
// expert that every token picks (`MoEWeights.laneShared`): slots are then
// numbered token * (topK + 1) + k, and p.topK is topK + 1.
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

// What bounds an expert: for its gate, up and down weights the power of two that
// makes every q * scale exact in half (0: none does, each row then has its
// own), and the largest sum of a gate / up row's magnitudes, and its largest length (root of the sum of squares).
struct LaneBounds { float gatePower, upPower, downPower, gateSum, upSum, gateLength, upLength; };

// Of 32 lanes: a matrix's power of two, its rows' largest sum of |q * scale| and largest length, |q| <= 8.
static inline float3 lane_matrix_bounds(device const ushort *s, uint rows, uint cols, uint group, uint lane) {
    uint groups = cols / group;
    float most = 0.0f, least = INFINITY, sum = 0.0f, square = 0.0f;
    for (uint r = lane; r < rows; r += 32) {
        float t = 0.0f, t2 = 0.0f;
        for (uint g = 0; g < groups; ++g) {
            float v = abs(float(bf16(s[ulong(r) * groups + g])));
            t += v;
            t2 += v * v;
            most = max(most, v);
            if (v > 0.0f) least = min(least, v);
        }
        sum = max(sum, t);
        square = max(square, t2);
    }
    most = simd_max(most);
    least = simd_min(least);
    // Largest to [2^11, 2^12); a product has 11 bits, and half none below 2^-24.
    float power = xt_scale(most, 11);
    return float3(most == 0.0f ? 1.0f : isfinite(most) && least * power >= 0x1p-17f ? power : 0.0f, 8.0f * group * simd_max(sum),
                  8.0f * sqrt(float(group) * simd_max(square)));
}

// One simdgroup per expert.
kernel void moe_lane_bounds(device const ExpertPtrs<uint> *experts [[buffer(0)]],
                            device LaneBounds *bounds              [[buffer(1)]],
                            constant ExpertParams &p               [[buffer(2)]],
                            uint i     [[threadgroup_position_in_grid]],
                            uint lane  [[thread_index_in_simdgroup]])
{
    ExpertPtrs<uint> e = experts[i];
    LaneBounds b = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (e.gate != nullptr) {
        float3 g = lane_matrix_bounds(e.gateScale, p.inter, p.hidden, p.group, lane);
        float3 u = lane_matrix_bounds(e.upScale, p.inter, p.hidden, p.group, lane);
        b = {g.x, u.x, lane_matrix_bounds(e.downScale, p.hidden, p.inter, p.group, lane).x, g.y, u.y, g.z, u.z};
    }
    if (lane == 0) bounds[i] = b;
}

// The power of two of an x row's h: |silu(g) u| and |relu(g) u| are at most
// |g| |u|, and |g| the row's largest value (under 2^15 / its power of two)
// times gateSum; or, where that power bounds the row's length (hc_up_mix_tensor's
// rows), at most the two lengths' product: such a bound is ~sqrt(hidden) looser
// for the values, which squared would leave h too few bits. The bound goes to [2^14, 2^15).
static inline float lane_h_scale(float xScale, LaneBounds b, constant ExpertParams &p) {
    float x = 32768.0f / xScale;
    float most = clamp((x * (p.xLength ? b.gateLength : b.gateSum)) * (x * (p.xLength ? b.upLength : b.upSum)), 0x1p-100f, 0x1p100f);
    return as_type<float>((uint(14 + 2 * 127) << 23) - (as_type<uint>(most) & 0x7F800000u));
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
                              device const LaneBounds *bounds                [[buffer(7)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 gates[kLaneTileRows][kLaneOuts / 4];
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    LaneBounds b = bounds[tile.x];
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
                             (gate ? e.gateScale : e.upScale) + ulong(o0) * (p.hidden >> shift), p.hidden, shift,
                             gate ? b.gatePower : b.upPower, lane, a0, a1);
    auto finish = [&](uint r, float4 g0, float4 g1, float4 u0, float4 u1) {
        if (r >= n) return;
        float xs = xScale[uint(slots[r]) / p.topK], s = 1.0f / xs, hs = lane_h_scale(xs, b, p);
        float4 v0, v1;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            v0[j] = expert_glu(e, o0 + at.x + j, g0[j] * s, u0[j] * s, p) * hs;
            v1[j] = expert_glu(e, o0 + at.x + 16 + j, g1[j] * s, u1[j] * s, p) * hs;
        }
        device half *to = h + ulong(tile.y + r) * kXTHalves * p.inter + o0 + at.x;
        half4 h0 = half4(v0), h1 = half4(v1);
        *(device half4 *)to = h0;
        *(device half4 *)(to + 16) = h1;
        if (kXTHalves == 1) return;
        *(device half4 *)(to + p.inter) = half4(v0 - float4(h0));
        *(device half4 *)(to + p.inter + 16) = half4(v1 - float4(h1));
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

// y's powers of two (stored inverted) by 32 values ("segment") first, so that
// the threadgroup that computes a segment for consecutive rows writes
// neighbours: by row, 16 of them wrote into each cache line.
static inline ulong lane_segment(ulong row, uint k, uint rows) { return ulong(k / 32) * rows + row; }

// Stores a row's segment o0 .. o0 + 31 at `to`, of which this lane holds v0 and v1
// as lane_sums gives them. Every lane calls it, live or not.
static inline void lane_store_y(device half *to, device float *inverse, uint o0, ushort2 at, bool live, float4 v0, float4 v1) {
    if (kXTHalves == 2) {
        if (!live) return;
        device float *f = (device float *)to + o0 + at.x;
        *(device float4 *)f = v0;
        *(device float4 *)(f + 16) = v1;
        return;
    }
    float4 a = max(abs(v0), abs(v1));
    float m = max(max(a.x, a.y), max(a.z, a.w));
    m = max(m, simd_shuffle_xor(m, 1));         // the four lanes that share the row
    m = max(m, simd_shuffle_xor(m, 8));
    if (!live) return;
    uint power = as_type<uint>(clamp(m, 0x1p-112f, 0x1p126f)) & 0x7F800000u;      // of m; m goes to [2^14, 2^15)
    float s = as_type<float>((uint(14 + 2 * 127) << 23) - power);
    if (at.x == 0) *inverse = as_type<float>(power - (14u << 23));
    to += o0 + at.x;
    *(device half4 *)to = half4(v0 * s);
    *(device half4 *)(to + 16) = half4(v1 * s);
}

// y[row, o] = h[row, :] . down_e[o, :] (zeros if not owned). Threadgroups
// (indirect): (any number, tiles) x 64; each computes its share of the
// hidden / 64 output tiles in turn.
kernel void moe_down_lanes_int4(device const half *h                           [[buffer(0)]],
                                device const ExpertPtrs<uint> *experts         [[buffer(1)]],
                                device const int *slotList                     [[buffer(2)]],
                                device const uint4 *tiles                      [[buffer(3)]],
                                device half *y                                 [[buffer(4)]],
                                constant ExpertParams &p                       [[buffer(5)]],
                                device const float *xScale                     [[buffer(6)]],
                                device const LaneBounds *bounds                [[buffer(7)]],
                                device float *yInverse                         [[buffer(8)]],
                                uint2 tg    [[threadgroup_position_in_grid]],
                                uint2 grid  [[threadgroups_per_grid]],
                                uint lane   [[thread_index_in_simdgroup]],
                                uint sg     [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    LaneBounds b = bounds[tile.x];
    uint n = tile.z, shift = ctz(p.group), slots = p.tokens * p.topK;
    uint outTiles = (p.hidden + 2 * kLaneOuts - 1) / (2 * kLaneOuts), each = (outTiles + grid.x - 1) / grid.x;
    ushort2 at = lane_at(lane);
    bool owned = e.down != nullptr;
    device const half *rows[4];
    float4 undo;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        ulong from = tile.y + min(uint(at.y + 8 * i), n - 1);
        rows[i] = h + from * kXTHalves * p.inter + at.x;
        undo[i] = 1.0f / lane_h_scale(xScale[uint(slotList[from]) / p.topK], b, p);
    }
    auto load = [&](ushort i, ushort z, uint k) { return *(device const half4 *)(rows[i] + z * p.inter + k); };
    for (uint q = tg.x * each; q < min((tg.x + 1) * each, outTiles); ++q) {
        uint o0 = (2 * q + sg) * kLaneOuts;
        if (o0 >= p.hidden) return;
        LaneAcc a0, a1;
        float ws = 1.0f;
        if (owned) ws = lane_products(load, n, e.down + ulong(o0) * (p.inter / 8), e.downScale + ulong(o0) * (p.inter >> shift),
                                      p.inter, shift, b.downPower, lane, a0, a1);
        else { xt_clear(a0); xt_clear(a1); }
        lane_sums(a0, a1, ws, lane, n, [&](uint r, float4 v0, float4 v1) {
            ulong to = tile.y + min(r, n - 1);
            float s = undo[r / 8];
            lane_store_y(y + to * kXTHalves * p.hidden, yInverse + lane_segment(to, o0, slots), o0, at, r < n, v0 * s, v1 * s);
        });
    }
}

// moe_combine (moe/experts_ref.metal) of moe_down_lanes' rows; slotRow[slot]:
// where a slot's row is. shared.x: 0 no shared expert, 1 its output is in
// `shared`, 2 it is each token's last slot; shared.y: gated.
// Threadgroups: (ceil(hidden / 128), tokens) x 32.
kernel void moe_combine_lanes(device const half *y           [[buffer(0)]],
                              device const float *weights    [[buffer(1)]],
                              device const float *shared     [[buffer(2)]],
                              device float *out              [[buffer(3)]],
                              constant ExpertParams &p       [[buffer(4)]],
                              constant uint2 &sharedMode     [[buffer(5)]],
                              device const float *sharedGate [[buffer(6)]],
                              device const float *yInverse   [[buffer(7)]],
                              device const int *slotRow      [[buffer(8)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint o = 128 * tg.x + 4 * lane, t = tg.y, routed = sharedMode.x == 2 ? p.topK - 1 : p.topK;
    if (o >= p.hidden) return;
    auto slot = [&](uint k) {
        ulong row = slotRow[t * p.topK + k];
        device const half *from = y + row * kXTHalves * p.hidden;
        if (kXTHalves == 2) return *(device const float4 *)((device const float *)from + o);
        return float4(*(device const half4 *)(from + o)) * yInverse[lane_segment(row, o, p.tokens * p.topK)];
    };
    float4 acc = 0.0f;
    for (uint k = 0; k < routed; ++k) acc += weights[t * routed + k] * slot(k);
    if (sharedMode.x != 0) {
        float4 v = sharedMode.x == 2 ? slot(routed) : *(device const float4 *)(shared + ulong(t) * p.hidden + o);
        acc += sharedMode.y ? sigmoid_f(sharedGate[t]) * v : v;
    }
    *(device float4 *)(out + ulong(t) * p.hidden + o) = acc;
}

#define INSTANTIATE_LANES(NAME, GATED)                                                                 \
template [[host_name(NAME)]] kernel void moe_gate_up_lanes<GATED>(                                    \
    device const half *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *,  \
    device half *, constant ExpertParams &, device const float *, device const LaneBounds *, uint2, uint, uint);
INSTANTIATE_LANES("moe_gate_up_lanes_int4", true)
INSTANTIATE_LANES("moe_up_lanes_int4", false)
