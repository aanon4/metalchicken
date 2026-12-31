#pragma METAL fp math_mode(relaxed)
#include "../include/lanes.h"
#include "../include/attend_step.h"

// Slices of generation steps' attention with float32 accuracy: a tile is one
// token's 8 query heads of a KV head, their values rounded to halves in rows
// 0-7 and what that left in rows 8-15 (as include/decode.h). 64 keys at a time:
// a simdgroup multiplies 32 keys by 64 dims of the queries, then keeps some
// heads' softmax so far, then adds the values' products for 32 output dims.
// Weights and queries are split likewise. Another key's larger score scales
// down the sums so far, which stay in registers.

constant uint kStepHeads = 8;
constant float kStepWeights = 16384.0f;     // softmax weights are at most 1: brings them into half's range

typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> StepValueOp;
typedef decltype(metal::declval<thread StepValueOp &>().template get_left_input_cooperative_tensor<half, half, float>()) StepValueRows;
typedef decltype(metal::declval<thread StepValueOp &>().template get_right_input_cooperative_tensor<half, half, float>()) StepValueRegs;
typedef decltype(metal::declval<thread StepValueOp &>()
                     .template get_destination_cooperative_tensor<StepValueRows, StepValueRegs, float>()) StepValueAcc;

// The lane whose lane_at is c.
static inline ushort step_lane(ushort2 c) { return (c.x >> 3 & 1) << 3 | (c.x >> 2 & 1) | (c.y >> 2 & 1) << 4 | (c.y & 3) << 1; }

// Four values as halves and what that left.
struct StepPair { half4 a, b; };

// Four values of a cache row at p: split now, or by whoever stored the row (then
// the second halves lie `width` further on). The same bits.
static inline StepPair step_load(device const float *p, uint) {
    float4 x = *(device const packed_float4 *)p;
    half4 a = half4(x);
    return {a, half4(x - float4(a))};
}
static inline StepPair step_load(device const half *p, uint width) {
    return {*(device const half4 *)p, *(device const half4 *)(p + width)};
}

static inline StepPair step_load(device const char *p, uint) { return {half4(*(device const char4 *)p), half4(0.0h)}; }

// acc += (hi and lo rows) x (four such pairs of the right operand; ONE: they have no second part).
template <bool ONE, typename Op, typename Rows, typename Regs, typename Acc>
static inline void step_product(half4 hi, half4 lo, thread const StepPair *x, thread Acc &acc) {
    Op op; Rows l; Regs w;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 4; ++e) { l[e] = hi[e]; l[4 + e] = lo[e]; }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 16; ++e) w[e] = x[e / 4].a[e % 4];
    op.run(l, w, acc);
    if (ONE) return;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 16; ++e) w[e] = x[e / 4].b[e % 4];
    op.run(l, w, acc);
}

// partO [row, head, slice, HD], partML [row, head, slice, 2]: a slice's
// unnormalised output, its largest score and the sum of its weights.
// KV: float, half for caches of split rows, or char for codes (a key's scale multiplies its
// score, a value's its weight; (key, value) scales [positions, kvHeads] at the sequence's
// `selected`). Grid: (heads / 8, slices, rows) x HD.
template <uint HD, bool LISTED, typename KV>
kernel void qsa_attend_step(device const float *q       [[buffer(0)]],     // [rows, heads, HD], normed and roped
                            constant QSASequence *seqs  [[buffer(1)]],
                            constant uint &count        [[buffer(2)]],
                            device const uint *lists    [[buffer(3)]],
                            device float *partO         [[buffer(4)]],
                            device float *partML        [[buffer(5)]],
                            constant StepAttendParams &p [[buffer(6)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint li  [[thread_index_in_simdgroup]],
                            uint sg  [[simdgroup_index_in_threadgroup]])
{
    constexpr uint RUNS = HD / 64, SGS = HD / 32;
    constexpr bool CODES = sizeof(KV) == 1;
    threadgroup float4 part[RUNS][2][2][32];
    threadgroup float weights[kStepHeads][64], top[kStepHeads], sum[kStepHeads], shrink[kStepHeads];
    uint r = p.firstRow + tg.z;
    uint si = qsa_find_sequence(seqs, count, r);
    if (tg.z >= p.rows || si >= count) return;
    QSASequence s = seqs[si];
    uint pos = s.startPos + r - s.row0;
    StepGroups<LISTED> groups(lists, p, r, pos);
    uint n = groups.number(), step = step_slice_groups(n), first = tg.y * step, end = min(first + step, n);
    if (first >= n) return;

    ushort lane = ushort(li);
    ushort2 at = lane_at(lane);
    uint head = tg.x * kStepHeads, kv = head / (p.heads / p.kvHeads), width = p.kvHeads * HD, stride = CODES ? width : width * (sizeof(float) / sizeof(KV)), run = sg % RUNS, tile = sg / RUNS;
    device const float *qr = q + ulong((r * p.heads + head + at.y) * HD) + at.x;
    device const KV *keys = (device const KV *)s.keys + kv * HD + 64 * run + at.x;
    device const KV *values = (device const KV *)s.values + kv * HD + 32 * sg + at.x;
    if (sg == 0 && lane < kStepHeads) { top[lane] = -INFINITY; sum[lane] = 0.0f; }

    // Each head by a power of two that brings its largest value to [2^10, 2^11).
    float4 m = 0.0f;
    for (uint d = 0; d < HD; d += 16) m = max(m, abs(*(device const packed_float4 *)(qr + d)));
    float largest = max(max(m.x, m.y), max(m.z, m.w));
    largest = max(largest, simd_shuffle_xor(largest, 1));
    largest = max(largest, simd_shuffle_xor(largest, 8));
    float power = largest > 0.0f ? ldexp(1.0f, 10 - ilogb(largest)) : 1.0f, undo = p.scale / power;
    half4 hi[4], lo[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        float4 f = *(device const packed_float4 *)(qr + 64 * run + 16 * i) * power;
        hi[i] = half4(f);
        lo[i] = half4(f - float4(hi[i]));
    }
    StepValueAcc acc;
    xt_clear(acc);
    device const float2 *scales = (device const float2 *)s.selected + kv;
    float widest = 0.0f, fit = 1.0f;     // codes: the values' largest scale so far, the power of two that brings it below 1
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g0 = first; g0 < end; g0 += kStepGroups) {
        // Key 0-63 of these groups: whether the query sees it, and the position to load for it: another
        // that it sees if not (its weight is 0, which only a finite value keeps 0).
        auto seen = [&](uint key) { uint g = g0 + key / 4, j = groups.at(g < end ? g : first) * 4 + key % 4;
                                    return g < end && j <= pos && j >= groups.start; };
        auto position = [&](uint key) { uint g = g0 + key / 4, j = groups.at(g < end ? g : first) * 4 + key % 4;
                                        return ulong(clamp(j, groups.start, pos)); };
        {
            LaneAcc scores;
            xt_clear(scores);
            StepPair k[4][4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                device const KV *kp = keys + position(32 * tile + at.y + 8 * j) * stride;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) k[i][j] = step_load(kp + 16 * i, width);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) step_product<CODES, LaneOp, LaneRows, LaneWeights>(hi[i], lo[i], k[i], scores);
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h) {
                float4 v;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) v[i] = scores[8 * h + i] + scores[8 * h + 4 + i];
                part[run][tile][h][lane] = v * undo;    // by the head's own power, so in the lane that knows it
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float change = 1.0f;
        {
            uint2 key = lane + uint2(0, 32);
            bool2 in = bool2(seen(key.x), seen(key.y));
            float2 ks = 1.0f, vs = 1.0f;
            if (CODES) {
                float2 a = scales[position(key.x) * p.kvHeads], b = scales[position(key.y) * p.kvHeads];
                ks = float2(a.x, b.x);
                widest = max(widest, simd_max(max(a.y, b.y)));
                float now = widest > 0.0f ? ldexp(1.0f, -1 - ilogb(widest)) : 1.0f;
                vs = float2(a.y, b.y) * now;
                change = now / fit;
                fit = now;
            }
            for (uint h = sg; h < kStepHeads; h += SGS) {
                float2 v = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i) {
                    uint from = step_lane(ushort2(key[i] & 12, h));
                    #pragma clang loop unroll(full)
                    for (uint u = 0; u < RUNS; ++u) v[i] += part[u][i][key[i] % 32 / 16][from][key[i] & 3];
                }
                if (CODES) v *= ks;
                v = select(float2(-INFINITY), v, in);
                float was = top[h], now = max(was, simd_max(max(v.x, v.y)));
                float f = was == -INFINITY ? 1.0f : exp(was - now);
                float2 e = select(float2(0.0f), exp(v - now), in);
                float total = simd_sum(e.x) + simd_sum(e.y);
                if (CODES) e *= vs;
                weights[h][key.x] = e.x * kStepWeights;
                weights[h][key.y] = e.y * kStepWeights;
                if (lane == 0) { top[h] = now; shrink[h] = f; sum[h] = sum[h] * f + total; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float f = CODES ? shrink[at.y] * change : shrink[at.y];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; ++i) acc[i] *= f;
            StepPair v[4][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j) {
                    device const KV *vp = values + position(16 * i + at.y + 8 * j) * stride;
                    v[i][j] = step_load(vp, width);
                    v[i][2 + j] = step_load(vp + 16, width);
                }
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                float4 e = *(threadgroup const float4 *)&weights[at.y][16 * i + at.x];
                half4 a = half4(e), b = half4(e - float4(a));
                step_product<CODES, StepValueOp, StepValueRows, StepValueRegs>(a, b, v[i], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ulong slot = ulong(tg.z * p.heads + head) * p.slots + tg.y;
    device float *o = partO + (slot + at.y * p.slots) * HD + 32 * sg + at.x;
    #pragma clang loop unroll(full)
    for (ushort h = 0; h < 2; ++h) {
        float4 v;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) v[i] = acc[8 * h + i] + acc[8 * h + 4 + i];
        *(device packed_float4 *)(o + 16 * h) = v * (CODES ? 1.0f / (kStepWeights * fit) : 1.0f / kStepWeights);
    }
    if (sg == 0 && lane < kStepHeads) {
        slot += lane * p.slots;
        partML[2 * slot] = top[lane];
        partML[2 * slot + 1] = sum[lane];
    }
}

#define INSTANTIATE_ATTEND_STEP(SUFFIX, HD, KV)                                                                         \
template [[host_name("qsa_attend_step_all_" SUFFIX)]] kernel void qsa_attend_step<HD, false, KV>(                   \
    device const float *, constant QSASequence *, constant uint &, device const uint *, device float *,           \
    device float *, constant StepAttendParams &, uint3, uint, uint);                                              \
template [[host_name("qsa_attend_step_listed_" SUFFIX)]] kernel void qsa_attend_step<HD, true, KV>(                 \
    device const float *, constant QSASequence *, constant uint &, device const uint *, device float *,           \
    device float *, constant StepAttendParams &, uint3, uint, uint);

INSTANTIATE_ATTEND_STEP("d64", 64, float)
INSTANTIATE_ATTEND_STEP("d128", 128, float)
INSTANTIATE_ATTEND_STEP("d256", 256, float)
INSTANTIATE_ATTEND_STEP("d64_split", 64, half)
INSTANTIATE_ATTEND_STEP("d128_split", 128, half)
INSTANTIATE_ATTEND_STEP("d256_split", 256, half)
INSTANTIATE_ATTEND_STEP("d64_codes", 64, char)
INSTANTIATE_ATTEND_STEP("d128_codes", 128, char)
INSTANTIATE_ATTEND_STEP("d256_codes", 256, char)
