#include "../include/lanes.h"
#include "../include/attention.h"

// General attention of prompt chunks on the neural accelerators, scores,
// softmax and output in one kernel (Engine/AttentionTensor.swift).
//
// A tile is as many consecutive tokens as give 32 rows with all query heads of
// one KV head (Qwen4: 4 tokens x 8 heads). It walks its keys in blocks of 4,
// with an indexer only the blocks that one of its few tokens picked
// (`qsa_tile_blocks`), and keeps an online softmax: `ref`, the largest score so
// far; weights exp(s - ref) as halves in threadgroup memory; the output's sums,
// scaled down when a step raises ref, in registers. So scores never go through
// device memory. (The design is Splash's, github.com/incoai/splash; the code is ours.)
//
// The accelerators take 16-bit operands: queries are rounded to halves by
// linear_split_rows, keys and values as they are loaded, or already in a cache of
// split rows, which is half the reading and the same bits (11 bits; they must be
// below 65504, and are far below it in every model here). numerics.tensorHalves 1
// only: with 2 the float32 kernels of attention/whole.metal run.
//
// A row's bits depend on the chunk it is in (its tile's keys make up the
// steps), not on other sequences or on the launch.

typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> AttendOp;     // as LaneOp, its right operand [k][output]
typedef decltype(metal::declval<thread AttendOp &>().template get_left_input_cooperative_tensor<half, half, float>()) AttendRows;
typedef decltype(metal::declval<thread AttendOp &>().template get_right_input_cooperative_tensor<half, half, float>()) AttendValues;
typedef decltype(metal::declval<thread AttendOp &>()
                     .template get_destination_cooperative_tensor<AttendRows, AttendValues, float>()) AttendAcc;

constant constexpr uint kAttendRows = 32;     // rows of a tile (Ops.attendRows)
constant constexpr uint kAttendBlock = 4;     // keys per block (Ops.attendBlock)

struct AttendParams {
    uint tokens;
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;       // position of token 0
    uint hasIndexer;     // 0: every earlier position; 1: `lists`
    uint groups;         // row width of `selected`
    uint tileTokens;     // at most 8 with an indexer
    uint listStride;     // uints per tile's list
    uint window;         // 0: none
    uint sinks;
    float scale;
};

// Whether this GPU spreads AttendOp's operands over the lanes as these
// kernels assume (as moe_lane_layout): a lane holds outputs x .. x + 3 and x + 16
// .. x + 19 of k = y and y + 8, from (x, y) = lane_at(lane).
kernel void qsa_attend_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    AttendOp op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    AttendAcc a;
    ushort2 c = lane_at(lane);
    bool good = l.get_capacity() == 8 && r.get_capacity() == 16 && a.get_capacity() == 16;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < l.get_capacity(); ++i) {
        auto at = l.get_multidimensional_index(i);
        good = good && at[0] == c.x + i % 4 && at[1] == c.y + 8 * (i / 4);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < r.get_capacity(); ++i) {
        auto at = r.get_multidimensional_index(i);
        good = good && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a.get_capacity(); ++i) {
        auto at = a.get_multidimensional_index(i);
        good = good && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    ok[lane] = good;
}

// lists[tile] = count, then per block that some token of the tile sees, in
// order, block << 8 | a bit per token that does (indexer groups of 4 keys; the
// groups a token has not completed are seen). Grid: tiles x 32.
kernel void qsa_tile_blocks(device const uchar *selected [[buffer(0)]],
                            device uint *lists           [[buffer(1)]],
                            constant AttendParams &p     [[buffer(2)]],
                            uint tile  [[threadgroup_position_in_grid]],
                            uint lane  [[thread_index_in_simdgroup]])
{
    uint t0 = tile * p.tileTokens, t1 = min(t0 + p.tileTokens, p.tokens);
    uint blocks = (p.startPos + t1 - 1) / kAttendBlock + 1, n = 0;
    device uint *list = lists + ulong(tile) * p.listStride;
    for (uint base = 0; base < blocks; base += 128) {
        uint4 b = base + 4 * lane + uint4(0, 1, 2, 3), mask = 0;
        for (uint t = t0; t < t1; ++t) {
            uint pos = p.startPos + t, complete = min((pos + 1) / kAttendBlock, p.groups);
            device const uchar *row = selected + ulong(t) * p.groups;
            bool4 seen = b * kAttendBlock <= pos;
            if (b.w < complete) {
                seen = uchar4(*(device const packed_uchar4 *)(row + b.x)) != 0;
            } else {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) if (b[i] < complete) seen[i] = row[b[i]] != 0;
            }
            mask |= select(uint4(0), uint4(1u << (t - t0)), seen);
        }
        uint4 any = uint4(mask != 0);
        uint c = any.x + any.y + any.z + any.w, at = 1 + n + simd_prefix_exclusive_sum(c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) if (any[i]) list[at++] = b[i] << 8 | mask[i];
        n += simd_sum(c);
    }
    if (lane == 0) list[0] = n;
}

template <typename T>
static inline half4 attend_load(device const T *p) { return half4(kv_load4(p, 0)); }

// SGS simdgroups, each with 32 dims of the values: headDim = 32 SGS. In pairs
// they score 32 keys each, so a step is 16 SGS keys. Row r of a tile is head
// r % per of its token r / per; rows past the last token repeat it and are not
// stored. Grid: (kvHeads, tiles) x 32 SGS.
template <typename KV, uint SGS>
kernel void qsa_attend(device const half *q                      [[buffer(0)]],
                       device const typename KV::storage *kCache [[buffer(1)]],
                       device const typename KV::storage *vCache [[buffer(2)]],
                       device float *out                         [[buffer(3)]],
                       constant AttendParams &p                  [[buffer(4)]],
                       device const uint *lists                  [[buffer(5)]],
                       device const float *sinks                 [[buffer(6)]],
                       device const float *qScale                [[buffer(7)]],
                       uint2 tg   [[threadgroup_position_in_grid]],
                       uint lane  [[thread_index_in_simdgroup]],
                       uint sg    [[simdgroup_index_in_threadgroup]])
{
    typedef device const typename KV::storage *Cache;
    constexpr uint HD = 32 * SGS, SETS = SGS / 2, STEP = 32 * SETS;
    threadgroup half weights[kAttendRows][STEP];
    threadgroup float most[SETS][kAttendRows], part[SETS][kAttendRows];
    threadgroup float ref[kAttendRows], sum[kAttendRows], shrink[kAttendRows];
    uint kv = tg.x, per = p.heads / p.kvHeads, row = p.kvHeads * HD * (sizeof(float) / sizeof(typename KV::storage));
    uint t0 = tg.y * p.tileTokens, live = min(p.tileTokens, p.tokens - t0);
    uint pos0 = p.startPos + t0, last = pos0 + live - 1;
    // The tile's blocks: (block, a bit per token that sees it), nobody past the end.
    device const uint *list = lists + ulong(tg.y) * p.listStride;
    uint b0 = p.window != 0 && pos0 + 1 > p.window ? (pos0 + 1 - p.window) / kAttendBlock : 0;
    uint n = p.hasIndexer ? list[0] : last / kAttendBlock + 1 - b0;
    auto block = [&](uint i) {
        if (i >= n) return uint2(0);
        if (!p.hasIndexer) return uint2(b0 + i, ~0u);
        uint e = list[1 + i];
        return uint2(e >> 8, e & 255);
    };
    auto position = [&](uint first, uint key) { return block(first + key / kAttendBlock).x * kAttendBlock + key % kAttendBlock; };

    // This lane's part: scores of rows r and keys k0 + at.x (+ 16) .., four each.
    ushort2 at = lane_at(lane);
    uint set = sg / 2, k0 = 32 * set, me = 32 * sg + lane;
    uint2 r = at.y + uint2(0, 8) + 16 * (sg % 2), tok = min(r / per, live - 1), head = kv * per + r % per;
    uint2 pos = pos0 + tok, lo = select(uint2(0), pos + 1 - p.window, p.window != 0 && pos + 1 > p.window);
    uint2 qr = (t0 + tok) * p.heads + head;
    device const half *q0 = q + qr.x * HD + at.x, *q1 = q + qr.y * HD + at.x;
    float2 scale = p.scale / float2(qScale[qr.x], qScale[qr.y]);
    Cache keys = kCache + kv * HD + at.x, values = vCache + kv * HD + 32 * sg + at.x;

    if (me < kAttendRows) {
        ref[me] = p.sinks ? sinks[kv * per + me % per] : -INFINITY;
        sum[me] = p.sinks ? 1.0f : 0.0f;
    }
    AttendAcc a0, a1;           // rows 0-15 and 16-31
    xt_clear(a0);
    xt_clear(a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint first = 0; first < n; first += STEP / kAttendBlock) {
        // Scores.
        LaneOp op;
        LaneAcc s;
        xt_clear(s);
        Cache kp[4];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) kp[j] = keys + ulong(position(first, k0 + at.y + 8 * j)) * row;
        #pragma clang loop unroll_count(4)
        for (uint d = 0; d < HD; d += 16) {
            auto x = op.template get_left_input_cooperative_tensor<half, half, float>();
            auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
            half4 x0 = *(device const half4 *)(q0 + d), x1 = *(device const half4 *)(q1 + d);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) { x[i] = x0[i]; x[4 + i] = x1[i]; }
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                half4 y = attend_load(kp[j] + d);
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) w[4 * j + i] = y[i];
            }
            op.run(x, w, s);
        }
        // Largest score of each row, then its weights and their sum.
        float4 v[2][2];
        bool4 seen[2][2];
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            uint2 b = block(first + (k0 + at.x + 16 * h) / kAttendBlock);
            uint4 j = b.x * kAttendBlock + uint4(0, 1, 2, 3);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; ++i) {
                ushort e = 8 * h + 4 * i;
                seen[h][i] = j >= lo[i] && j <= pos[i] && bool4((b.y >> tok[i]) & 1);
                v[h][i] = float4(s[e], s[e + 1], s[e + 2], s[e + 3]) * scale[i];
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            float4 m4 = max(select(float4(-INFINITY), v[0][i], seen[0][i]), select(float4(-INFINITY), v[1][i], seen[1][i]));
            float m = max(max(m4.x, m4.y), max(m4.z, m4.w));
            m = max(m, simd_shuffle_xor(m, 1));
            m = max(m, simd_shuffle_xor(m, 8));
            if (at.x == 0) most[set][r[i]] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me < kAttendRows) {
            float m = ref[me];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < SETS; ++i) m = max(m, most[i][me]);
            shrink[me] = ref[me] == -INFINITY ? 0.0f : exp(ref[me] - m);
            ref[me] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            float t = 0;
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h) {
                float4 w = select(float4(0.0f), exp(v[h][i] - ref[r[i]]), seen[h][i]);
                t += (w.x + w.y) + (w.z + w.w);
                *(threadgroup half4 *)(weights[r[i]] + k0 + at.x + 16 * h) = half4(w * 0x1p15f);
            }
            t += simd_shuffle_xor(t, 1);
            t += simd_shuffle_xor(t, 8);
            if (at.x == 0) part[set][r[i]] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me < kAttendRows) {
            float t = 0;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < SETS; ++i) t += part[i][me];
            sum[me] = sum[me] * shrink[me] + t;
        }
        // Output += weights x values, 16 keys at a time, two such runs loaded together.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            float f0 = shrink[at.y + 8 * i], f1 = shrink[at.y + 8 * i + 16];
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h)
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < 4; ++e) { a0[8 * h + 4 * i + e] *= f0; a1[8 * h + 4 * i + e] *= f1; }
        }
        AttendOp vo;
        uint left = min(STEP, (n - first) * kAttendBlock);
        for (uint from = 0; from < left; from += 32) {
            half4 y[2][4];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                uint key = position(first, from + at.y + 8 * j);
                key = key <= last ? key : 0;        // not written yet: any that is, its weight is 0
                Cache v = values + ulong(key) * row;
                y[j / 2][j % 2] = attend_load(v);
                y[j / 2][2 + j % 2] = attend_load(v + 16);
            }
            #pragma clang loop unroll(full)
            for (ushort u = 0; u < 2; ++u) {
                auto w = vo.template get_right_input_cooperative_tensor<half, half, float>();
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < 16; ++e) w[e] = y[u][e / 4][e % 4];
                #pragma clang loop unroll(full)
                for (ushort z = 0; z < 2; ++z) {
                    auto x = vo.template get_left_input_cooperative_tensor<half, half, float>();
                    half4 x0 = *(threadgroup const half4 *)(weights[at.y + 16 * z] + from + 16 * u + at.x);
                    half4 x1 = *(threadgroup const half4 *)(weights[at.y + 16 * z + 8] + from + 16 * u + at.x);
                    #pragma clang loop unroll(full)
                    for (ushort e = 0; e < 4; ++e) { x[e] = x0[e]; x[4 + e] = x1[e]; }
                    if (z == 0) vo.run(x, w, a0); else vo.run(x, w, a1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort z = 0; z < 4; ++z) {
        uint i = at.y + 8 * z, t = i / per;
        if (t >= live) continue;
        float f = 1.0f / (sum[i] * 0x1p15f);
        device float *o = out + ((t0 + t) * p.heads + kv * per + i % per) * HD + 32 * sg + at.x;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            ushort e = 8 * h + 4 * (z % 2);
            float4 y;
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) y[c] = z < 2 ? a0[e + c] : a1[e + c];
            *(device float4 *)(o + 16 * h) = y * f;
        }
    }
}

#define INSTANTIATE_QSA_ATTEND(SUFFIX, KV, ST, SGS)                                                           \
template [[host_name("qsa_attend_" SUFFIX)]] kernel void qsa_attend<KV, SGS>(                                 \
    device const half *, device const ST *, device const ST *, device float *, constant AttendParams &,       \
    device const uint *, device const float *, device const float *, uint2, uint, uint);

INSTANTIATE_QSA_ATTEND("d64_f32", LoadF32, float, 2)
INSTANTIATE_QSA_ATTEND("d128_f32", LoadF32, float, 4)
INSTANTIATE_QSA_ATTEND("d256_f32", LoadF32, float, 8)
INSTANTIATE_QSA_ATTEND("d64_split", SplitKV, half, 2)
INSTANTIATE_QSA_ATTEND("d128_split", SplitKV, half, 4)
INSTANTIATE_QSA_ATTEND("d256_split", SplitKV, half, 8)
