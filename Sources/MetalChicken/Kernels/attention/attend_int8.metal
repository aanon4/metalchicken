#include "../include/attend_tensor.h"
#include "../include/int8.h"
#include "../include/attend_codes.h"

// attention/attend_tensor in 8 bits (`numerics.attentionBits`): queries, keys,
// values and softmax weights are codes, which the matrix units multiply twice as
// fast as halves, and the cache is a quarter of the reading. The same tiles, steps
// and online softmax. A query's scale is per head; a key's and a value's per position
// and head (`scales`); a weight's per row and 32 keys, after the values' scales are
// multiplied into the weights, so that the products need no scale per key.

typedef decltype(metal::declval<thread AttendOp &>().template get_left_input_cooperative_tensor<int8_t, int8_t, int>()) AttendRows8;
typedef decltype(metal::declval<thread AttendOp &>().template get_right_input_cooperative_tensor<int8_t, int8_t, int>()) AttendValues8;
typedef decltype(metal::declval<thread AttendOp &>()
                     .template get_destination_cooperative_tensor<AttendRows8, AttendValues8, int>()) AttendAcc8;

// As qsa_attend_layout, for these types (the scores' product: int8_layout).
kernel void qsa_attend_int8_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    AttendOp op;
    auto l = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto r = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    AttendAcc8 a;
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

// Lanes as qsa_attend. q: codes [tokens, heads, headDim], a scale per head in qScales; the
// caches' codes [positions, kvHeads, headDim] with (key, value) scales [positions, kvHeads].
// Grid: (kvHeads, tiles) x 32 SGS. A tile has ROWS rows, 32, or 16 for long contexts with an
// indexer: fewer tokens share fewer keys they did not pick.
//
// A simdgroup scores 16 rows by C runs of 32 keys and turns each run into weights relative to
// that run's own largest score, so nobody waits for the others before the whole step is done.
// The time goes to what surrounds the products, a little everywhere (leaving the products
// and all reading out saves a tenth): one compare per key, one scale per score.
template <uint SGS, uint ROWS>
kernel void qsa_attend_int8(device const char *q             [[buffer(0)]],
                            device const char *kCache        [[buffer(1)]],
                            device const char *vCache        [[buffer(2)]],
                            device float *out                [[buffer(3)]],
                            constant AttendParams &p         [[buffer(4)]],
                            device const uint *lists         [[buffer(5)]],
                            device const float *sinks        [[buffer(6)]],
                            device const float *qScales      [[buffer(7)]],
                            device const float2 *scales      [[buffer(8)]],
                            uint2 tg   [[threadgroup_position_in_grid]],
                            uint lane  [[thread_index_in_simdgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]])
{
    constexpr uint HD = 32 * SGS, PARTS = ROWS / 16, C = 2, STEP = 32 * C * (SGS / PARTS);
    threadgroup char weights[ROWS][STEP];
    // Of each row's run of 32 keys: what a weight of 1 stands for, its largest score, its weights' sum.
    threadgroup float unit[ROWS][STEP / 32], most[ROWS][STEP / 32], part[ROWS][STEP / 32];
    threadgroup float ref[ROWS], sum[ROWS], shrink[ROWS];
    uint kv = tg.x, per = p.heads / p.kvHeads, row = p.kvHeads * HD;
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

    // This lane's part: scores of rows r and its simdgroup's C runs of keys.
    ushort2 at = lane_at(lane);
    uint run0 = sg / PARTS * C, me = 32 * sg + lane;
    uint2 r = at.y + uint2(0, 8) + 16 * (sg % PARTS), tok = min(r / per, live - 1), head = kv * per + r % per;
    uint2 pos = pos0 + tok, lo = select(uint2(0), pos + 1 - p.window, p.window != 0 && pos + 1 > p.window);
    uint2 qr = (t0 + tok) * p.heads + head;
    device const char *q0 = q + qr.x * HD + at.x, *q1 = q + qr.y * HD + at.x;
    // (For exp2. Never 0, which times a score of -infinity would be no number.)
    float2 scale = max(p.scale * M_LOG2E_F * float2(qScales[qr.x], qScales[qr.y]), 1e-20f);
    device const char *keys = kCache + kv * HD + at.x, *values = vCache + kv * HD + 32 * sg + at.x;

    if (me < ROWS) {
        ref[me] = p.sinks ? sinks[kv * per + me % per] * M_LOG2E_F : -INFINITY;
        sum[me] = p.sinks ? 1.0f : 0.0f;
    }
    float y0[16], y1[16];       // the output's sums, rows 0-15 and 16-31
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 16; ++e) y0[e] = y1[e] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint first = 0; first < n; first += STEP / kAttendBlock) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < C; ++c) {
            uint run = run0 + c, k1 = 32 * run;
            Int8Op op;
            Int8Acc s;
            xt_clear(s);
            device const char *kp[4];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) kp[j] = keys + ulong(position(first, k1 + at.y + 8 * j)) * row;
            #pragma clang loop unroll_count(4)
            for (uint d = 0; d < HD; d += 16) {
                auto x = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
                auto w = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
                char4 x0 = *(device const char4 *)(q0 + d), x1 = *(device const char4 *)(q1 + d);
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) { x[i] = x0[i]; x[4 + i] = x1[i]; }
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) {
                    char4 y = *(device const char4 *)(kp[j] + d);
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 4; ++i) w[4 * j + i] = y[i];
                }
                op.run(x, w, s);
            }
            float4 v[2][2], vs[2];           // scores (without the query's scale), the values' scales
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h) {
                uint2 b = block(first + (k1 + at.x + 16 * h) / kAttendBlock);
                uint j0 = b.x * kAttendBlock;
                float4 ks;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) {
                    float2 both = scales[min(j0 + i, last) * p.kvHeads + kv];
                    ks[i] = both.x;
                    vs[h][i] = both.y;
                }
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 2; ++i) {
                    ushort e = 8 * h + 4 * i;
                    // The block's keys from lo to the row's own, if its token sees the block.
                    int4 from = int(j0) + int4(0, 1, 2, 3);
                    bool4 seen = from <= ((b.y >> tok[i]) & 1 ? int(pos[i]) : -1);
                    if (p.window != 0) seen = seen && from >= int(lo[i]);
                    v[h][i] = select(float4(-INFINITY), float4(s[e], s[e + 1], s[e + 2], s[e + 3]) * ks, seen);
                }
            }
            // Each row's largest score of this run, its weights as parts of that one's, and their sum.
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; ++i) {
                float4 m4 = max(v[0][i], v[1][i]);
                float m = max(max(m4.x, m4.y), max(m4.z, m4.w));
                m = max(m, simd_shuffle_xor(m, 1));
                m = max(max(m, simd_shuffle_xor(m, 8)), -1e30f);        // (none seen: weights of 0 all the same)
                float t = 0;
                float4 wv[2];
                #pragma clang loop unroll(full)
                for (ushort h = 0; h < 2; ++h) {
                    float4 w = exp2((v[h][i] - m) * scale[i]);
                    t += (w.x + w.y) + (w.z + w.w);
                    wv[h] = w * vs[h];
                }
                m4 = max(wv[0], wv[1]);
                float u = max(max(m4.x, m4.y), max(m4.z, m4.w));
                u = max(u, simd_shuffle_xor(u, 1));
                u = max(u, simd_shuffle_xor(u, 8));
                float f = code_factor(u);
                #pragma clang loop unroll(full)
                for (ushort h = 0; h < 2; ++h) *(threadgroup char4 *)(weights[r[i]] + k1 + at.x + 16 * h) = char4(fma(wv[h], f, 0.5f));
                t += simd_shuffle_xor(t, 1);
                t += simd_shuffle_xor(t, 8);
                if (at.x == 0) { unit[r[i]][run] = u / 127.0f; most[r[i]][run] = m * scale[i]; part[r[i]][run] = t; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // All of it as parts of the largest so far.
        if (me < ROWS) {
            float m = ref[me];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < STEP / 32; ++i) m = max(m, most[me][i]);
            float f = exp2(ref[me] - m), t = sum[me] * f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < STEP / 32; ++i) {
                float e = exp2(most[me][i] - m);
                t += part[me][i] * e;
                unit[me][i] *= e;
            }
            shrink[me] = f;
            ref[me] = m;
            sum[me] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Output += weights x values, 16 keys at a time, two such runs loaded together.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            float f0 = shrink[at.y + 8 * i], f1 = PARTS == 2 ? shrink[(at.y + 8 * i + 16) % ROWS] : 0;
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h)
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < 4; ++e) { y0[8 * h + 4 * i + e] *= f0; y1[8 * h + 4 * i + e] *= f1; }
        }
        AttendOp vo;
        AttendAcc8 a0, a1;
        uint left = min(STEP, (n - first) * kAttendBlock);
        for (uint from = 0; from < left; from += 32) {
            xt_clear(a0);
            xt_clear(a1);
            char4 y[2][4];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                uint key = position(first, from + at.y + 8 * j);
                key = key <= last ? key : 0;        // not written yet: any that is, its weight is 0
                device const char *v = values + ulong(key) * row;
                y[j / 2][j % 2] = *(device const char4 *)v;
                y[j / 2][2 + j % 2] = *(device const char4 *)(v + 16);
            }
            #pragma clang loop unroll(full)
            for (ushort u = 0; u < 2; ++u) {
                auto w = vo.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < 16; ++e) w[e] = y[u][e / 4][e % 4];
                #pragma clang loop unroll(full)
                for (ushort z = 0; z < PARTS; ++z) {
                    auto x = vo.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
                    char4 x0 = *(threadgroup const char4 *)(weights[at.y + 16 * z] + from + 16 * u + at.x);
                    char4 x1 = *(threadgroup const char4 *)(weights[at.y + 16 * z + 8] + from + 16 * u + at.x);
                    #pragma clang loop unroll(full)
                    for (ushort e = 0; e < 4; ++e) { x[e] = x0[e]; x[4 + e] = x1[e]; }
                    if (z == 0) vo.run(x, w, a0); else vo.run(x, w, a1);
                }
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; ++i) {
                float s0 = unit[at.y + 8 * i][from / 32], s1 = PARTS == 2 ? unit[(at.y + 8 * i + 16) % ROWS][from / 32] : 0;
                #pragma clang loop unroll(full)
                for (ushort h = 0; h < 2; ++h)
                    #pragma clang loop unroll(full)
                    for (ushort e = 0; e < 4; ++e) {
                        ushort c = 8 * h + 4 * i + e;
                        y0[c] = fma(float(a0[c]), s0, y0[c]);
                        if (PARTS == 2) y1[c] = fma(float(a1[c]), s1, y1[c]);
                    }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort z = 0; z < 2 * PARTS; ++z) {
        uint i = at.y + 8 * z, t = i / per;
        if (t >= live) continue;
        float f = 1.0f / sum[i];
        uint o = ((t0 + t) * p.heads + kv * per + i % per) * HD + 32 * sg + at.x;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            ushort e = 8 * h + 4 * (z % 2);
            float4 y;
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 4; ++c) y[c] = z < 2 ? y0[e + c] : y1[e + c];
            if (p.halves) *(device half4 *)((device half *)out + o + 16 * h) = half4(y * f);
            else *(device float4 *)(out + o + 16 * h) = y * f;
        }
    }
}

#define INSTANTIATE_QSA_ATTEND_INT8(NAME, SGS, ROWS)                                                          \
template [[host_name(NAME)]] kernel void qsa_attend_int8<SGS, ROWS>(                                          \
    device const char *, device const char *, device const char *, device float *, constant AttendParams &,   \
    device const uint *, device const float *, device const float *, device const float2 *, uint2, uint, uint);

INSTANTIATE_QSA_ATTEND_INT8("qsa_attend_int8_d64", 2, 32)
INSTANTIATE_QSA_ATTEND_INT8("qsa_attend_int8_d128", 4, 32)
INSTANTIATE_QSA_ATTEND_INT8("qsa_attend_int8_d256", 8, 32)
INSTANTIATE_QSA_ATTEND_INT8("qsa_attend_int8_small_d64", 2, 16)
INSTANTIATE_QSA_ATTEND_INT8("qsa_attend_int8_small_d128", 4, 16)
INSTANTIATE_QSA_ATTEND_INT8("qsa_attend_int8_small_d256", 8, 16)
