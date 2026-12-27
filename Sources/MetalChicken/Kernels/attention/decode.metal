#include "../include/attention.h"

// ---- indexed attention for decode-sized chunks --------------------------------------------
//
// qsa_attention_decode writes the partials qsa_attention_split writes (same
// 64-key blocks at absolute positions, same (m, l, o), merged by
// qsa_attention_merge) for chunks below Ops.matmulMinRows, organised for
// memory rather than reductions: one threadgroup of kQSADecodeThreads (=
// kQSASplitKeys) threads per (KV head, head group, block, token).
//   1-2. Thread k scores key j0 + k against every head of the group (its
//      own row, read once; dims in order, 4 at a time), so no reductions;
//      the heads' queries are staged kQSADecodeThreads dims at a time.
//   3. Per head: block max (simd_max, then the two simdgroups), e = exp(s -
//      m) once per (head, key), l = sum of e (simd_sum, then the two
//      simdgroups in order).
//   4. Thread d sums e_j v_j[d] over the block's keys in order for every head
//      (DPT dims per thread: dims d, d + 64, ...).
// Each head's numbers do not depend on which heads share its threadgroup
// (headGroups), on the token's chunk or on its batch mates: bit-identical
// for all of them. Close to the split and reference kernels (other sum
// orders). headDim % 4 == 0 and <= 64 DPT; NH >= heads per group. One
// threadgroup buffer of NH x 64 floats holds the staged queries, then the
// exponentials (small, so many threadgroups fit a core).

constant uint kQSADecodeThreads = 64;     // = kQSASplitKeys (Ops: AttentionScratch.decodeThreads)

template <uint NH, uint DPT, bool GROUPED, typename KV>
static inline void qsa_decode_block(device const float *qt, device const typename KV::storage *kCache,
                                    device const typename KV::storage *vCache, device const uchar *sel,
                                    device float *partO, device float *partML, uint tokenRow, uint pos, uint kvg,
                                    uint b, constant QSASplitParams &p, bool hasIndexer,
                                    threadgroup float (*buf)[kQSADecodeThreads], threadgroup float (*sc)[kQSASplitKeys],
                                    threadgroup float (*red)[NH],
                                    uint tid, uint lane, uint sg)
{
    uint perKV = p.heads / p.kvHeads;
    uint kv = kvg / p.headGroups, hpg = (perKV + p.headGroups - 1) / p.headGroups;
    uint h0 = (kvg % p.headGroups) * hpg, nh = min(perKV, h0 + hpg) - min(perKV, h0);
    uint j0 = b * kQSASplitKeys;
    if (j0 > pos || nh == 0) return;
    uint j1 = min(j0 + kQSASplitKeys, pos + 1);
    uint lo = qsa_window_start(pos, p);
    if (j1 <= lo) return;   // before the window: not written, not merged
    uint hd = p.headDim, row = p.kvHeads * hd, nk = j1 - j0;
    uint hBase = kv * perKV + h0;

    // 1-2. Scores, queries staged 64 dims at a time. GROUPED (compile time,
    // chosen by heads per KV head <= 2, never by the head grouping, so
    // every grouping gives the same bits): 8 lanes share a key (lane & 7 takes dims 4 (lane & 7)
    // + 32 i, so each 8-lane group reads 128 contiguous bytes of its row),
    // partial dots summed over the 8 lanes (xor shuffles 1, 2, 4), then over
    // chunks in order. More heads: thread tid scores key j0 + tid alone (its
    // dims in order), the heads' FMAs hiding its scattered loads.
    float s[NH];
    if (GROUPED) {
        uint sub = lane & 7u;
        for (uint c0 = 0; c0 < hd; c0 += kQSADecodeThreads) {
            uint cw = min(kQSADecodeThreads, hd - c0);
            for (uint h = 0; h < nh; ++h) buf[h][tid] = tid < cw ? qt[(hBase + h) * hd + c0 + tid] : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0; pass < kQSASplitKeys / 8; ++pass) {
                uint key = pass * 8 + sg * 4 + (lane >> 3);
                device const typename KV::storage *k = kCache + (j0 + min(key, nk - 1)) * row + kv * hd + c0;
                float part[NH];
                for (uint h = 0; h < NH; ++h) part[h] = 0.0f;
                for (uint e = 4 * sub; e < cw; e += 32) {
                    float4 kk = kv_load4(k, e);
                    for (uint h = 0; h < NH; ++h) {
                        float4 qq = *(threadgroup const float4 *)&buf[h][e];
                        part[h] = fma(qq.w, kk.w, fma(qq.z, kk.z, fma(qq.y, kk.y, fma(qq.x, kk.x, part[h]))));
                    }
                }
                for (uint h = 0; h < NH; ++h) {
                    float v = part[h];
                    v += simd_shuffle_xor(v, 1);
                    v += simd_shuffle_xor(v, 2);
                    v += simd_shuffle_xor(v, 4);
                    if (sub == 0) sc[h][key] = c0 == 0 ? v : sc[h][key] + v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint j = j0 + tid;
        bool skip = tid >= nk || j < lo;
        if (!skip && hasIndexer) {
            uint g = j / p.ratio;
            skip = g < (pos + 1) / p.ratio && sel[g] == 0;
        }
        for (uint h = 0; h < NH; ++h) s[h] = skip ? -INFINITY : sc[h][tid] * p.scale;
    } else {
        uint j = j0 + tid;
        bool skip = tid >= nk || j < lo;
        if (!skip && hasIndexer) {
            uint g = j / p.ratio;
            skip = g < (pos + 1) / p.ratio && sel[g] == 0;
        }
        for (uint h = 0; h < NH; ++h) s[h] = 0.0f;
        device const typename KV::storage *k = kCache + j * row + kv * hd;
        for (uint c0 = 0; c0 < hd; c0 += kQSADecodeThreads) {
            uint cw = min(kQSADecodeThreads, hd - c0);
            for (uint h = 0; h < nh; ++h) buf[h][tid] = tid < cw ? qt[(hBase + h) * hd + c0 + tid] : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!skip) {
                for (uint e = 0; e < cw; e += 4) {
                    float4 kk = kv_load4(k, c0 + e);
                    for (uint h = 0; h < NH; ++h) {
                        float4 qq = *(threadgroup const float4 *)&buf[h][e];
                        s[h] = fma(qq.w, kk.w, fma(qq.z, kk.z, fma(qq.y, kk.y, fma(qq.x, kk.x, s[h]))));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint h = 0; h < NH; ++h) s[h] = skip ? -INFINITY : s[h] * p.scale;
    }

    // 3. Block max, exponentials and their sum per head.
    float m[NH], l[NH];
    for (uint h = 0; h < NH; ++h) {
        float v = simd_max(s[h]);
        if (lane == 0) red[sg][h] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < NH; ++h) m[h] = max(red[0][h], red[1][h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < NH; ++h) {
        float e = s[h] == -INFINITY ? 0.0f : exp(s[h] - m[h]);
        buf[h][tid] = e;
        float v = simd_sum(e);
        if (lane == 0) red[sg][h] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < NH; ++h) l[h] = red[0][h] + red[1][h];

    // 4. Values: thread tid takes dims tid + 64 i.
    float acc[NH][DPT];
    for (uint h = 0; h < NH; ++h) for (uint i = 0; i < DPT; ++i) acc[h][i] = 0.0f;
    device const typename KV::storage *vp = vCache + j0 * row + kv * hd;
    // Four keys at a time: their weights as one float4 per head. A partial
    // last quad reads weights of keys past nk, which are 0 (rows exist: the
    // cache is padded to whole blocks).
    for (uint j4 = 0; j4 < nk; j4 += 4) {
        float v[4][DPT];
        for (uint q = 0; q < 4; ++q) {
            for (uint i = 0; i < DPT; ++i) {
                uint d = tid + kQSADecodeThreads * i;
                v[q][i] = d < hd ? KV::load(vp, (j4 + q) * row + d) : 0.0f;
            }
        }
        for (uint h = 0; h < NH; ++h) {
            float4 e = *(threadgroup const float4 *)&buf[h][j4];
            for (uint i = 0; i < DPT; ++i) {
                acc[h][i] = fma(e.x, v[0][i], acc[h][i]);
                acc[h][i] = fma(e.y, v[1][i], acc[h][i]);
                acc[h][i] = fma(e.z, v[2][i], acc[h][i]);
                acc[h][i] = fma(e.w, v[3][i], acc[h][i]);
            }
        }
    }
    for (uint h = 0; h < NH; ++h) {
        if (h >= nh) break;
        uint slot = (tokenRow * p.heads + hBase + h) * p.maxBlocks + b;
        for (uint i = 0; i < DPT; ++i) {
            uint d = tid + kQSADecodeThreads * i;
            if (d < hd) partO[slot * hd + d] = acc[h][i];
        }
        if (tid == 0) { partML[2 * slot] = m[h]; partML[2 * slot + 1] = l[h]; }
    }
}

// One sequence: tokens from p.startPos. Grid: (kvHeads * headGroups, blocks,
// tokens) x kQSADecodeThreads.
template <uint NH, uint DPT, bool GROUPED, typename KV>
kernel void qsa_attention_decode(device const float *q                   [[buffer(0)]],
                                 device const typename KV::storage *kc   [[buffer(1)]],
                                 device const typename KV::storage *vc   [[buffer(2)]],
                                 device const uchar *selected            [[buffer(3)]],
                                 device float *partO                     [[buffer(4)]],
                                 device float *partML                    [[buffer(5)]],
                                 constant QSASplitParams &p              [[buffer(6)]],
                                 uint3 tg   [[threadgroup_position_in_grid]],
                                 uint3 tid3 [[thread_position_in_threadgroup]],
                                 uint lane  [[thread_index_in_simdgroup]],
                                 uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[NH][kQSADecodeThreads];
    threadgroup float sc[GROUPED ? NH : 1][kQSASplitKeys];   // scores (GROUPED only)
    threadgroup float red[2][NH];
    uint t = tg.z;
    if (t >= p.tokens) return;
    qsa_decode_block<NH, DPT, GROUPED, KV>(q + t * p.heads * p.headDim, kc, vc, selected + t * p.groups, partO, partML, t,
                                  p.startPos + t, tg.x, tg.y, p, p.hasIndexer != 0, buf, sc, red, tid3.x, lane, sg);
}

// Several sequences of a batched step, each with its own caches (the
// QSASequence table of split.metal). Grid: (kvHeads * headGroups, max
// blocks, rows) x kQSADecodeThreads.
template <uint NH, uint DPT, bool GROUPED, typename KV>
kernel void qsa_attention_decode_multi(device const float *q          [[buffer(0)]],
                                       constant QSASequence *seqs     [[buffer(1)]],
                                       constant uint &count           [[buffer(2)]],
                                       device float *partO            [[buffer(4)]],
                                       device float *partML           [[buffer(5)]],
                                       constant QSASplitParams &p     [[buffer(6)]],
                                       uint3 tg   [[threadgroup_position_in_grid]],
                                       uint3 tid3 [[thread_position_in_threadgroup]],
                                       uint lane  [[thread_index_in_simdgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[NH][kQSADecodeThreads];
    threadgroup float sc[GROUPED ? NH : 1][kQSASplitKeys];   // scores (GROUPED only)
    threadgroup float red[2][NH];
    uint r = tg.z;
    if (r >= p.tokens) return;
    uint i = qsa_find_sequence(seqs, count, r);
    if (i >= count) return;
    QSASequence s = seqs[i];
    uint t = r - s.row0;
    qsa_decode_block<NH, DPT, GROUPED, KV>(q + r * p.heads * p.headDim, (device const typename KV::storage *)s.keys,
                                  (device const typename KV::storage *)s.values,
                                  (device const uchar *)s.selected + t * s.groups, partO, partML, r, s.startPos + t,
                                  tg.x, tg.y, p, s.hasIndexer != 0, buf, sc, red, tid3.x, lane, sg);
}

#define INSTANTIATE_QSA_DECODE(SUFFIX, NH, DPT, G, KV, ST)                                                    \
template [[host_name("qsa_attention_decode_" SUFFIX)]] kernel void qsa_attention_decode<NH, DPT, G, KV>(   \
    device const float *, device const ST *, device const ST *, device const uchar *, device float *,        \
    device float *, constant QSASplitParams &, uint3, uint3, uint, uint);                                    \
template [[host_name("qsa_attention_decode_multi_" SUFFIX)]] kernel void qsa_attention_decode_multi<NH, DPT, G, KV>( \
    device const float *, constant QSASequence *, constant uint &, device float *, device float *,           \
    constant QSASplitParams &, uint3, uint3, uint, uint);

// h: a thread per key; g: 8 lanes per key (heads per KV head <= 2).
INSTANTIATE_QSA_DECODE("h1_d1_f32", 1, 1, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h1_d2_f32", 1, 2, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h1_d4_f32", 1, 4, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h2_d1_f32", 2, 1, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h2_d2_f32", 2, 2, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h2_d4_f32", 2, 4, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h4_d1_f32", 4, 1, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h4_d2_f32", 4, 2, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h4_d4_f32", 4, 4, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h8_d1_f32", 8, 1, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h8_d2_f32", 8, 2, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("h8_d4_f32", 8, 4, false, LoadF32, float)
INSTANTIATE_QSA_DECODE("g1_d1_f32", 1, 1, true, LoadF32, float)
INSTANTIATE_QSA_DECODE("g1_d2_f32", 1, 2, true, LoadF32, float)
INSTANTIATE_QSA_DECODE("g1_d4_f32", 1, 4, true, LoadF32, float)
INSTANTIATE_QSA_DECODE("g2_d1_f32", 2, 1, true, LoadF32, float)
INSTANTIATE_QSA_DECODE("g2_d2_f32", 2, 2, true, LoadF32, float)
INSTANTIATE_QSA_DECODE("g2_d4_f32", 2, 4, true, LoadF32, float)
INSTANTIATE_QSA_DECODE("h1_d1_bf16", 1, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h1_d2_bf16", 1, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h1_d4_bf16", 1, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h2_d1_bf16", 2, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h2_d2_bf16", 2, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h2_d4_bf16", 2, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h4_d1_bf16", 4, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h4_d2_bf16", 4, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h4_d4_bf16", 4, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h8_d1_bf16", 8, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h8_d2_bf16", 8, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h8_d4_bf16", 8, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g1_d1_bf16", 1, 1, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g1_d2_bf16", 1, 2, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g1_d4_bf16", 1, 4, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g2_d1_bf16", 2, 1, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g2_d2_bf16", 2, 2, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g2_d4_bf16", 2, 4, true, LoadBF16, ushort)
