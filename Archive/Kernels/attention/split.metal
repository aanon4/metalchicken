// Archived 2026-12-31, not compiled or tested: see Archive/README.md.
//
// Split-key attention's first partials kernel (M1 Pro, 2026-12-23), for any head size up to
// 512; attention/decode took its place on 2026-12-26 for multiples of 4 up to 256, which
// every model here has. Other sizes now run the reference kernel. Its partials are what
// attention/merge.metal reads.

#include "../include/attention.h"

constant uint kQSASplitMaxHeadsPerKV = 32; // simdgroups per threadgroup, at most

// Partial of block b for one token at position `pos` and head h = kv *
// (heads / kvHeads) + hl: m = max score, l = sum_j e_j, o = sum_j e_j v_j
// with e_j = exp(s_j - m), keys in position order (masked keys skipped; an
// empty block has m = -inf, l = 0). Two phases shared by the threadgroup's
// simdgroups: the scores of every (head, key) pair into threadgroup
// memory (each a lane-strided dot product and a simd_sum), then per
// (head, 32-dim slice of the head) the weighted values summed in key order
// (each lane one dim; m and l recomputed alike per slice). Threadgroup
// (kv, hg) of p.headGroups per KV head takes its query heads hg * hpg ..
// (hpg = ceil(heads per KV head / headGroups)). Every value is computed
// the same way whichever simdgroup or threadgroup takes it, so neither
// the threadgroup size nor headGroups changes a bit. Blocks past the token's position are not
// written (the merge does not read them). qt: the token's query row
// [heads, headDim]; sel: its row of `selected`; partials at slots
// (tokenRow * heads + h) * maxBlocks + b. R = dims per lane, a
// compile-time constant (instantiated for 1, 2, 4, 8 and 16; the host
// picks the smallest with 32 R >= headDim) so the per-lane arrays stay in
// registers.
template <uint R, typename KV>
static inline void qsa_split_block(device const float *qt, device const typename KV::storage *kCache,
                                   device const typename KV::storage *vCache,
                                   device const uchar *sel, device float *partO, device float *partML,
                                   uint tokenRow, uint pos, uint kvg, uint b, constant QSASplitParams &p,
                                   bool hasIndexer, threadgroup float (*scores)[kQSASplitKeys],
                                   uint lane, uint sg, uint nsg)
{
    uint perKV = p.heads / p.kvHeads;
    uint kv = kvg / p.headGroups, hpg = (perKV + p.headGroups - 1) / p.headGroups;
    uint h0 = (kvg % p.headGroups) * hpg, nh = min(perKV, h0 + hpg) - min(perKV, h0);
    uint j0 = b * kQSASplitKeys;
    if (j0 > pos || nh == 0) return;
    uint j1 = min(j0 + kQSASplitKeys, pos + 1);
    uint lo = qsa_window_start(pos, p);
    if (j1 <= lo) return;   // before the window: not written, not merged
    uint complete = (pos + 1) / p.ratio;
    uint row = p.kvHeads * p.headDim;
    uint nk = j1 - j0;

    for (uint i = sg; i < nh * nk; i += nsg) {
        uint hl = i / nk, j = j0 + i % nk;
        bool skip = j < lo;
        if (!skip && hasIndexer) {
            uint g = j / p.ratio;
            skip = g < complete && sel[g] == 0;
        }
        float s = -INFINITY;
        if (!skip) {
            device const float *qh = qt + (kv * perKV + h0 + hl) * p.headDim;
            device const typename KV::storage *k = kCache + j * row + kv * p.headDim;
            float d = 0.0f;
            for (uint m = 0; m < R; ++m) { uint e = lane + 32 * m; if (e < p.headDim) d += qh[e] * KV::load(k, e); }
            s = simd_sum(d) * p.scale;
        }
        if (lane == 0) scores[hl][j - j0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sg; i < nh * R; i += nsg) {
        uint hl = i / R, m = i % R, d = lane + 32 * m;
        if (32 * m >= p.headDim) continue;
        float mx = -INFINITY;
        for (uint jj = 0; jj < nk; ++jj) mx = max(mx, scores[hl][jj]);
        float acc = 0.0f, l = 0.0f;
        if (mx > -INFINITY) {
            // Values loaded whatever the score (rows below j1 exist), so loads need not wait on it.
            device const typename KV::storage *vp = vCache + j0 * row + kv * p.headDim + min(d, p.headDim - 1);
            for (uint jj = 0; jj < nk; ++jj) {
                float s = scores[hl][jj], v = KV::load(vp, jj * row);
                if (s == -INFINITY) continue;
                float e = exp(s - mx);
                l += e;
                acc = fma(e, v, acc);
            }
        }
        uint slot = (tokenRow * p.heads + kv * perKV + h0 + hl) * p.maxBlocks + b;
        if (d < p.headDim) partO[slot * p.headDim + d] = acc;
        if (m == 0 && lane == 0) { partML[2 * slot] = mx; partML[2 * slot + 1] = l; }
    }
}

// One sequence: tokens from p.startPos. Grid: (kvHeads * headGroups, blocks, tokens) x
// (32 * simdgroups), any number of simdgroups.
template <uint R, typename KV>
kernel void qsa_attention_split(device const float *q                    [[buffer(0)]],
                                device const typename KV::storage *kCache [[buffer(1)]],
                                device const typename KV::storage *vCache [[buffer(2)]],
                                device const uchar *selected   [[buffer(3)]],
                                device float *partO            [[buffer(4)]],
                                device float *partML           [[buffer(5)]],
                                constant QSASplitParams &p     [[buffer(6)]],
                                uint3 tg  [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint nsg  [[simdgroups_per_threadgroup]])
{
    threadgroup float scores[kQSASplitMaxHeadsPerKV][kQSASplitKeys];
    uint t = tg.z;
    if (t >= p.tokens) return;
    qsa_split_block<R, KV>(q + t * p.heads * p.headDim, kCache, vCache, selected + t * p.groups, partO, partML,
                       t, p.startPos + t, tg.x, tg.y, p, p.hasIndexer != 0, scores, lane, sg, nsg);
}

// Several sequences of a batched step (decode-sized), each with its own
// caches (QSASequence, include/attention.h). Per (token, head, block) the
// same code as qsa_attention_split, so the same bits.
// p.tokens = rows of the step, p.startPos unused. Grid: (kvHeads *
// headGroups, max blocks, rows) x (32 * simdgroups).
template <uint R, typename KV>
kernel void qsa_attention_split_multi(device const float *q          [[buffer(0)]],
                                      constant QSASequence *seqs     [[buffer(1)]],
                                      constant uint &count           [[buffer(2)]],
                                      device float *partO            [[buffer(4)]],
                                      device float *partML           [[buffer(5)]],
                                      constant QSASplitParams &p     [[buffer(6)]],
                                      uint3 tg  [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg   [[simdgroup_index_in_threadgroup]],
                                      uint nsg  [[simdgroups_per_threadgroup]])
{
    threadgroup float scores[kQSASplitMaxHeadsPerKV][kQSASplitKeys];
    uint r = tg.z;
    if (r >= p.tokens) return;
    uint i = qsa_find_sequence(seqs, count, r);
    if (i >= count) return;
    QSASequence s = seqs[i];
    uint t = r - s.row0;
    qsa_split_block<R, KV>(q + r * p.heads * p.headDim, (device const typename KV::storage *)s.keys,
                           (device const typename KV::storage *)s.values,
                       (device const uchar *)s.selected + t * s.groups, partO, partML, r, s.startPos + t,
                       tg.x, tg.y, p, s.hasIndexer != 0, scores, lane, sg, nsg);
}

#define INSTANTIATE_QSA_SPLIT(SUFFIX, R, KV, ST)                                                              \
template [[host_name("qsa_attention_split_" SUFFIX)]] kernel void qsa_attention_split<R, KV>(             \
    device const float *, device const ST *, device const ST *, device const uchar *, device float *,        \
    device float *, constant QSASplitParams &, uint3, uint, uint, uint);                                     \
template [[host_name("qsa_attention_split_multi_" SUFFIX)]] kernel void qsa_attention_split_multi<R, KV>( \
    device const float *, constant QSASequence *, constant uint &, device float *, device float *,           \
    constant QSASplitParams &, uint3, uint, uint, uint);

INSTANTIATE_QSA_SPLIT("r1_f32", 1, LoadF32, float)
INSTANTIATE_QSA_SPLIT("r1_bf16", 1, LoadBF16, ushort)
INSTANTIATE_QSA_SPLIT("r2_f32", 2, LoadF32, float)
INSTANTIATE_QSA_SPLIT("r2_bf16", 2, LoadBF16, ushort)
INSTANTIATE_QSA_SPLIT("r4_f32", 4, LoadF32, float)
INSTANTIATE_QSA_SPLIT("r4_bf16", 4, LoadBF16, ushort)
INSTANTIATE_QSA_SPLIT("r8_f32", 8, LoadF32, float)
INSTANTIATE_QSA_SPLIT("r8_bf16", 8, LoadBF16, ushort)
INSTANTIATE_QSA_SPLIT("r16_f32", 16, LoadF32, float)
INSTANTIATE_QSA_SPLIT("r16_bf16", 16, LoadBF16, ushort)
