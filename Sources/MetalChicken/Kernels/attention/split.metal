#include "../include/attention.h"

// ---- indexed attention, split-key (decode and prefill) ----------------------------------
//
// Fast path of qsa_attention (attention/attention_ref.metal stays the reference): same
// inputs, mask and output layout. Keys are cut into blocks of
// kQSASplitKeys at absolute positions; qsa_attention_split computes one
// block's unnormalised partial for every query head sharing a KV head (so
// each key and value row is read once for all of them), and
// qsa_attention_merge combines a token's blocks in block order. Each token
// is computed on its own and block boundaries do not depend on the chunk,
// so results do not depend on how a sequence is chunked. The summation
// order differs from the reference (close, not equal).

constant uint kQSASplitMaxHeadsPerKV = 32; // simdgroups per threadgroup, at most
constant uint kQSAMergeThreads = 1024;     // threads per merge threadgroup (AttentionScratch.mergeThreads)
constant uint kQSAMergeSubsets = 64;       // block subsets of a merge, at most
constant uint kQSAMergeBlocksPerSubset = 8;

// Block subsets for merging `blocks` blocks of headDim `hd` (=
// AttentionScratch.mergeSubsets).
static inline uint qsa_merge_subsets(uint blocks, uint hd) {
    return clamp(blocks / kQSAMergeBlocksPerSubset, 1u, min(kQSAMergeThreads / hd, kQSAMergeSubsets));
}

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

// out[t, h*hd + d] = (sum_b o_b[d] w_b) / (sum_b l_b w_b), w_b = exp(m_b - M),
// M = max_b m_b, over the blocks up to the token's position. Threads form
// S subsets of headDim threads (qsa_merge_subsets: from the token's block
// count and headDim only, so the launch size never changes a bit; the
// host launches enough threads for every token); subset s sums blocks
// first + s, first + s + S, ... in order (thread d of it: dim d), then the
// subsets' sums are added in subset order. M: per-thread maxima over
// strided blocks, simd_max, then the simdgroups in order. With sinks, head
// h's sink logit joins M and adds exp(sink - M) to the denominator after
// the blocks (a block with m = sink, l = 1, o = 0). One token (partials
// at tokenRow, output row dst) at position pos. headDim <= kQSAMergeThreads.
static inline void qsa_merge_token(device const float *partO, device const float *partML, device float *dst,
                                   uint tokenRow, uint pos, uint h, constant QSASplitParams &p,
                                   device const float *sinks, threadgroup float *part, threadgroup float *lpart,
                                   threadgroup float *red, uint tid, uint nt, uint lane, uint sg)
{
    uint blocks = pos / kQSASplitKeys + 1;
    uint first = qsa_window_start(pos, p) / kQSASplitKeys;   // blocks before the window were not written
    uint base = (tokenRow * p.heads + h) * p.maxBlocks;
    device const float *ml = partML + 2 * base;
    float mx = -INFINITY;
    for (uint b = first + tid; b < blocks; b += nt) mx = max(mx, ml[2 * b]);
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY;
    for (uint i = 0; i < (nt + 31) / 32; ++i) M = max(M, red[i]);   // max: exact in any order
    float sink = p.sinks ? sinks[h] : -INFINITY;
    if (p.sinks) M = max(M, sink);

    uint hd = p.headDim, S = qsa_merge_subsets(blocks - first, hd);
    uint sub = tid / hd, d = tid % hd;
    if (sub < S) {
        float acc = 0.0f, L = 0.0f;
        for (uint b = first + sub; b < blocks; b += S) {
            float m = ml[2 * b];
            float w = m == -INFINITY ? 0.0f : exp(m - M);
            L = fma(ml[2 * b + 1], w, L);
            acc = fma(partO[(base + b) * hd + d], w, acc);
        }
        part[tid] = acc;
        if (d == 0) lpart[sub] = L;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < hd) {
        float acc = 0.0f, L = 0.0f;
        for (uint i = 0; i < S; ++i) { acc += part[i * hd + tid]; L += lpart[i]; }
        if (p.sinks) L += exp(sink - M);
        dst[h * hd + tid] = acc / L;
    }
}

// Grid: (heads, tokens) x kQSAMergeThreads.
kernel void qsa_attention_merge(device const float *partO      [[buffer(0)]],
                                device const float *partML     [[buffer(1)]],
                                device float *out              [[buffer(2)]],
                                constant QSASplitParams &p     [[buffer(3)]],
                                device const float *sinks      [[buffer(4)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint3 tid3 [[thread_position_in_threadgroup]],
                                uint3 ntg  [[threads_per_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]],
                                uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[kQSAMergeThreads], lpart[kQSAMergeSubsets], red[kQSAMergeThreads / 32];
    uint h = tg.x, t = tg.y;
    if (h >= p.heads || t >= p.tokens) return;
    qsa_merge_token(partO, partML, out + t * p.heads * p.headDim, t, p.startPos + t, h, p, sinks, part, lpart, red,
                    tid3.x, ntg.x, lane, sg);
}

// The merge for qsa_attention_split_multi's partials: output row r.
// Grid: (heads, rows) x kQSAMergeThreads.
kernel void qsa_attention_merge_multi(device const float *partO      [[buffer(0)]],
                                      device const float *partML     [[buffer(1)]],
                                      device float *out              [[buffer(2)]],
                                      constant QSASplitParams &p     [[buffer(3)]],
                                      constant QSASequence *seqs     [[buffer(4)]],
                                      constant uint &count           [[buffer(5)]],
                                      device const float *sinks      [[buffer(6)]],
                                      uint3 tg   [[threadgroup_position_in_grid]],
                                      uint3 tid3 [[thread_position_in_threadgroup]],
                                      uint3 ntg  [[threads_per_threadgroup]],
                                      uint lane  [[thread_index_in_simdgroup]],
                                      uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[kQSAMergeThreads], lpart[kQSAMergeSubsets], red[kQSAMergeThreads / 32];
    uint h = tg.x, r = tg.y;
    if (h >= p.heads || r >= p.tokens) return;
    uint i = qsa_find_sequence(seqs, count, r);
    if (i >= count) return;
    qsa_merge_token(partO, partML, out + r * p.heads * p.headDim, r, seqs[i].startPos + (r - seqs[i].row0), h, p,
                    sinks, part, lpart, red, tid3.x, ntg.x, lane, sg);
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
