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
constant uint kQSAMergeThreads = 256;      // threads per merge threadgroup (Ops.qsaMergeThreads)

// Partial of block b for one token at position `pos` and head h = kv *
// (heads / kvHeads) + sg: m = max score, l = sum_j e_j, o = sum_j e_j v_j
// with e_j = exp(s_j - m), keys in position order (masked keys skipped; an
// empty block has m = -inf, l = 0). Scores first (into threadgroup memory),
// then the weighted values, so no running rescale. Blocks past the token's
// position are not written (the merge does not read them). Simdgroup sg
// takes the query heads sg, sg + simdgroups, ... of the KV head (each head
// computed alone, so the threadgroup size does not change a bit).
// qt: the token's query row [heads, headDim]; sel: its row of `selected`;
// partials at slots (tokenRow * heads + h) * maxBlocks + b.
// R = dims per lane, a compile-time constant (instantiated for 1, 2, 4, 8
// and 16; the host picks the smallest with 32 R >= headDim) so the per-lane
// arrays stay in registers.
template <uint R>
static inline void qsa_split_block(device const float *qt, device const float *kCache, device const float *vCache,
                                   device const uchar *sel, device float *partO, device float *partML,
                                   uint tokenRow, uint pos, uint kv, uint b, constant QSASplitParams &p,
                                   bool hasIndexer, threadgroup float (*scores)[kQSASplitKeys],
                                   uint lane, uint sg, uint nsg)
{
    uint perKV = p.heads / p.kvHeads;
    uint j0 = b * kQSASplitKeys;
    if (j0 > pos) return;
    uint j1 = min(j0 + kQSASplitKeys, pos + 1);
    uint lo = qsa_window_start(pos, p);
    if (j1 <= lo) return;   // before the window: not written, not merged
    uint complete = (pos + 1) / p.ratio;
    uint row = p.kvHeads * p.headDim;

    for (uint hl = sg; hl < perKV; hl += nsg) {
        uint h = kv * perKV + hl;
        float qv[R];
        device const float *qh = qt + h * p.headDim;
        for (uint m = 0; m < R; ++m) {
            uint d = lane + 32 * m;
            qv[m] = d < p.headDim ? qh[d] : 0.0f;
        }

        float mx = -INFINITY;
        for (uint j = j0; j < j1; ++j) {
            bool skip = j < lo;
            if (!skip && hasIndexer) {
                uint g = j / p.ratio;
                skip = g < complete && sel[g] == 0;
            }
            float s = -INFINITY;
            if (!skip) {
                device const float *k = kCache + j * row + kv * p.headDim;
                float d = 0.0f;
                for (uint m = 0; m < R; ++m) { uint e = lane + 32 * m; if (e < p.headDim) d += qv[m] * k[e]; }
                s = simd_sum(d) * p.scale;
            }
            if (lane == 0) scores[hl][j - j0] = s;
            mx = max(mx, s);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float acc[R];
        for (uint m = 0; m < R; ++m) acc[m] = 0.0f;
        float l = 0.0f;
        if (mx > -INFINITY) {
            for (uint j = j0; j < j1; ++j) {
                float s = scores[hl][j - j0];
                if (s == -INFINITY) continue;
                float e = exp(s - mx);
                l += e;
                device const float *v = vCache + j * row + kv * p.headDim;
                for (uint m = 0; m < R; ++m) { uint d = lane + 32 * m; if (d < p.headDim) acc[m] = fma(e, v[d], acc[m]); }
            }
        }
        uint slot = (tokenRow * p.heads + h) * p.maxBlocks + b;
        device float *o = partO + slot * p.headDim;
        for (uint m = 0; m < R; ++m) { uint d = lane + 32 * m; if (d < p.headDim) o[d] = acc[m]; }
        if (lane == 0) { partML[2 * slot] = mx; partML[2 * slot + 1] = l; }
    }
}

// One sequence: tokens from p.startPos. Grid: (kvHeads, blocks, tokens) x
// (32 * simdgroups), simdgroups <= heads / kvHeads.
template <uint R>
kernel void qsa_attention_split(device const float *q          [[buffer(0)]],
                                device const float *kCache     [[buffer(1)]],
                                device const float *vCache     [[buffer(2)]],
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
    qsa_split_block<R>(q + t * p.heads * p.headDim, kCache, vCache, selected + t * p.groups, partO, partML,
                       t, p.startPos + t, tg.x, tg.y, p, p.hasIndexer != 0, scores, lane, sg, nsg);
}

// Several sequences of a batched step (decode-sized), each with its own
// caches: row r of q (and of the partials and the output) belongs to the
// sequence whose rows [row0, row0 + tokens) hold it. Per (token, head,
// block) the same code as qsa_attention_split, so the same bits.
struct QSASequence {
    ulong keys, values, selected;   // device float *, device float *, device uchar * (row 0 of this sequence)
    uint row0, tokens, startPos;
    uint groups;                    // row width of its `selected`
    uint hasIndexer;
    uint pad;
};

static inline uint qsa_find_sequence(constant QSASequence *seqs, uint count, uint r) {
    for (uint i = 0; i < count; ++i) if (r >= seqs[i].row0 && r < seqs[i].row0 + seqs[i].tokens) return i;
    return count;
}

// p.tokens = rows of the step, p.startPos unused. Grid: (kvHeads, max
// blocks, rows) x (32 * simdgroups).
template <uint R>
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
    qsa_split_block<R>(q + r * p.heads * p.headDim, (device const float *)s.keys, (device const float *)s.values,
                       (device const uchar *)s.selected + t * s.groups, partO, partML, r, s.startPos + t,
                       tg.x, tg.y, p, s.hasIndexer != 0, scores, lane, sg, nsg);
}

// out[t, h*hd + d] = (sum_b o_b[d] w_b) / (sum_b l_b w_b), w_b = exp(m_b - M),
// M = max_b m_b, over the blocks up to the token's position, in block
// order. Block weights are computed once per chunk of kQSAMergeThreads
// blocks into threadgroup memory. With sinks, head h's sink logit joins M
// and adds exp(sink - M) to the denominator after the blocks (a block with
// m = sink, l = 1, o = 0). One token (partials at tokenRow, output row dst)
// at position pos.
static inline void qsa_merge_token(device const float *partO, device const float *partML, device float *dst,
                                   uint tokenRow, uint pos, uint h, constant QSASplitParams &p,
                                   device const float *sinks, threadgroup float *weights, uint tid)
{
    uint blocks = pos / kQSASplitKeys + 1;
    uint first = qsa_window_start(pos, p) / kQSASplitKeys;   // blocks before the window were not written
    uint base = (tokenRow * p.heads + h) * p.maxBlocks;
    device const float *ml = partML + 2 * base;
    float M = -INFINITY;
    for (uint b = first; b < blocks; ++b) M = max(M, ml[2 * b]);
    float sink = p.sinks ? sinks[h] : -INFINITY;
    if (p.sinks) M = max(M, sink);

    float acc[2] = {0.0f, 0.0f};
    float L = 0.0f;
    for (uint c0 = first; c0 < blocks; c0 += kQSAMergeThreads) {
        uint c1 = min(c0 + kQSAMergeThreads, blocks);
        if (c0 + tid < c1) {
            float m = ml[2 * (c0 + tid)];
            weights[tid] = m == -INFINITY ? 0.0f : exp(m - M);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = c0; b < c1; ++b) {
            float w = weights[b - c0];
            L = fma(ml[2 * b + 1], w, L);
            device const float *o = partO + (base + b) * p.headDim;
            for (uint m = 0; m < 2; ++m) {
                uint d = tid + kQSAMergeThreads * m;
                if (d < p.headDim) acc[m] = fma(o[d], w, acc[m]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.sinks) L += exp(sink - M);
    dst += h * p.headDim;
    for (uint m = 0; m < 2; ++m) {
        uint d = tid + kQSAMergeThreads * m;
        if (d < p.headDim) dst[d] = acc[m] / L;
    }
}

// Grid: (heads, tokens) x kQSAMergeThreads.
kernel void qsa_attention_merge(device const float *partO      [[buffer(0)]],
                                device const float *partML     [[buffer(1)]],
                                device float *out              [[buffer(2)]],
                                constant QSASplitParams &p     [[buffer(3)]],
                                device const float *sinks      [[buffer(4)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup float weights[kQSAMergeThreads];
    uint h = tg.x, t = tg.y;
    if (h >= p.heads || t >= p.tokens) return;
    qsa_merge_token(partO, partML, out + t * p.heads * p.headDim, t, p.startPos + t, h, p, sinks, weights, tid3.x);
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
                                      uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup float weights[kQSAMergeThreads];
    uint h = tg.x, r = tg.y;
    if (h >= p.heads || r >= p.tokens) return;
    uint i = qsa_find_sequence(seqs, count, r);
    if (i >= count) return;
    qsa_merge_token(partO, partML, out + r * p.heads * p.headDim, r, seqs[i].startPos + (r - seqs[i].row0), h, p,
                    sinks, weights, tid3.x);
}

#define INSTANTIATE_QSA_SPLIT(SUFFIX, R)                                                                      \
template [[host_name("qsa_attention_split_" SUFFIX)]] kernel void qsa_attention_split<R>(                 \
    device const float *, device const float *, device const float *, device const uchar *, device float *,  \
    device float *, constant QSASplitParams &, uint3, uint, uint, uint);                                     \
template [[host_name("qsa_attention_split_multi_" SUFFIX)]] kernel void qsa_attention_split_multi<R>(     \
    device const float *, constant QSASequence *, constant uint &, device float *, device float *,           \
    constant QSASplitParams &, uint3, uint, uint, uint);

INSTANTIATE_QSA_SPLIT("r1", 1)
INSTANTIATE_QSA_SPLIT("r2", 2)
INSTANTIATE_QSA_SPLIT("r4", 4)
INSTANTIATE_QSA_SPLIT("r8", 8)
INSTANTIATE_QSA_SPLIT("r16", 16)
