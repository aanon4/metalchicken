#include "../include/attention.h"

// ---- split-key attention: the merge -----------------------------------------------------
//
// attention/decode (generation steps) and attention/matrix (prompt chunks) cut the keys
// into blocks of kQSASplitKeys at absolute positions and write each block's unnormalised
// partial for every head: m = max score, l = sum_j e_j, o = sum_j e_j v_j with
// e_j = exp(s_j - m) (a block with nothing to see: m = -inf, l = 0; blocks past the token's
// position or before its window are not written, nor read here). These kernels combine a
// token's blocks in block order. Each token is computed on its own and block boundaries do
// not depend on the chunk, so results do not depend on how a sequence is chunked. The
// summation order differs from the reference (attention/attention_ref; close, not equal).

constant uint kQSAMergeThreads = 1024;     // threads per merge threadgroup (AttentionScratch.mergeThreads)
constant uint kQSAMergeSubsets = 64;       // block subsets of a merge, at most
constant uint kQSAMergeBlocksPerSubset = 8;

// Block subsets for merging `blocks` blocks of headDim `hd` (=
// AttentionScratch.mergeSubsets).
static inline uint qsa_merge_subsets(uint blocks, uint hd) {
    return clamp(blocks / kQSAMergeBlocksPerSubset, 1u, min(kQSAMergeThreads / hd, kQSAMergeSubsets));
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

// The merge for qsa_attention_decode_multi's partials: output row r.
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
