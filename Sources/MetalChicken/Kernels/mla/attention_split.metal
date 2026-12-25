#include "../include/common.h"

// Decode-oriented MLA attention; mla/attention_ref.metal stays the reference.
// Same buffers, parameters and output layout as the reference kernels.
// Reductions run in a fixed order (deterministic, identical on every node);
// each (head, token) is computed independently, so chunking changes nothing.

constant uint kAttnThreads = 256;
constant uint kAttnSimdgroups = kAttnThreads / 32;
constant uint kSplitKeys = 64;    // keys per block (MLAAttention.splitKeys)

struct SplitParams {
    uint tokens;       // tokens in this group
    uint heads;
    uint kvLora;
    uint rope;
    uint entryWidth;
    uint qkHead;
    uint nope;
    uint maxSplits;    // partial-buffer stride (blocks per (token, head))
    float scale;
    uint tokensPerGroup;   // mla_attention_split_hb: tokens per threadgroup
};

// Split-key attention over the latent cache (flash-decoding). One
// threadgroup per (head, block of kSplitKeys keys, token); a block lies in
// the token's causal range or the threadgroup does nothing. Writes the
// block's unnormalised output sum_s e_s * latent_s with e_s = exp(score_s - m)
// and (m, l = sum_s e_s). Block boundaries are absolute key positions, so a
// token's result does not depend on how a prompt was chunked.
// Grid: (heads, blocks, tokens) x kAttnThreads.
kernel void mla_attention_split(device const float *qAbs       [[buffer(0)]],
                                device const float *q          [[buffer(1)]],
                                device const float *cache      [[buffer(2)]],
                                device const int *positions    [[buffer(3)]],
                                device float *partO            [[buffer(4)]],
                                device float *partML           [[buffer(5)]],
                                constant SplitParams &p        [[buffer(6)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]],
                                uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint h = tg.x, blk = tg.y, t = tg.z;
    if (h >= p.heads || t >= p.tokens) return;
    uint n = uint(positions[t]) + 1;
    uint s0 = blk * kSplitKeys;
    if (s0 >= n) return;                       // block beyond this token's keys
    uint len = min(kSplitKeys, n - s0);
    device const float *qa = qAbs + (t * p.heads + h) * p.kvLora;
    device const float *qr = q + (t * p.heads + h) * p.qkHead + p.nope;
    threadgroup float sc[kSplitKeys];
    threadgroup float buf[kAttnSimdgroups];

    float localMax = -INFINITY;
    for (uint i = sg; i < len; i += kAttnSimdgroups) {
        device const float *row = cache + (s0 + i) * p.entryWidth;
        float acc = 0.0f;
        for (uint c = lane; c < p.kvLora; c += 32) acc = fma(qa[c], row[c], acc);
        for (uint j = lane; j < p.rope; j += 32) acc = fma(qr[j], row[p.kvLora + j], acc);
        float score = simd_sum(acc) * p.scale;
        if (lane == 0) sc[i] = score;
        localMax = max(localMax, score);
    }
    if (lane == 0) buf[sg] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = buf[0];
    for (uint s = 1; s < kAttnSimdgroups; ++s) m = max(m, buf[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localSum = 0.0f;
    for (uint i = tid; i < len; i += kAttnThreads) {
        float e = exp(sc[i] - m);
        sc[i] = e;
        localSum += e;
    }
    localSum = simd_sum(localSum);
    if (lane == 0) buf[sg] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = 0.0f;
    for (uint s = 0; s < kAttnSimdgroups; ++s) l += buf[s];

    uint part = (t * p.heads + h) * p.maxSplits + blk;
    device float *o = partO + part * p.kvLora;
    for (uint c = tid; c < p.kvLora; c += kAttnThreads) {
        float acc = 0.0f;
        for (uint i = 0; i < len; ++i) acc = fma(sc[i], cache[(s0 + i) * p.entryWidth + c], acc);
        o[c] = acc;
    }
    if (tid == 0) { partML[2 * part] = m; partML[2 * part + 1] = l; }
}

// Head-batched split-key attention on the simdgroup matrix units: one
// threadgroup per (block of kSplitKeys keys, group of tokensPerGroup tokens)
// computes every head of those tokens, so each latent cache row is read once
// for all of them (MLA's cache is shared by the heads). Rows r of the query
// matrix are (token, head) pairs, r = (t - t0) * heads + h: contiguous in
// qAbs [t, h, kvLora], q [t, h, qkHead] and the partials. S = Q K^T for
// [rows x keys] and O = P V for [rows x kvLora] as 8x8 matrix products; per
// row softmax over the block in between. heads % 8 == 0, so every 8-row tile
// belongs to one token; a tile's arithmetic does not depend on the group
// size, so results are bit-identical for any tokensPerGroup.
// Same partial layout and merge as mla_attention_split.
// Requires heads % 8 == 0, heads * tokensPerGroup <= kHBMaxRows,
// kvLora % 8 == 0, rope % 8 == 0, and the cache readable up to a whole
// block past any position (KVCache pads and zero-fills): keys past a
// token's last position are masked to probability 0 and their (finite) rows
// contribute nothing.
// Grid: (blocks, ceil(tokens / tokensPerGroup)) x any multiple of 32 threads
// (results do not depend on it).
constant uint kHBMaxRows = 64;

// The threadgroup's work: block blk for the tokens t0 .. t0 + tokensPerGroup
// of the dispatch, whose keys are in `cache`; S is its threadgroup buffer.
template <bool Paired>
static inline void mla_split_hb_group(device const float *qAbs, device const float *q, device const float *cache,
                                      device const int *positions, device float *partO, device float *partML,
                                      constant SplitParams &p, uint blk, uint t0, threadgroup float *S,
                                      uint lane, uint sg, uint nsg)
{
    uint H = p.heads, W = p.entryWidth;
    uint nt = min(p.tokensPerGroup, p.tokens - t0);         // tokens in this group
    uint s0 = blk * kSplitKeys;
    uint maxN = 0;                                           // uniform: every thread reads the same
    for (uint i = 0; i < nt; ++i) maxN = max(maxN, uint(positions[t0 + i]) + 1);
    if (s0 >= maxN) return;
    auto lenOf = [&](uint i) {                               // keys of this block for token t0 + i
        uint n = uint(positions[t0 + i]) + 1;
        return n > s0 ? min(kSplitKeys, n - s0) : 0u;
    };

    device const float *qa = qAbs + t0 * H * p.kvLora;                 // [rows, kvLora]
    device const float *qr = q + t0 * H * p.qkHead + p.nope;           // [rows, rope], row stride qkHead
    device const float *kb = cache + s0 * W;                           // block rows [keys, W]
    uint R = nt * H;

    // Phase 1: S[r, s] = q_r . k_s (latent part, then rope part). Paired: a
    // simdgroup takes row tiles (rt, rt + 1) for one key tile, loading each key
    // tile once per k step for both (better with many threadgroups); unpaired:
    // one row tile (more independent work when threadgroups are few). Each
    // tile's own arithmetic is the same either way, so results are identical.
    uint rTiles = R / 8, sTiles = kSplitKeys / 8;
    uint step = Paired ? 2 : 1, rGroups = (rTiles + step - 1) / step;
    for (uint tile = sg; tile < rGroups * sTiles; tile += nsg) {
        uint rt = step * (tile / sTiles), st = tile % sTiles;
        bool live0 = lenOf(8 * rt / H) > 8 * st;                              // else keys all masked
        bool live1 = Paired && rt + 1 < rTiles && lenOf(8 * (rt + 1) / H) > 8 * st;
        if (!live0 && !live1) continue;
        simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f), acc1 = acc0;
        simdgroup_float8x8 a0, a1, b;
        for (uint c = 0; c < p.kvLora; c += 8) {
            simdgroup_load(b, kb, W, ulong2(c, 8 * st), true);
            simdgroup_load(a0, qa, p.kvLora, ulong2(c, 8 * rt));
            simdgroup_multiply_accumulate(acc0, a0, b, acc0);
            if (live1) {
                simdgroup_load(a1, qa, p.kvLora, ulong2(c, 8 * rt + 8));
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
        }
        for (uint j = 0; j < p.rope; j += 8) {
            simdgroup_load(b, kb + p.kvLora, W, ulong2(j, 8 * st), true);
            simdgroup_load(a0, qr, p.qkHead, ulong2(j, 8 * rt));
            simdgroup_multiply_accumulate(acc0, a0, b, acc0);
            if (live1) {
                simdgroup_load(a1, qr, p.qkHead, ulong2(j, 8 * rt + 8));
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
        }
        if (live0) simdgroup_store(acc0, S, kSplitKeys, ulong2(8 * st, 8 * rt));
        if (live1) simdgroup_store(acc1, S, kSplitKeys, ulong2(8 * st, 8 * rt + 8));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: per row, softmax over the block (keys past the token's len masked).
    for (uint r = sg; r < R; r += nsg) {
        uint len = lenOf(r / H);
        threadgroup float *row = S + r * kSplitKeys;
        if (len == 0) {                                      // block past this token: unused
            for (uint i = lane; i < kSplitKeys; i += 32) row[i] = 0.0f;
            continue;
        }
        float mx = -INFINITY;
        for (uint i = lane; i < kSplitKeys; i += 32) {
            float v = i < len ? row[i] * p.scale : -INFINITY;
            row[i] = v;
            mx = max(mx, v);
        }
        mx = simd_max(mx);
        float l = 0.0f;
        for (uint i = lane; i < kSplitKeys; i += 32) {
            float e = exp(row[i] - mx);   // masked keys hold -inf: e = 0
            row[i] = e;
            l += e;
        }
        l = simd_sum(l);
        if (lane == 0) {
            uint part = (t0 * H + r) * p.maxSplits + blk;
            partML[2 * part] = mx;
            partML[2 * part + 1] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: O[r, c] = sum_s P[r, s] v_s[c] into the partials.
    device float *po = partO + (t0 * H * p.maxSplits + blk) * p.kvLora;  // row r at stride maxSplits * kvLora
    uint cTiles = p.kvLora / 8;
    for (uint tile = sg; tile < rGroups * cTiles; tile += nsg) {   // row tiles grouped as in phase 1
        uint rt = step * (tile / cTiles), ct = tile % cTiles;
        bool live0 = lenOf(8 * rt / H) > 0;
        bool live1 = Paired && rt + 1 < rTiles && lenOf(8 * (rt + 1) / H) > 0;
        if (!live0 && !live1) continue;
        simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f), acc1 = acc0;
        simdgroup_float8x8 a0, a1, b;
        for (uint s = 0; s < kSplitKeys; s += 8) {
            simdgroup_load(b, kb, W, ulong2(8 * ct, s));
            simdgroup_load(a0, S, kSplitKeys, ulong2(s, 8 * rt));
            simdgroup_multiply_accumulate(acc0, a0, b, acc0);
            if (live1) {
                simdgroup_load(a1, S, kSplitKeys, ulong2(s, 8 * rt + 8));
                simdgroup_multiply_accumulate(acc1, a1, b, acc1);
            }
        }
        if (live0) simdgroup_store(acc0, po, p.maxSplits * p.kvLora, ulong2(8 * ct, 8 * rt));
        if (live1) simdgroup_store(acc1, po, p.maxSplits * p.kvLora, ulong2(8 * ct, 8 * rt + 8));
    }
}

template <bool Paired>
kernel void mla_attention_split_hb(device const float *qAbs       [[buffer(0)]],
                                   device const float *q          [[buffer(1)]],
                                   device const float *cache      [[buffer(2)]],
                                   device const int *positions    [[buffer(3)]],
                                   device float *partO            [[buffer(4)]],
                                   device float *partML           [[buffer(5)]],
                                   constant SplitParams &p        [[buffer(6)]],
                                   uint2 tg   [[threadgroup_position_in_grid]],
                                   uint lane  [[thread_index_in_simdgroup]],
                                   uint sg    [[simdgroup_index_in_threadgroup]],
                                   uint nsg   [[simdgroups_per_threadgroup]])
{
    // (Threadgroup memory is at the limit with S: keys per token come from positions.)
    threadgroup float S[kHBMaxRows * kSplitKeys];
    mla_split_hb_group<Paired>(qAbs, q, cache, positions, partO, partML, p, tg.x, tg.y * p.tokensPerGroup, S,
                               lane, sg, nsg);
}

// Batched steps: the dispatch's rows belong to several sequences, each with
// its own cache; seqs gives each one's rows and cache address (the host
// declares the caches with useResource). One token per threadgroup
// (p.tokensPerGroup = 1), so each threadgroup runs exactly the code of
// mla_attention_split_hb for one token over its own cache: the same bits
// (results do not depend on tokensPerGroup).
struct MLASequence {
    ulong cache;          // device const float *
    uint row0, tokens;
};

template <bool Paired>
kernel void mla_attention_split_hb_multi(device const float *qAbs       [[buffer(0)]],
                                         device const float *q          [[buffer(1)]],
                                         constant MLASequence *seqs     [[buffer(2)]],
                                         device const int *positions    [[buffer(3)]],
                                         device float *partO            [[buffer(4)]],
                                         device float *partML           [[buffer(5)]],
                                         constant SplitParams &p        [[buffer(6)]],
                                         constant uint &count           [[buffer(7)]],
                                         uint2 tg   [[threadgroup_position_in_grid]],
                                         uint lane  [[thread_index_in_simdgroup]],
                                         uint sg    [[simdgroup_index_in_threadgroup]],
                                         uint nsg   [[simdgroups_per_threadgroup]])
{
    threadgroup float S[kHBMaxRows * kSplitKeys];
    uint t = tg.y;
    if (t >= p.tokens) return;
    uint i = 0;
    while (i < count && !(t >= seqs[i].row0 && t < seqs[i].row0 + seqs[i].tokens)) ++i;
    if (i >= count) return;
    mla_split_hb_group<Paired>(qAbs, q, (device const float *)seqs[i].cache, positions, partO, partML, p, tg.x, t,
                               S, lane, sg, nsg);
}

template [[host_name("mla_attention_split_hb")]] kernel void mla_attention_split_hb<false>(
    device const float *, device const float *, device const float *, device const int *, device float *,
    device float *, constant SplitParams &, uint2, uint, uint, uint);
template [[host_name("mla_attention_split_hb_paired")]] kernel void mla_attention_split_hb<true>(
    device const float *, device const float *, device const float *, device const int *, device float *,
    device float *, constant SplitParams &, uint2, uint, uint, uint);
template [[host_name("mla_attention_split_hb_multi")]] kernel void mla_attention_split_hb_multi<false>(
    device const float *, device const float *, constant MLASequence *, device const int *, device float *,
    device float *, constant SplitParams &, constant uint &, uint2, uint, uint, uint);
template [[host_name("mla_attention_split_hb_multi_paired")]] kernel void mla_attention_split_hb_multi<true>(
    device const float *, device const float *, constant MLASequence *, device const int *, device float *,
    device float *, constant SplitParams &, constant uint &, uint2, uint, uint, uint);

constant uint kMergeThreads = 128;   // columns per threadgroup (one per thread)

// Merges a token's blocks in block order: M = max m_b, L = sum l_b e^(m_b - M),
// out = (sum o_b e^(m_b - M)) / L. The block weights e^(m_b - M) are computed
// once per chunk of kMergeThreads blocks into threadgroup memory; each
// column sums its blocks in order. Grid: (heads, tokens, ceil(kvLora /
// kMergeThreads)) x kMergeThreads (columns split over threadgroups so a
// decode step's few heads still fill the GPU).
kernel void mla_attention_merge(device const float *partO      [[buffer(0)]],
                                device const float *partML     [[buffer(1)]],
                                device const int *positions    [[buffer(2)]],
                                device float *outLatent        [[buffer(3)]],
                                constant SplitParams &p        [[buffer(4)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]])
{
    uint h = tg.x, t = tg.y, c = tg.z * kMergeThreads + tid;
    if (h >= p.heads || t >= p.tokens) return;
    uint blocks = (uint(positions[t]) + kSplitKeys) / kSplitKeys;   // ceil((pos + 1) / kSplitKeys)
    uint base = (t * p.heads + h) * p.maxSplits;
    float M = -INFINITY;
    for (uint b = 0; b < blocks; ++b) M = max(M, partML[2 * (base + b)]);
    float L = 0.0f;
    for (uint b = 0; b < blocks; ++b) L += partML[2 * (base + b) + 1] * exp(partML[2 * (base + b)] - M);
    threadgroup float wgt[kMergeThreads];
    float acc = 0.0f;
    for (uint b0 = 0; b0 < blocks; b0 += kMergeThreads) {
        uint nb = min(kMergeThreads, blocks - b0);
        if (tid < nb) wgt[tid] = exp(partML[2 * (base + b0 + tid)] - M);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c < p.kvLora)
            for (uint b = 0; b < nb; ++b) acc = fma(partO[(base + b0 + b) * p.kvLora + c], wgt[b], acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (c < p.kvLora) outLatent[(t * p.heads + h) * p.kvLora + c] = acc * (1.0f / L);
}
