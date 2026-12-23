#include <metal_stdlib>
using namespace metal;

// Decode-oriented MLA kernels; attention_ref.metal stays the reference.
// Same buffers, parameters and output layout as the reference kernels.
// Reductions run in a fixed order (deterministic, identical on every node);
// each (head, token) is computed independently, so chunking changes nothing.

struct AbsorbQParams {
    uint tokens;
    uint heads;
    uint nope;
    uint vDim;
    uint qkHead;
    uint kvLora;
};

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
    uint blk = tg.x, t0 = tg.y * p.tokensPerGroup;
    uint H = p.heads, W = p.entryWidth;
    uint nt = min(p.tokensPerGroup, p.tokens - t0);         // tokens in this group
    uint s0 = blk * kSplitKeys;
    uint maxN = 0;                                           // uniform: every thread reads the same
    for (uint i = 0; i < nt; ++i) maxN = max(maxN, uint(positions[t0 + i]) + 1);
    if (s0 >= maxN) return;
    // (Threadgroup memory is at the limit with S: keys per token come from positions.)
    threadgroup float S[kHBMaxRows * kSplitKeys];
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

template [[host_name("mla_attention_split_hb")]] kernel void mla_attention_split_hb<false>(
    device const float *, device const float *, device const float *, device const int *, device float *,
    device float *, constant SplitParams &, uint2, uint, uint, uint);
template [[host_name("mla_attention_split_hb_paired")]] kernel void mla_attention_split_hb<true>(
    device const float *, device const float *, device const float *, device const int *, device float *,
    device float *, constant SplitParams &, uint2, uint, uint, uint);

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

// out[t, h*v + i] = sum_c outLatent[t, h, c] * W_UV[h][i, c].
// One simdgroup per (i, h, t); lanes over 8-element words of the row.
// Threadgroups: (ceil(vDim / 4), heads, tokens) x 128. Requires kvLora % 8 == 0
// and, for BF16, 4-byte aligned rows (checked on the host).
struct Row8F32 {
    typedef float storage;
    static void load(device const float *p, uint e, thread float *w) { for (uint j = 0; j < 8; ++j) w[j] = p[e + j]; }
};
struct Row8BF16 {
    typedef ushort storage;
    static void load(device const ushort *p, uint e, thread float *w) {
        device const uint *u = (device const uint *)(p + e);
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            w[2 * j] = as_type<float>(v << 16);
            w[2 * j + 1] = as_type<float>(v & 0xffff0000u);
        }
    }
};

constant uint kExpandRows = 4;

template <typename L>
kernel void mla_expand_v_fast(device const float *outLatent          [[buffer(0)]],
                              device const typename L::storage *w    [[buffer(1)]],
                              device float *out                      [[buffer(2)]],
                              constant AbsorbQParams &p              [[buffer(3)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint i = tg.x * kExpandRows + sg, h = tg.y, t = tg.z;
    if (i >= p.vDim) return;
    device const float *ol = outLatent + (t * p.heads + h) * p.kvLora;
    uint row = (h * (p.nope + p.vDim) + p.nope + i) * p.kvLora;
    float acc = 0.0f, wv[8];
    for (uint k = lane; k < p.kvLora / 8; k += 32) {
        L::load(w, row + 8 * k, wv);
        for (uint j = 0; j < 8; ++j) acc = fma(wv[j], ol[8 * k + j], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[(t * p.heads + h) * p.vDim + i] = acc;
}

template [[host_name("mla_expand_v_fast_f32")]] kernel void mla_expand_v_fast<Row8F32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3, uint, uint);
template [[host_name("mla_expand_v_fast_bf16")]] kernel void mla_expand_v_fast<Row8BF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3, uint, uint);

// qAbs[t, h, c] = sum_n q[t, h, n] W_UK[h][n, c] (decode). W_UK rows run
// along c, so each thread owns 8 consecutive c (one 8-element word per n)
// and the threadgroup's 8 simdgroups take n = sg, sg + 8, ...; their partial
// sums are added in simdgroup order through threadgroup memory. Fixed order:
// deterministic. Threadgroups: (ceil(kvLora / kAbsorbCols), heads, tokens)
// x 256. Requires kvLora % 8 == 0 and, for BF16, 4-byte aligned rows.
constant uint kAbsorbCols = 256;              // 32 lanes x 8 columns
constant uint kAbsorbSimdgroups = 8;

template <typename L>
kernel void mla_absorb_q_fast(device const float *q                  [[buffer(0)]],
                              device const typename L::storage *w    [[buffer(1)]],
                              device float *qAbs                     [[buffer(2)]],
                              constant AbsorbQParams &p              [[buffer(3)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tg.y, t = tg.z;
    uint c0 = tg.x * kAbsorbCols + 8 * lane;
    bool ok = c0 < p.kvLora;
    device const float *qh = q + (t * p.heads + h) * p.qkHead;
    uint row0 = h * (p.nope + p.vDim);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (ok) {
        float wv[8];
        for (uint n = sg; n < p.nope; n += kAbsorbSimdgroups) {
            L::load(w, (row0 + n) * p.kvLora + c0, wv);
            float qn = qh[n];
            for (uint j = 0; j < 8; ++j) acc[j] = fma(qn, wv[j], acc[j]);
        }
    }
    threadgroup float part[kAbsorbSimdgroups * kAbsorbCols];
    for (uint j = 0; j < 8; ++j) part[sg * kAbsorbCols + 8 * lane + j] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = tg.x * kAbsorbCols + tid;
    if (c < p.kvLora) {
        float sum = 0.0f;
        for (uint s = 0; s < kAbsorbSimdgroups; ++s) sum += part[s * kAbsorbCols + tid];
        qAbs[(t * p.heads + h) * p.kvLora + c] = sum;
    }
}

template [[host_name("mla_absorb_q_fast_f32")]] kernel void mla_absorb_q_fast<Row8F32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3, uint, uint, uint);
template [[host_name("mla_absorb_q_fast_bf16")]] kernel void mla_absorb_q_fast<Row8BF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3, uint, uint, uint);

// ---- fused KV/query preparation --------------------------------------------
//
// One dispatch for what the reference path does in three: rms_norm of the
// latent (ops.metal) into the cache row, rope of the key into the cache row,
// and rope of every head's query in place (attention_ref.metal). Each step
// uses the same arithmetic as the kernel it replaces, so results are
// bit-identical. One threadgroup of kNormThreads per token.

constant uint kPrepThreads = 256;   // = kNormThreads in ops.metal (fixes the norm's reduction order)

struct PrepParams {
    uint tokens;
    uint heads;
    uint kvLora;
    uint rope;           // rotary dims (key and per query head)
    uint entryWidth;     // elements per kvA row and cache row
    uint qkHead;         // elements per query head
    uint nope;           // query offset of the rotary dims within a head
    uint interleaved;    // 1: pairs (2i, 2i+1); 0: pairs (i, i + rope/2)
    float attnFactor;
    float eps;
};

struct NormF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};
struct NormBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

// As attention_ref.metal's rope for one pair.
static inline void rope_pair(device const float *src, device float *dst, uint i, uint half_, bool interleaved,
                             float position, device const float *invFreq, float attnFactor) {
    float angle = position * invFreq[i];
    float c = cos(angle) * attnFactor, s = sin(angle) * attnFactor;
    uint a = interleaved ? 2 * i : i;
    uint b = interleaved ? 2 * i + 1 : i + half_;
    float x0 = src[a], x1 = src[b];
    dst[a] = x0 * c - x1 * s;
    dst[b] = x1 * c + x0 * s;
}

template <typename L>
kernel void mla_prepare(device const float *kvA                  [[buffer(0)]],
                        device const typename L::storage *normW  [[buffer(1)]],
                        device float *cache                      [[buffer(2)]],   // first token's row
                        device float *q                          [[buffer(3)]],
                        device const int *positions              [[buffer(4)]],
                        device const float *invFreq              [[buffer(5)]],
                        constant PrepParams &p                   [[buffer(6)]],
                        uint t    [[threadgroup_position_in_grid]],
                        uint tid  [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (t >= p.tokens) return;
    device const float *xr = kvA + t * p.entryWidth;
    device float *row = cache + t * p.entryWidth;
    // Latent rms_norm (as ops.metal's rms_norm).
    float ss = 0.0f;
    for (uint i = tid; i < p.kvLora; i += kPrepThreads) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    threadgroup float partial[kPrepThreads / 32];
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kPrepThreads / 32; ++s) total += partial[s];
    float inv = rsqrt(total / float(p.kvLora) + p.eps);
    for (uint i = tid; i < p.kvLora; i += kPrepThreads) row[i] = L::load(normW, i) * (xr[i] * inv);
    // Rope: the key (pairs 0..half) and each head's query (pairs half.. per head).
    uint half_ = p.rope / 2;
    float position = float(positions[t]);
    bool il = p.interleaved != 0;
    for (uint j = tid; j < (p.heads + 1) * half_; j += kPrepThreads) {
        uint h = j / half_, i = j % half_;
        if (h == 0) {
            rope_pair(xr + p.kvLora, row + p.kvLora, i, half_, il, position, invFreq, p.attnFactor);
        } else {
            device float *qh = q + (t * p.heads + h - 1) * p.qkHead + p.nope;
            rope_pair(qh, qh, i, half_, il, position, invFreq, p.attnFactor);
        }
    }
}

template [[host_name("mla_prepare_f32")]] kernel void mla_prepare<NormF32>(
    device const float *, device const float *, device float *, device float *, device const int *,
    device const float *, constant PrepParams &, uint, uint, uint, uint);
template [[host_name("mla_prepare_bf16")]] kernel void mla_prepare<NormBF16>(
    device const float *, device const ushort *, device float *, device float *, device const int *,
    device const float *, constant PrepParams &, uint, uint, uint, uint);
