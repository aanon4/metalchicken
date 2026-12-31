// mla_attention.metal
//
// Multi-head Latent Attention (MLA), Kimi K2.x / DeepSeek-V3 style, in the
// "absorbed" form, using TensorOps. One kernel for both phases:
//
//   - generation: 1 query token  (rows = its heads)
//   - prefill:    many query tokens, with a causal mask
//
// Each row of the score matrix is one (query token, head) pair. All rows share
// the same cache rows, so for every chunk of BN cached tokens:
//
//     S  = Q [M x 576] * K^T [576 x BN]       scores, M = TQ tokens x HEADS
//     mask: row (token at position p) may see cache position c only if c <= p
//     online softmax across chunks, per row
//     O += P [M x BN] * C [BN x 512]          weighted sum of cached latents
//
// Cache row per token:  kv[c] = [ c_kv (512 latent) | k_rope (64, rotated) ]
// Query row per (t, h): q[t][h] = [ q_lat (512, = W_UK_h^T q_nope) | q_rope (64, rotated) ]
//
// Output per row: the weighted latent sum (512). Value decompression (W_UV) and
// the output projection run afterwards as ordinary matmuls.
//
// Split-KV: each threadgroup handles one slice of the cache for one query tile
// and writes an unnormalized partial (o, running max m, running sum l). The
// merge kernel combines slices in a fixed order, within a node or across nodes.
//
// The cache must already contain the current chunk's own keys (prefill writes
// them before attention), and must be allocated with >= BN rows of headroom.
//
// Note: the absorbed form costs ~3.4x the attention arithmetic of the expanded
// form, so for long prefills (beyond roughly 8-16k tokens) a separate
// expanded-form kernel will be faster. This kernel is correct for any length.
//
// Build with: -std=metal4.0
// Lines marked VERIFY depend on API details to confirm in Apple's documentation.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int LAT  = 512;          // latent width (kv_lora_rank)
constant constexpr int ROPE = 64;           // rotary width
constant constexpr int QK   = LAT + ROPE;   // 576

// ---------------------------------------------------------------------------
//   q       [Tq_pad][HEADS][576]          half   query rows (Tq padded to TQ)
//   qpos    [Tq_pad]                      int    absolute position of each query
//                                                token; -1 for padding tokens
//   kv      [cap][576]                    half   cache rows, absolute positions
//   o_part  [splits][Tq_pad*HEADS][512]   float  unnormalized partials
//   m_part  [splits][Tq_pad*HEADS]        float  running max per row
//   l_part  [splits][Tq_pad*HEADS]        float  running sum per row
//
// Grid: x = cache slices, y = Tq_pad / TQ.   Threads: 32 * SIMDGROUPS.
// ---------------------------------------------------------------------------
template <int TQ, int HEADS, int BN, int SIMDGROUPS>
kernel void mla_attention(
    device const half* q         [[buffer(0)]],
    device const int*  qpos      [[buffer(1)]],
    device const half* kv        [[buffer(2)]],
    device float*      o_part    [[buffer(3)]],
    device float*      m_part    [[buffer(4)]],
    device float*      l_part    [[buffer(5)]],
    constant uint&     ctx_len   [[buffer(6)]],   // cached tokens available (incl. current chunk)
    constant uint&     split_len [[buffer(7)]],   // cache tokens per slice, multiple of BN
    constant uint&     total_rows[[buffer(8)]],   // Tq_pad * HEADS (partial row stride)
    constant float&    scale     [[buffer(9)]],   // softmax scale from config (incl. YaRN factor)
    uint2  tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    constexpr int M       = TQ * HEADS;              // rows in this tile
    constexpr int THREADS = 32 * SIMDGROUPS;
    constexpr int CAP_S   = (M * BN) / THREADS;      // score elements per thread

    threadgroup float tg_tile[M * BN];               // probe, then P staging if needed
    threadgroup float tg_pos[M];                     // query position per row (float, exact)
    threadgroup float tg_m[M];                       // running max per row
    threadgroup float tg_msub[M];                    // max to subtract (0 if row has no keys yet)
    threadgroup float tg_l[M];                       // running sum per row
    threadgroup float tg_alpha[M];                   // rescale factor for this chunk
    threadgroup float tg_red[M];                     // reduction scratch

    const uint split = tg.x;
    const int  qt0   = int(tg.y) * TQ;               // first query token of this tile
    const int  row0  = qt0 * HEADS;                  // first row (rows are token-major)

    // Highest query position in the tile bounds the cache range we need.
    int pmax = -1;
    for (int t = 0; t < TQ; ++t) pmax = max(pmax, qpos[qt0 + t]);

    const int s0 = int(split * split_len);
    const int s1 = min(min(s0 + int(split_len), int(ctx_len)), pmax + 1);

    // --- ops -----------------------------------------------------------------
    constexpr auto dS = matmul2d_descriptor(M, BN, dynamic_length_v<int>,
                                            false,    // left matrix transposed
                                            true);    // right matrix transposed (cache is token x 576)
    matmul2d<dS, execution_simdgroups<SIMDGROUPS>> opS;

    constexpr auto dO = matmul2d_descriptor(M, LAT, dynamic_length_v<int>,
                                            false, false, false,              // VERIFY third flag
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dO, execution_simdgroups<SIMDGROUPS>> opO;

    auto tQ  = tensor(q + size_t(row0) * QK, dextents<int, 2>{QK, M}, array<int, 2>{1, QK});
    auto tK0 = tensor(kv, dextents<int, 2>{QK, BN},  array<int, 2>{1, QK});   // for types
    auto tV0 = tensor(kv, dextents<int, 2>{LAT, BN}, array<int, 2>{1, QK});   // for types
    auto tP0 = tensor(&tg_tile[0], dextents<int, 2>{BN, M}, array<int, 2>{1, BN});

    auto ctS    = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto ctRow  = opS.template get_row_reduction_destination_cooperative_tensor<
                      decltype(tQ), decltype(tK0), float>();
    auto ctPos  = opS.template get_row_reduction_destination_cooperative_tensor<
                      decltype(tQ), decltype(tK0), float>();
    auto ctO    = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto ctRowO = opO.template get_row_reduction_destination_cooperative_tensor<
                      decltype(tP0), decltype(tV0), float>();

    auto v_pos   = tensor(&tg_pos[0],   dextents<int, 1>{M});   // VERIFY 1-D tensors
    auto v_msub  = tensor(&tg_msub[0],  dextents<int, 1>{M});
    auto v_alpha = tensor(&tg_alpha[0], dextents<int, 1>{M});
    auto v_red   = tensor(&tg_red[0],   dextents<int, 1>{M});

    // --- setup -----------------------------------------------------------------
    // Probe: learn which score column each held element maps to.
    for (int i = tid; i < M * BN; i += THREADS) tg_tile[i] = float(i % BN);
    if (tid < M) {
        tg_pos[tid] = float(qpos[qt0 + tid / HEADS]);   // -1 for padding tokens
        tg_m[tid]   = -INFINITY;
        tg_l[tid]   = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ctS.load(tensor(&tg_tile[0], dextents<int, 2>{BN, M}, array<int, 2>{1, BN}));
    ushort colOf[CAP_S];
    {
        int i = 0;
        for (auto it = ctS.begin(); it != ctS.end(); it++) colOf[i++] = ushort(*it);
    }
    ctPos.load(v_pos);                                   // row positions, fixed for the kernel
    for (auto it = ctO.begin(); it != ctO.end(); it++) *it = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- walk the cache slice in chunks of BN tokens ----------------------------
    for (int t0 = s0; t0 < s1; t0 += BN) {
        auto tK = tensor(kv + size_t(t0) * QK, dextents<int, 2>{QK, BN}, array<int, 2>{1, QK});
        opS.run(tQ, tK, ctS);

        // Scale + mask: past the slice end, or after the row's own position (causal).
        {
            int i = 0;
            for (auto it = ctS.begin(); it != ctS.end(); it++, i++) {
                const int   c  = t0 + int(colOf[i]);
                const float rp = *ctPos.map_iterator(it);
                *it = (c < s1 && float(c) <= rp) ? (*it * scale) : -INFINITY;
            }
        }

        // Chunk row max -> running max, rescale factor, safe subtrahend.
        reduce_rows(ctS, ctRow, reduction_operation::max, -INFINITY);
        ctRow.store(v_red);                                                  // VERIFY
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) {
            const float m_old = tg_m[tid];
            const float m_new = max(m_old, tg_red[tid]);
            tg_alpha[tid] = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            tg_msub[tid]  = (m_new == -INFINITY) ? 0.0f : m_new;   // avoids (-inf) - (-inf)
            tg_m[tid]     = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // P = exp(S - m): masked entries become exactly 0.
        ctRow.load(v_msub);                                                  // VERIFY
        for (auto it = ctS.begin(); it != ctS.end(); it++)
            *it = exp(*it - *ctRow.map_iterator(it));

        // Row sums -> running denominator.
        reduce_rows(ctS, ctRow, reduction_operation::sum, 0.0f);            // VERIFY op name
        ctRow.store(v_red);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) tg_l[tid] = tg_l[tid] * tg_alpha[tid] + tg_red[tid];

        // Rescale accumulator rows, then add this chunk's weighted latents.
        ctRowO.load(v_alpha);
        for (auto it = ctO.begin(); it != ctO.end(); it++)
            *it *= *ctRowO.map_iterator(it);

        auto tV = tensor(kv + size_t(t0) * QK, dextents<int, 2>{LAT, BN}, array<int, 2>{1, QK});
        if (opO.template is_compatible_as_left_input<float, half, float>(ctS)) {
            auto ctP = opO.template get_left_input_cooperative_tensor<float, half, float>(ctS);
            opO.run(ctP, tV, ctO);
        } else {
            ctS.store(tensor(&tg_tile[0], dextents<int, 2>{BN, M}, array<int, 2>{1, BN}));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto ctP = opO.template get_left_input_cooperative_tensor<float, half, float>();
            ctP.load(tensor(&tg_tile[0], dextents<int, 2>{BN, M}, array<int, 2>{1, BN}));
            opO.run(ctP, tV, ctO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // before tg arrays are reused
    }

    // --- write this (slice, tile) partial ----------------------------------------
    auto tOut = tensor(o_part + (size_t(split) * total_rows + row0) * LAT,
                       dextents<int, 2>{LAT, M}, array<int, 2>{1, LAT});
    ctO.store(tOut);
    if (tid < M) {
        m_part[size_t(split) * total_rows + row0 + tid] = tg_m[tid];
        l_part[size_t(split) * total_rows + row0 + tid] = tg_l[tid];
    }
}

#define INSTANTIATE_MLA(NAME, TQ, H, BN, SG)                                   \
  template [[host_name(NAME)]] [[kernel]] void mla_attention<TQ, H, BN, SG>(   \
      device const half* q          [[buffer(0)]],                             \
      device const int*  qpos       [[buffer(1)]],                             \
      device const half* kv         [[buffer(2)]],                             \
      device float*      o_part     [[buffer(3)]],                             \
      device float*      m_part     [[buffer(4)]],                             \
      device float*      l_part     [[buffer(5)]],                             \
      constant uint&     ctx_len    [[buffer(6)]],                             \
      constant uint&     split_len  [[buffer(7)]],                             \
      constant uint&     total_rows [[buffer(8)]],                             \
      constant float&    scale      [[buffer(9)]],                             \
      uint2  tg  [[threadgroup_position_in_grid]],                             \
      ushort tid [[thread_index_in_threadgroup]]);

// All 64 heads (sequence-split KV layout): one token per tile, M = 64 rows.
// Used for generation (Tq = 1) and prefill (Tq = chunk length).
INSTANTIATE_MLA("mla_attn_64h",          1, 64, 64, 16)

// This node's 16 heads (replicated KV layout).
INSTANTIATE_MLA("mla_attn_16h_decode",   1, 16, 64, 4)    // Tq = 1: no padding tokens
INSTANTIATE_MLA("mla_attn_16h_prefill",  4, 16, 64, 4)    // 4 tokens x 16 heads = 64 rows

// ---------------------------------------------------------------------------
// Merge cache slices (within a node, or across nodes after exchanging partials).
//
//   m = max_s m_s;  O = sum_s exp(m_s - m) o_s;  l = sum_s exp(m_s - m) l_s;  out = O / l
//
// Fixed slice order -> identical bits on every node. Rows with no visible keys
// (padding tokens) produce zeros.
//
// Grid: x = 512, y = rows (Tq_pad * HEADS).
// ---------------------------------------------------------------------------
kernel void mla_merge_slices(
    device const float* o_part     [[buffer(0)]],
    device const float* m_part     [[buffer(1)]],
    device const float* l_part     [[buffer(2)]],
    device half*        out        [[buffer(3)]],   // [rows][512]
    constant uint&      n_splits   [[buffer(4)]],
    constant uint&      total_rows [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint r = gid.y;

    float m = -INFINITY;
    for (uint s = 0; s < n_splits; ++s) m = max(m, m_part[s * total_rows + r]);
    if (m == -INFINITY) { out[size_t(r) * LAT + d] = 0.0h; return; }

    float l = 0.0f, o = 0.0f;
    for (uint s = 0; s < n_splits; ++s) {
        const float ms = m_part[s * total_rows + r];
        const float w  = (ms == -INFINITY) ? 0.0f : exp(ms - m);
        l += w * l_part[s * total_rows + r];
        o += w * o_part[(size_t(s) * total_rows + r) * LAT + d];
    }
    out[size_t(r) * LAT + d] = half(o / l);
}
