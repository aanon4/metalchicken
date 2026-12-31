// router.metal
//
// MoE router for a Kimi K2.x / DeepSeek-V3-style layer:
//
//   1. router_logits     partial logits via TensorOps, split along K
//                        (split 8 for generation, 1 for prefill: same source)
//   2. router_topk       sum the K-split partials in a fixed order, sigmoid,
//                        add balancing bias, pick top 8, normalize, scale
//   3. router_worklist   keep experts hosted on THIS node, group tokens by
//                        expert, build work list / row maps / dispatch sizes
//   4. router_gather     copy token vectors into expert-grouped rows
//
// Every node runs this on a bit-identical input, so all steps are deterministic:
// fixed reduction order, lowest expert index wins ties, rows assigned in token
// order (atomics only produce order-independent counts).
//
// Model constants follow K2.x's published config as I understand it; read the
// real values (scaling factor, top-k, scoring function) from config.json.
//
// Build with: -std=metal4.0
// Lines marked VERIFY depend on API details to confirm in Apple's documentation.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int HIDDEN    = 7168;
constant constexpr int N_EXPERTS = 384;
constant constexpr int TOPK      = 8;
constant constexpr float ROUTED_SCALING = 2.827f;   // config.json: routed_scaling_factor

constant constexpr uint NONE = 0xFFFFFFFFu;

// Tiling for the logits matmul (same shape as the expert kernels).
constant constexpr int TM = 64;                   // token rows per threadgroup
constant constexpr int TN = 64;                   // experts per threadgroup
constant constexpr int SIMDGROUPS = 4;            // 128 threads

// ---------------------------------------------------------------------------
// 1. Router logits with TensorOps, split along K.
//
//   x        [Tpad][HIDDEN]          half   normalized post-attention vectors,
//                                            Tpad = T rounded up to TM (zero rows)
//   W        [384][HIDDEN]           half   router weights (converted from the
//                                            checkpoint's bf16 at load time)
//   partial  [SPLIT][Tpad][384]      float  per-chunk partial logits
//
// Grid: x = 384 / TN (6), y = Tpad / TM, z = SPLIT.   Threads: 128.
//
// Why split: generation has one row block, so without splitting only 6
// threadgroups would read the 5.5 MB of weights. SPLIT = 8 gives 48, enough to
// use the GPU's memory bandwidth. Prefill has many row blocks already, so
// SPLIT = 1 there (no partial traffic).
// ---------------------------------------------------------------------------
template <int SPLIT>
kernel void router_logits(
    device const half* x        [[buffer(0)]],
    device const half* W        [[buffer(1)]],
    device float*      partial  [[buffer(2)]],
    constant uint&     Tpad     [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    static_assert(HIDDEN % SPLIT == 0, "K must divide evenly");
    constexpr int KC = HIDDEN / SPLIT;           // inputs per chunk (896 for SPLIT 8)

    const int col0 = int(tgid.x) * TN;           // first expert of this tile
    const int row0 = int(tgid.y) * TM;           // first token row
    const int k0   = int(tgid.z) * KC;           // first input of this chunk

    // Token rows: TM x KC chunk, inputs fastest.
    auto tX = tensor(x + size_t(row0) * HIDDEN + k0,
                     dextents<int, 2>{KC, TM}, array<int, 2>{1, HIDDEN});
    // Router rows are stored out x in ([expert][input]): view as {K, N}, transpose right.
    auto tW = tensor(W + size_t(col0) * HIDDEN + k0,
                     dextents<int, 2>{KC, TN}, array<int, 2>{1, HIDDEN});

    // One run over the whole chunk; TensorOps steps through K internally and
    // writes (not accumulates) the result, so nothing needs clearing.
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>,
                                              false,    // left matrix transposed
                                              true);    // right matrix transposed
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;

    auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, acc);

    auto tOut = tensor(partial + (size_t(tgid.z) * Tpad + row0) * N_EXPERTS + col0,
                       dextents<int, 2>{TN, TM}, array<int, 2>{1, N_EXPERTS});
    acc.store(tOut);                              // VERIFY: float device destination
}

#define INSTANTIATE_LOGITS(NAME, SPLIT)                                        \
  template [[host_name(NAME)]] [[kernel]] void router_logits<SPLIT>(           \
      device const half* x       [[buffer(0)]],                                \
      device const half* W       [[buffer(1)]],                                \
      device float*      partial [[buffer(2)]],                                \
      constant uint&     Tpad    [[buffer(3)]],                                \
      uint3 tgid [[threadgroup_position_in_grid]]);

INSTANTIATE_LOGITS("router_logits_decode",  8)
INSTANTIATE_LOGITS("router_logits_prefill", 1)

// ---------------------------------------------------------------------------
// 2. Top-k selection (also completes the K-split reduction).
//
//   logit_e   = sum over chunks s = 0..SPLIT-1 of partial[s][t][e]  (fixed order)
//   score_e   = sigmoid(logit_e)
//   select by score_e + bias_e        (bias steers selection only)
//   weight_e  = score_e / sum(selected scores) * ROUTED_SCALING
//
// One simdgroup per token; each lane owns 12 experts; 8 rounds of
// "max, lowest index wins ties" with simd reductions.
//
//   partial  [split][Tpad][384] float,  bias [384] float (e_score_correction_bias)
//   topk_id  [T][8] uint,               topk_w [T][8] float
//
// Grid: x = T (real tokens only).   Threads: 32.
// ---------------------------------------------------------------------------
constant constexpr int PER_LANE = N_EXPERTS / 32;   // 12

kernel void router_topk(
    device const float* partial [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    device uint*        topk_id [[buffer(2)]],
    device float*       topk_w  [[buffer(3)]],
    constant uint&      split   [[buffer(4)]],
    constant uint&      Tpad    [[buffer(5)]],
    uint   t    [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    float score[PER_LANE];
    float sel[PER_LANE];
    for (int j = 0; j < PER_LANE; ++j) {
        const int e = j * 32 + lane;                         // interleaved ownership
        float logit = 0.0f;
        for (uint s = 0; s < split; ++s)                     // fixed summation order
            logit += partial[(size_t(s) * Tpad + t) * N_EXPERTS + e];
        const float sc = 1.0f / (1.0f + exp(-logit));
        score[j] = sc;
        sel[j]   = sc + bias[e];
    }

    uint  chosen_id[TOPK];
    float chosen_s[TOPK];
    for (int r = 0; r < TOPK; ++r) {
        float best = -INFINITY;
        int   bj   = -1;
        for (int j = 0; j < PER_LANE; ++j)                   // j ascending = index ascending
            if (sel[j] > best) { best = sel[j]; bj = j; }
        const uint my_idx = (bj >= 0) ? uint(bj * 32 + lane) : NONE;

        const float gmax = simd_max(best);
        const uint  win  = simd_min(best == gmax ? my_idx : NONE);   // lowest index on ties

        if (my_idx == win) sel[bj] = -INFINITY;              // retire (score[] untouched)
        chosen_id[r] = win;
        chosen_s[r]  = simd_broadcast(bj >= 0 ? score[bj] : 0.0f, ushort(win % 32));
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int r = 0; r < TOPK; ++r) sum += chosen_s[r];   // fixed order
        for (int r = 0; r < TOPK; ++r) {
            topk_id[size_t(t) * TOPK + r] = chosen_id[r];
            topk_w [size_t(t) * TOPK + r] = chosen_s[r] / sum * ROUTED_SCALING;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Local work list (unchanged).
//
// Keeps experts hosted on this node and writes the expert kernels' work items,
// row_token (grouped row -> token), row_of (token slot -> grouped row or NONE)
// and indirect dispatch sizes. One threadgroup: fine for generation-sized T;
// use a multi-threadgroup histogram + scan for large prefill batches.
//
// Grid: 1.   Threads: 512.
// ---------------------------------------------------------------------------
struct ExpertWorkItem { uint expert; uint token_offset; uint token_count; };
struct DispatchArgs   { uint x, y, z; };   // MTLDispatchThreadgroupsIndirectArguments

kernel void router_worklist(
    device const uint*     topk_id   [[buffer(0)]],  // [T][8] global expert ids
    device const short*    local_of  [[buffer(1)]],  // [384] local expert index or -1
    device ExpertWorkItem* work      [[buffer(2)]],
    device uint*           row_token [[buffer(3)]],
    device uint*           row_of    [[buffer(4)]],  // [T][8]
    device DispatchArgs*   dispatch  [[buffer(5)]],  // [0] gate/up, [1] down
    constant uint&         T         [[buffer(6)]],
    constant uint&         n_local   [[buffer(7)]],
    constant uint&         gate_up_x [[buffer(8)]],  // INTER / TN
    constant uint&         down_x    [[buffer(9)]],  // HIDDEN / TN
    ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint counts[N_EXPERTS];
    threadgroup uint        offset[N_EXPERTS];
    threadgroup uint        n_items_tg, max_blocks_tg;

    const uint A = T * TOPK;

    for (uint e = tid; e < n_local; e += 512) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    for (uint a = tid; a < A; a += 512) row_of[a] = NONE;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    for (uint a = tid; a < A; a += 512) {
        const short le = local_of[topk_id[a]];
        if (le >= 0) atomic_fetch_add_explicit(&counts[le], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint off = 0, items = 0, maxb = 0;
        for (uint e = 0; e < n_local; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offset[e] = off;
            if (c > 0) {
                work[items++] = ExpertWorkItem{ e, off, c };
                const uint blocks = (c + TM - 1) / TM;
                maxb = max(maxb, blocks);
                off += blocks * TM;
            }
        }
        n_items_tg = items;
        max_blocks_tg = maxb;
        for (uint r = 0; r < off; ++r) row_token[r] = NONE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    for (uint e = tid; e < n_local; e += 512) {
        uint pos = offset[e];
        for (uint a = 0; a < A; ++a) {
            if (local_of[topk_id[a]] == short(e)) {
                row_of[a]      = pos;
                row_token[pos] = a / TOPK;
                ++pos;
            }
        }
    }

    if (tid == 0) {
        dispatch[0] = DispatchArgs{ gate_up_x, max_blocks_tg, n_items_tg };
        dispatch[1] = DispatchArgs{ down_x,    max_blocks_tg, n_items_tg };
    }
}

// ---------------------------------------------------------------------------
// 4. Gather (unchanged): Xg[row] = x[row_token[row]], zeros for padding rows.
//
// Grid: x = HIDDEN / 4, y = grouped rows.
// ---------------------------------------------------------------------------
kernel void router_gather(
    device const half*  x         [[buffer(0)]],
    device const uint*  row_token [[buffer(1)]],
    device half*        Xg        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint i   = gid.x * 4;
    const uint tok = row_token[row];
    half4 v = (tok == NONE) ? half4(0.0h)
                            : *reinterpret_cast<device const half4*>(x + size_t(tok) * HIDDEN + i);
    *reinterpret_cast<device half4*>(Xg + size_t(row) * HIDDEN + i) = v;
}
