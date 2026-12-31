// expert_swiglu.metal
//
// Sketch of one Mixture-of-Experts expert (SwiGLU feed-forward) as Metal 4
// kernels using Metal Performance Primitives (MPP) TensorOps, sized for a
// Kimi K2.x-style expert:  y = W_down * ( silu(W_gate * x) .* (W_up * x) )
//
// Three kernels:
//   1. expert_gate_up : H_mid = silu(X Wg^T) .* (X Wu^T)   (TensorOps, fused epilogue)
//   2. expert_down    : Y     = H_mid Wd^T                (TensorOps)
//   3. expert_combine : per token, weighted sum of this node's expert rows
//                       -> this node's partial for the expert-combine all-reduce
//
// Tokens are assumed to be pre-grouped ("permuted") by expert, so each expert's
// tokens are contiguous rows in X. A small work list (written on the GPU by the
// router) says which expert each threadgroup works on and which rows it owns.
//
// Weights here are FP16 for clarity. The real K2.x experts are INT4 with group
// scales; see the note at the end of the file.
//
// Build with: -std=metal4.0
// Lines marked VERIFY rely on details to check against the MPP Programming Guide.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// Model dimensions (Kimi K2.x expert). For the 2x2 tensor/expert-parallel
// hybrid, each node holds half of every expert's intermediate dimension:
// set INTER to 1024 and the down-projection output becomes a partial sum
// that the in-pair all-reduce completes.
// ---------------------------------------------------------------------------
constant constexpr int HIDDEN = 7168;   // H: model width
constant constexpr int INTER  = 2048;   // I: expert intermediate width (this node's share)

// Tiling. MPP guidance for M5: 2x2 simdgroups per threadgroup, 32x32 per
// simdgroup and K step 128 as starting points for 16-bit operands.
constant constexpr int TM = 64;          // token rows per threadgroup tile
constant constexpr int TN = 64;          // output columns per threadgroup tile
constant constexpr int BK = 128;         // reduction (K) step
constant constexpr int SIMDGROUPS = 4;   // 2x2 simdgroups = 128 threads

// One entry per (expert, row-block). Written by the router kernel; the
// dispatch is indirect, so the CPU never needs to know how many there are.
struct ExpertWorkItem {
    uint expert;        // local expert index (offset into this layer's weight buffers)
    uint token_offset;  // first row of this expert's tokens in the grouped buffer
    uint token_count;   // number of rows (router pads groups to a multiple of TM)
};

// ---------------------------------------------------------------------------
// 1. Gate + up projections with fused SwiGLU.
//
// Grid: x = INTER / TN, y = ceil(max_rows_per_expert / TM), z = work items
// Threads per threadgroup: 32 * SIMDGROUPS
// ---------------------------------------------------------------------------
kernel void expert_gate_up(
    device const half*           X     [[buffer(0)]],  // [rows][HIDDEN] grouped token vectors
    device const half*           Wgate [[buffer(1)]],  // [experts][INTER][HIDDEN] (out x in)
    device const half*           Wup   [[buffer(2)]],  // [experts][INTER][HIDDEN]
    device half*                 Hmid  [[buffer(3)]],  // [rows][INTER] output
    device const ExpertWorkItem* work  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const ExpertWorkItem item = work[tgid.z];

    // Uniform early-out for row blocks beyond this expert's tokens
    // (the whole threadgroup takes the same branch).
    if (int(tgid.y) * TM >= int(item.token_count)) return;

    const int row0 = int(item.token_offset) + int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;
    const size_t wbase = size_t(item.expert) * size_t(INTER) * size_t(HIDDEN);

    // Activations: TM rows x HIDDEN, row-major (x = K is the fastest dimension).
    auto mX  = tensor(X + size_t(row0) * HIDDEN,
                      dextents<int, 2>{HIDDEN, TM}, array<int, 2>{1, HIDDEN});

    // Weights are stored out x in ([INTER][HIDDEN]), i.e. N x K with K fastest.
    // View them as {K, N} and ask the matmul to transpose the right operand.
    auto mWg = tensor(Wgate + wbase + size_t(col0) * HIDDEN,
                      dextents<int, 2>{HIDDEN, TN}, array<int, 2>{1, HIDDEN});
    auto mWu = tensor(Wup   + wbase + size_t(col0) * HIDDEN,
                      dextents<int, 2>{HIDDEN, TN}, array<int, 2>{1, HIDDEN});

    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    // (M, N, K, transpose_left, transpose_right, relaxed_precision, mode)   VERIFY flag order
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, mode);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;                 // VERIFY threadgroup-scope form

    // Two FP32 accumulators in registers: one for gate, one for up.
    auto accG = op.get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    auto accU = op.get_destination_cooperative_tensor<decltype(mX), decltype(mWu), float>();
    for (int i = 0; i < accG.get_capacity(); ++i) {
        accG[i] = 0.0f;
        accU[i] = 0.0f;
    }

    // March along K. Each X tile is used twice, once per projection.
    for (int k = 0; k < HIDDEN; k += BK) {
        threadgroup_barrier(mem_flags::mem_none);
        auto tX  = mX.slice<BK, TM>(k, 0);
        auto tWg = mWg.slice<BK, TN>(k, 0);
        auto tWu = mWu.slice<BK, TN>(k, 0);
        op.run(tX, tWg, accG);
        op.run(tX, tWu, accU);
    }

    // Fused epilogue, entirely in registers: silu(g) * u.
    // accG and accU come from the same op, so element i of each refers to
    // the same (row, column) of the output tile.
    auto out = op.get_destination_cooperative_tensor<decltype(mX), decltype(mWg), half>();
    for (int i = 0; i < out.get_capacity(); ++i) {
        const float g = accG[i];
        const float u = accU[i];
        out[i] = half((g / (1.0f + exp(-g))) * u);
    }

    auto tH = tensor(Hmid + size_t(row0) * INTER + col0,
                     dextents<int, 2>{TN, TM}, array<int, 2>{1, INTER});
    out.store(tH);
}

// ---------------------------------------------------------------------------
// 2. Down projection: Y = H_mid Wd^T
//
// Grid: x = HIDDEN / TN, y = ceil(max_rows_per_expert / TM), z = work items
// Routing weights are applied later in expert_combine, so this kernel needs
// no per-row bookkeeping.
// ---------------------------------------------------------------------------
kernel void expert_down(
    device const half*           Hmid  [[buffer(0)]],  // [rows][INTER]
    device const half*           Wdown [[buffer(1)]],  // [experts][HIDDEN][INTER] (out x in)
    device half*                 Y     [[buffer(2)]],  // [rows][HIDDEN] unweighted expert outputs
    device const ExpertWorkItem* work  [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const ExpertWorkItem item = work[tgid.z];
    if (int(tgid.y) * TM >= int(item.token_count)) return;

    const int row0 = int(item.token_offset) + int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;
    const size_t wbase = size_t(item.expert) * size_t(HIDDEN) * size_t(INTER);

    auto mH  = tensor(Hmid + size_t(row0) * INTER,
                      dextents<int, 2>{INTER, TM}, array<int, 2>{1, INTER});
    auto mWd = tensor(Wdown + wbase + size_t(col0) * INTER,
                      dextents<int, 2>{INTER, TN}, array<int, 2>{1, INTER});

    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, mode);  // VERIFY
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;                            // VERIFY

    auto acc = op.get_destination_cooperative_tensor<decltype(mH), decltype(mWd), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (int k = 0; k < INTER; k += BK) {
        threadgroup_barrier(mem_flags::mem_none);
        op.run(mH.slice<BK, TM>(k, 0), mWd.slice<BK, TN>(k, 0), acc);
    }

    auto out = op.get_destination_cooperative_tensor<decltype(mH), decltype(mWd), half>();
    for (int i = 0; i < out.get_capacity(); ++i) out[i] = half(acc[i]);

    auto tY = tensor(Y + size_t(row0) * HIDDEN + col0,
                     dextents<int, 2>{TN, TM}, array<int, 2>{1, HIDDEN});
    out.store(tY);
}

// ---------------------------------------------------------------------------
// 3. Combine: un-permute and weight this node's expert outputs per token.
//
// Plain Metal (no TensorOps): it is a tiny gather-and-sum.
// Output is this node's partial for the expert-combine all-reduce
// (the shared-expert slice and the residual can be added here too).
//
// The loop over expert slots runs in a fixed order, so every replica of the
// computation produces bit-identical sums, which the replicated router relies on.
//
// Grid: x = HIDDEN, y = tokens in this step
// ---------------------------------------------------------------------------
kernel void expert_combine(
    device const half*  Y        [[buffer(0)]],  // [rows][HIDDEN] from expert_down
    device const uint*  row_of   [[buffer(1)]],  // [tokens][topk] row in Y, or 0xFFFFFFFF if that
                                                 //   expert lives on another node
    device const float* rweight  [[buffer(2)]],  // [tokens][topk] routing weights
    device float*       partial  [[buffer(3)]],  // [tokens][HIDDEN] this node's partial
    constant uint&      topk     [[buffer(4)]],  // 8 for K2.x
    uint2 gid [[thread_position_in_grid]])
{
    const uint token = gid.y;
    const uint h     = gid.x;

    float acc = 0.0f;
    for (uint e = 0; e < topk; ++e) {
        const uint r = row_of[token * topk + e];
        if (r != 0xFFFFFFFFu) {
            acc += rweight[token * topk + e] * float(Y[size_t(r) * HIDDEN + h]);
        }
    }
    partial[size_t(token) * HIDDEN + h] = acc;
}

// ---------------------------------------------------------------------------
// Notes
//
// * Decode vs prefill: in generation an expert sees only a few tokens, but the
//   router pads each group to TM rows. The wasted arithmetic is harmless there,
//   because decode is limited by reading the weights, not by math. A dedicated
//   matrix-vector kernel may still beat this for 1-4 tokens; TensorOps pays off
//   most in prefill, where groups hold dozens to hundreds of tokens.
//
// * INT4 weights: K2.x experts are INT4 with a scale per group of 32 weights.
//   Options, in rough order of effort:
//     - If MPP's quantized / multi-plane tensor support covers this format,
//       describe the weights as a quantized tensor and pass it straight to matmul2d.
//     - Otherwise dequantize each K-tile of weights into a cooperative tensor
//       (keeps data in registers) or a threadgroup-memory tile, then feed that
//       to op.run in place of the device-memory weight slice.
//   Either way, only the weight-loading lines inside the K loops change.
//
// * Fusion: gate_up and down could become one kernel per (expert, row-block)
//   if H_mid for a row block fits on chip (64 rows x 2048 halves = 256 KB is
//   too big for threadgroup memory, so this sketch keeps the two-kernel split).
// ---------------------------------------------------------------------------
