// expert_simple.metal
//
// One Mixture-of-Experts expert (SwiGLU feed-forward) for a block of tokens,
// written with Metal 4 / Metal Performance Primitives (MPP) TensorOps.
//
//     y = W_down * ( silu(W_gate * x) .* (W_up * x) )
//
// Deliberately minimal:
//   - one expert, full size (no splitting across nodes)
//   - the caller binds that expert's three weight matrices directly
//   - tokens are a contiguous block of rows, padded to a multiple of TM
//   - no routing, work lists or combining
//
// Two kernels:
//   1. expert_gate_up : H = silu(X Wg^T) .* (X Wu^T)    (fused epilogue)
//   2. expert_down    : Y = H Wd^T
//
// Weights are FP16, stored out x in (row-major), as they come in most checkpoints.
// Build with: -std=metal4.0
// Lines marked VERIFY depend on API details to confirm in the MPP Programming Guide.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

// Kimi K2.x expert dimensions
constant constexpr int HIDDEN = 7168;   // model width (H)
constant constexpr int INTER  = 2048;   // expert intermediate width (I)

// Tiling (MPP starting points for M5 with 16-bit operands)
constant constexpr int TM = 64;          // token rows per threadgroup
constant constexpr int TN = 64;          // output columns per threadgroup
constant constexpr int BK = 128;         // K step
constant constexpr int SIMDGROUPS = 4;   // 2x2 simdgroups = 128 threads per threadgroup

// ---------------------------------------------------------------------------
// 1. Gate + up projections, fused with SwiGLU.
//
//   X      [T][HIDDEN]
//   Wgate  [INTER][HIDDEN]
//   Wup    [INTER][HIDDEN]
//   H      [T][INTER]       output
//
// Grid:    x = INTER / TN (32),  y = T / TM
// Threads: 32 * SIMDGROUPS (128)
// ---------------------------------------------------------------------------
kernel void expert_gate_up(
    device const half* X     [[buffer(0)]],
    device const half* Wgate [[buffer(1)]],
    device const half* Wup   [[buffer(2)]],
    device half*       H     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int row0 = int(tgid.y) * TM;   // first token row of this tile
    const int col0 = int(tgid.x) * TN;   // first intermediate column of this tile

    // Token tile: TM rows x HIDDEN, K (HIDDEN) is the fastest dimension.
    auto mX = tensor(X + size_t(row0) * HIDDEN,
                     dextents<int, 2>{HIDDEN, TM}, array<int, 2>{1, HIDDEN});

    // Weight tiles: TN output rows x HIDDEN inputs. Stored out x in, so they
    // are viewed as {K, N} and the matmul transposes the right operand.
    auto mWg = tensor(Wgate + size_t(col0) * HIDDEN,
                      dextents<int, 2>{HIDDEN, TN}, array<int, 2>{1, HIDDEN});
    auto mWu = tensor(Wup + size_t(col0) * HIDDEN,
                      dextents<int, 2>{HIDDEN, TN}, array<int, 2>{1, HIDDEN});

    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    // (M, N, K, transpose_left, transpose_right, relaxed_precision, mode)   VERIFY flag meanings
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, mode);
    matmul2d<desc, execution_simdgroups<SIMDGROUPS>> op;                 // VERIFY threadgroup-scope form

    // FP32 accumulators held in registers, one per projection.
    auto accG = op.get_destination_cooperative_tensor<decltype(mX), decltype(mWg), float>();
    auto accU = op.get_destination_cooperative_tensor<decltype(mX), decltype(mWu), float>();
    for (int i = 0; i < accG.get_capacity(); ++i) {
        accG[i] = 0.0f;
        accU[i] = 0.0f;
    }

    // Walk along HIDDEN; each token slice feeds both projections.
    for (int k = 0; k < HIDDEN; k += BK) {
        threadgroup_barrier(mem_flags::mem_none);
        auto tX = mX.slice<BK, TM>(k, 0);
        op.run(tX, mWg.slice<BK, TN>(k, 0), accG);
        op.run(tX, mWu.slice<BK, TN>(k, 0), accU);
    }

    // SwiGLU in registers: silu(g) * u. Both accumulators come from the same
    // op, so element i of each is the same (row, column).
    auto out = op.get_destination_cooperative_tensor<decltype(mX), decltype(mWg), half>();
    for (int i = 0; i < out.get_capacity(); ++i) {
        const float g = accG[i];
        out[i] = half((g / (1.0f + exp(-g))) * accU[i]);
    }

    auto tH = tensor(H + size_t(row0) * INTER + col0,
                     dextents<int, 2>{TN, TM}, array<int, 2>{1, INTER});
    out.store(tH);
}

// ---------------------------------------------------------------------------
// 2. Down projection.
//
//   H      [T][INTER]
//   Wdown  [HIDDEN][INTER]
//   Y      [T][HIDDEN]      output
//
// Grid:    x = HIDDEN / TN (112),  y = T / TM
// Threads: 32 * SIMDGROUPS (128)
// ---------------------------------------------------------------------------
kernel void expert_down(
    device const half* H     [[buffer(0)]],
    device const half* Wdown [[buffer(1)]],
    device half*       Y     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int row0 = int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;

    auto mH  = tensor(H + size_t(row0) * INTER,
                      dextents<int, 2>{INTER, TM}, array<int, 2>{1, INTER});
    auto mWd = tensor(Wdown + size_t(col0) * INTER,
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
