#include "../include/linear_tensor.h"
#include "../include/load.h"

// ---- prefill linear on TensorOps --------------------------------------------------
//
// Y[rows, out] = X[rows, in] W[out, in]^T, as core/linear_mm.metal, with the
// products done by matmul2d on the GPU's neural accelerators, which read both
// operands from device memory: weights as they are stored, and activations
// split once into halves (hi + lo, include/tensor.h) by linear_split_rows.
// One threadgroup per 32 x 32 tile; its simdgroups split k into kXLParts
// runs, whose sums are added in order.
//
// M5 Max, 2026-12-29, 512 rows. Reading in place (Apple's Metal Performance
// Primitives guide, 2.2-2.3) instead of staging 16 x 32 tiles in threadgroup
// memory: BF16 15-19 -> 18-24 TFLOPS, int4 12-15 -> 20-22. Splitting k: 5-15%
// on large shapes, 2-4 times where there are few tiles (256 outputs from 8192
// inputs, 512 rows 350 -> 155 us, 64 rows 275 -> 67), at half the error. No help:
// Morton order of the tiles, barriers every 128 to 512 values, 8 parts;
// 64-wide tiles are slower (int4: by half).
//
// Requires inDim % 32 == 0, at least 32 outputs, and int4 scale groups of 32.
// A last tile moves back over the one before it; with fewer than 32 rows a
// tile reads the whole 32 (the split buffer holds them) and stores p.rows. k
// always runs in the same steps, so a row's bits do not depend on its place in
// a tile, on the rows that share it, or on which tile stores it.

constant constexpr uint kXLParts = 4;                 // simdgroups per tile, each a run of k

// Row r of x, times its power of two, as split rows (xl_store_split). One simdgroup per row.
kernel void linear_split_rows(device const float *x       [[buffer(0)]],
                              device half *split          [[buffer(1)]],
                              device float *scale         [[buffer(2)]],
                              device float *sums          [[buffer(3)]],
                              constant LinearParams &p    [[buffer(4)]],
                              uint r     [[threadgroup_position_in_grid]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    device const float *row = x + ulong(r) * p.inStride;
    float s = xt_row_scale(row, p.inDim, lane);
    if (lane == 0) scale[r] = s;
    device const float4 *v = (device const float4 *)row;
    for (uint i = lane; i - lane < p.inDim / 4; i += 32)      // four groups of 8 lanes per pass
        xl_store_split(i < p.inDim / 4 ? v[i] * s : 0.0f, i, r, p.inDim, lane, split, sums);
}

// Threadgroups: (ceil(out / 32), ceil(rows / 32)) x 128 threads.
template <typename W>
kernel void linear_tensor(device half *split                      [[buffer(0)]],
                          device const typename W::storage *w     [[buffer(1)]],
                          device float *y                         [[buffer(2)]],
                          constant LinearParams &p                [[buffer(3)]],
                          device const ushort *s                  [[buffer(4)]],
                          device const float *scale               [[buffer(5)]],
                          device const float *sums                [[buffer(6)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint sg    [[simdgroup_index_in_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float part[kXLParts][kXLTile * kXLTile];     // [rows, outputs]
    uint o0 = min(tg.x * kXLTile, p.outDim - kXLTile);
    uint r0 = min(tg.y * kXLTile, max(p.rows, kXLTile) - kXLTile);
    typedef decltype(metal::declval<thread XLOp &>()
                         .template get_destination_cooperative_tensor<XLRows, typename W::Weights, float>()) Acc;
    Acc acc;
    xt_clear(acc);
    device half *a = split + ulong(r0) * kXTHalves * p.inDim;
    uint steps = p.inDim / kXTK;
    for (uint k = sg * steps / kXLParts; k < (sg + 1) * steps / kXLParts; ++k)
        W::add(a, k * kXTK, r0, o0, lane, p, w, s, sums, acc);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        part[sg][at[1] * kXLTile + at[0]] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32 + lane; i < kXLTile * kXLTile; i += kXLParts * 32) {
        uint r = r0 + i / kXLTile;
        if (r >= p.rows) break;
        float v = part[0][i];
        for (uint q = 1; q < kXLParts; ++q) v += part[q][i];
        y[ulong(r) * p.outStride + o0 + i % kXLTile] = v / scale[r];
    }
}

#define INSTANTIATE_LINEAR_TENSOR(SUFFIX, W, T)                                                                  \
template [[host_name("linear_tensor_" SUFFIX)]] kernel void linear_tensor<W>(                                   \
    device half *, device const T *, device float *, constant LinearParams &, device const ushort *,           \
    device const float *, device const float *, uint2, uint, uint);
INSTANTIATE_LINEAR_TENSOR("bf16", XLBF16, ushort)
INSTANTIATE_LINEAR_TENSOR("int4", XLInt4, uint)

// The same for BF16 weights with one simdgroup per tile that sums all of k by
// itself: where there are tiles for every core (`numerics.tensorLinearOneRunFrom`,
// rows x outputs). M5 Max, 2026-12-30, 256 outputs from 8192 inputs in Qwen4's
// prompt chunks of 512 / 1024 / 2048 rows, linear_tensor : this, us: 50 : 141 /
// 145 : 169 / 411 : 240. 64 rows or outputs a tile, 8 tiles a threadgroup: no faster.
// Not linear_tensor's bits (k in another order); a row's do not depend on the others.
// FULL: at least 32 rows; as linear_tall, checking rows at the stores is slow.
// Threadgroups: (ceil(out / 32), ceil(rows / 32)) x 32.
template <bool FULL>
kernel void linear_tensor_run(device half *split                [[buffer(0)]],
                              device const ushort *w            [[buffer(1)]],
                              device float *y                   [[buffer(2)]],
                              constant LinearParams &p          [[buffer(3)]],
                              device const float *scale         [[buffer(5)]],
                              uint2 tg   [[threadgroup_position_in_grid]])
{
    uint o0 = min(tg.x * kXLTile, p.outDim - kXLTile);
    uint r0 = min(tg.y * kXLTile, max(p.rows, kXLTile) - kXLTile);
    XLOp op;
    auto acc = op.template get_destination_cooperative_tensor<XLRows, XLBF16::Weights, float>();
    xt_clear(acc);
    device half *a = split + ulong(r0) * kXTHalves * p.inDim;
    for (uint k = 0; k < p.inDim; k += kXTK) XLBF16::add(a, k, r0, o0, 0, p, w, nullptr, nullptr, acc);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint r = r0 + at[1];
        if (FULL || r < p.rows) y[ulong(r) * p.outStride + o0 + at[0]] = acc[i] / scale[r];
    }
}
template [[host_name("linear_tensor_run_bf16")]] kernel void linear_tensor_run<true>(
    device half *, device const ushort *, device float *, constant LinearParams &, device const float *, uint2);
template [[host_name("linear_tensor_run_short_bf16")]] kernel void linear_tensor_run<false>(
    device half *, device const ushort *, device float *, constant LinearParams &, device const float *, uint2);

// A single output from split rows, y[r] = x[r] . w: for the one-output gates
// beside a block's other linears, so that its input need not exist in float32
// (hi + lo, or hi alone, as those linears take it). Threadgroups: rows x 32.
template <typename L>
kernel void linear_one_split(device const half *split                [[buffer(0)]],
                             device const typename L::storage *w     [[buffer(1)]],
                             device float *y                         [[buffer(2)]],
                             constant uint &width                    [[buffer(3)]],
                             device const float *scale               [[buffer(4)]],
                             uint r     [[threadgroup_position_in_grid]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    device const half4 *hi = (device const half4 *)(split + ulong(r) * kXTHalves * width), *lo = hi + width / 4;
    float sum = 0.0f;
    for (uint i = lane; i < width / 4; i += 32) {
        float4 x = float4(hi[i]);
        if (kXTHalves == 2) x += float4(lo[i]);
        sum += dot(x, L::load4(w, i));
    }
    sum = simd_sum(sum);
    if (lane == 0) y[r] = sum / scale[r];
}

template [[host_name("linear_one_split_f32")]] kernel void linear_one_split<LoadF32>(
    device const half *, device const float *, device float *, constant uint &, device const float *, uint, uint);
template [[host_name("linear_one_split_bf16")]] kernel void linear_one_split<LoadBF16>(
    device const half *, device const ushort *, device float *, constant uint &, device const float *, uint, uint);
