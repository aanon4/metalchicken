#include "../include/tensor.h"
#include "../include/core.h"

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

constant constexpr uint kXLTile = 32;                 // rows and outputs of a tile
constant constexpr uint kXLParts = 4;                 // simdgroups per tile, each a run of k

// Row r of x, times its power of two, as split[r] = hi[inDim], lo[inDim] (no
// lo if kXTHalves is 1); sums[r, g] = the sum of the values that are
// multiplied (so of hi alone then) in group g (32 values). One simdgroup per row.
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
    device half4 *hi = (device half4 *)(split + ulong(r) * kXTHalves * p.inDim), *lo = hi + p.inDim / 4;
    device float *sum = sums + ulong(r) * (p.inDim / kXTK) + lane / 8;
    for (uint k = 0; k < p.inDim / 4; k += 32) {      // four groups of 8 lanes per pass
        uint i = k + lane;
        bool mine = i < p.inDim / 4;
        float4 f = mine ? v[i] * s : 0.0f;
        half4 h = half4(f);
        if (mine) hi[i] = h;
        if (kXTHalves == 1) f = float4(h);
        else if (mine) lo[i] = half4(f - float4(h));
        float t = (f.x + f.y) + (f.z + f.w);
        t += simd_shuffle_xor(t, 1);
        t += simd_shuffle_xor(t, 2);
        t += simd_shuffle_xor(t, 4);
        if (mine && lane % 8 == 0) sum[k / 8] = t;
    }
}

typedef tensor<device half, extents<int, kXTK, kXLTile>, tensor_inline> XLRows;
typedef matmul2d<matmul2d_descriptor(kXLTile, kXLTile, kXTK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> XLOp;

// acc += the split rows from `a` (k's 32 values) x b.
template <typename Weights, typename Acc>
static inline void xl_products(device half *a, constant LinearParams &p, thread Weights &b, thread Acc &acc) {
    XLOp op;
    array<int, 2> stride = {1, int(kXTHalves * p.inDim)};
    XLRows hi(a, extents<int, kXTK, kXLTile>(), stride);
    op.run(hi, b, acc);
    if (kXTHalves == 1) return;
    XLRows lo(a + p.inDim, extents<int, kXTK, kXLTile>(), stride);
    op.run(lo, b, acc);
}

// BF16 weights: exact as bfloat.
struct XLBF16 {
    typedef ushort storage;
    typedef tensor<device bfloat, extents<int, kXTK, kXLTile>, tensor_inline> Weights;
    template <typename Acc>
    static void add(device half *a, uint k, uint, uint o0, uint, constant LinearParams &p, device const ushort *w,
                    device const ushort *, device const float *, thread Acc &acc) {
        Weights b((device bfloat *)w + ulong(o0) * p.wStride + k, extents<int, kXTK, kXLTile>(), array<int, 2>{1, int(p.wStride)});
        xl_products(a + k, p, b, acc);
    }
};
// Int4 weights: value (q + 8 as stored, q) times its group's scale. A k step
// is one group: x . q = x . (q + 8) - 8 sum(x), scaled as a float.
struct XLInt4 {
    typedef uint storage;
    typedef tensor<device uint4b_format, extents<int, kXTK, kXLTile>, tensor_inline> Weights;
    template <typename Acc>
    static void add(device half *a, uint k, uint r0, uint o0, uint lane, constant LinearParams &p, device const uint *w,
                    device const ushort *scales, device const float *sums, thread Acc &acc) {
        Weights b((device uchar *)(w + (ulong(o0) * p.wStride + k) / 8), extents<int, kXTK, kXLTile>(), array<int, 2>{1, int(p.wStride)});
        Acc part;
        xt_clear(part);
        xl_products(a + k, p, b, part);
        // Each lane reads one row's sum and one output's scale.
        float z = 8.0f * sums[ulong(r0 + lane) * (p.inDim / kXTK) + k / kXTK];
        float s = bf16(scales[(ulong(o0 + lane) * p.wStride + k) / kXTK]);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < part.get_capacity(); ++i) {
            auto at = part.get_multidimensional_index(i);    // (output, row) in this product
            acc[i] += (part[i] - simd_shuffle(z, ushort(at[1]))) * simd_shuffle(s, ushort(at[0]));
        }
    }
};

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
