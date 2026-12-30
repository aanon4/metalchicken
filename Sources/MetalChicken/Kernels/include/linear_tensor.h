#include "tensor.h"
#include "core.h"

// Tiles of matmul2d reading split rows (core/linear_tensor.metal's
// linear_split_rows, hyper/hyper_tensor.metal's hc_norm_split) and weights
// from device memory: shared by linear_tensor and hc_up_mix_tensor.

constant constexpr uint kXLTile = 32;                 // rows and outputs of a tile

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
