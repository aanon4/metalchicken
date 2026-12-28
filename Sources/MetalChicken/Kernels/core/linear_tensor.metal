#include "../include/tensor.h"
#include "../include/core.h"

// ---- prefill linear on TensorOps --------------------------------------------------
//
// Y[rows, out] = X[rows, in] W[out, in]^T, as core/linear_mm.metal, with the
// products done by matmul2d on the GPU's neural accelerators (include/tensor.h
// has the number format). BF16 weights are read by the accelerators straight
// from the weight buffer, as bfloat and unscaled: 19 TFLOPS on M5 Max against
// linear_mm64's 11 (staging them in threadgroup memory: 14). Int4 weights are
// staged as half.
//
// Tiles of kXLRows x kXLOuts, one 16 x 32 product per simdgroup, k in steps of
// 32, always in the same order: a row's bits do not depend on the rows that
// share its tile.

constant constexpr uint kXLRows = 32, kXLOuts = 128;
constant constexpr uint kXLAcross = kXLOuts / kXTSubOuts;               // simdgroups per row block
constant constexpr uint kXLThreads = 32 * (kXLRows / kXTSubRows) * kXLAcross;

struct XLBF16 {
    typedef ushort storage;
    typedef bfloat staged;
    static constexpr constant bool direct = true;
    static void scales(threadgroup float *, uint, uint, constant LinearParams &, device const ushort *) {}
    static float scale(threadgroup const float *, uint) { return 1.0f; }
    static void stage(threadgroup bfloat *B, uint tid, uint k0, uint o0, constant LinearParams &p,
                      threadgroup const float *, device const ushort *w, device const ushort *) {
        for (uint i = tid; i < kXLOuts * kXTK / 8; i += kXLThreads) {
            uint r = i / (kXTK / 8), kk = (i % (kXTK / 8)) * 8;
            bool ok = o0 + r < p.outDim && k0 + kk < p.inDim;
            device const ushort *v = w + (ok ? (o0 + r) * p.wStride + k0 + kk : 0);
            for (uint j = 0; j < 8; ++j) B[r * kXTK + kk + j] = as_type<bfloat>(ok ? v[j] : ushort(0));
        }
    }
};
struct XLInt4 {
    typedef uint storage;
    typedef half staged;
    static constexpr constant bool direct = false;
    static void scales(threadgroup float *wScale, uint tid, uint o0, constant LinearParams &p, device const ushort *s) {
        for (uint i = tid; i < kXLOuts; i += kXLThreads)
            wScale[i] = xt_weight_scale(s, o0 + i, p.outDim, p.inDim, p.wStride, p.groupShift);
    }
    static float scale(threadgroup const float *wScale, uint o) { return wScale[o]; }
    static void stage(threadgroup half *B, uint tid, uint k0, uint o0, constant LinearParams &p,
                      threadgroup const float *wScale, device const uint *w, device const ushort *s) {
        xt_stage_weight<kXLOuts, kXLThreads, Load8Int4>(B, tid, k0, o0, p.outDim, p.inDim, p.wStride, p.groupShift,
                                                        wScale, w, s);
    }
};

// Requires inDim % 8 == 0. Threadgroups: (ceil(out / kXLOuts), ceil(rows / kXLRows)) x kXLThreads.
template <typename W>
kernel void linear_tensor(device const float *x                   [[buffer(0)]],
                          device const typename W::storage *w     [[buffer(1)]],
                          device float *y                         [[buffer(2)]],
                          constant LinearParams &p                [[buffer(3)]],
                          device const ushort *s                  [[buffer(4)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]],
                          uint sg    [[simdgroup_index_in_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    typedef typename W::staged WT;
    threadgroup half A[2 * kXLRows * kXTK];
    threadgroup WT B[kXLOuts * kXTK];
    threadgroup float xScale[kXLRows], wScale[kXLOuts];
    uint o0 = tg.x * kXLOuts, r0 = tg.y * kXLRows, n = min(kXLRows, p.rows - r0);
    for (uint r = sg; r < n; r += kXLThreads / 32) {
        float v = xt_row_scale(x + ulong(r0 + r) * p.inStride, p.inDim, lane);
        if (lane == 0) xScale[r] = v;
    }
    W::scales(wScale, tid, o0, p, s);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sr = (sg / kXLAcross) * kXTSubRows, so = (sg % kXLAcross) * kXTSubOuts;
    bool active = sr < n && o0 + so < p.outDim;     // simdgroups past the matrix have nothing to do
    auto row = [&](uint r) { return XTRow{x + ulong(r0 + r) * p.inStride, xScale[r]}; };
    XTAccumulator<WT> acc;
    xt_clear(acc);
    for (uint k0 = 0; k0 < p.inDim; k0 += kXTK) {
        // Edge tiles and a last partial k step are staged, padded with zeros.
        bool direct = W::direct && o0 + kXLOuts <= p.outDim && k0 + kXTK <= p.inDim;
        xt_stage_act<kXLRows, kXLThreads>(A, tid, k0, n, p.inDim, row);
        if (!direct) W::stage(B, tid, k0, o0, p, wScale, w, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && direct) {
            typedef tensor<device WT, dextents<int, 2>, tensor_inline> Direct;
            xt_products<kXLRows>(A, sr, Direct((device WT *)w + ulong(o0 + so) * p.wStride + k0,
                                               dextents<int, 2>(kXTK, kXTSubOuts), array<int, 2>{1, int(p.wStride)}), acc);
        } else if (active) {
            xt_products<kXLRows>(A, sr, XTStaged<WT>(B + so * kXTK, extents<int, kXTK, kXTSubOuts>()), acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);    // (output, row) in this product
        uint r = sr + at[1], o = so + at[0];
        if (r < n && o0 + o < p.outDim)
            y[ulong(r0 + r) * p.outStride + o0 + o] = acc[i] / xScale[r] / W::scale(wScale, o);
    }
}

#define INSTANTIATE_LINEAR_TENSOR(SUFFIX, W, T)                                                                  \
template [[host_name("linear_tensor_" SUFFIX)]] kernel void linear_tensor<W>(                                   \
    device const float *, device const T *, device float *, constant LinearParams &, device const ushort *,     \
    uint2, uint, uint, uint);
INSTANTIATE_LINEAR_TENSOR("bf16", XLBF16, ushort)
INSTANTIATE_LINEAR_TENSOR("int4", XLInt4, uint)
