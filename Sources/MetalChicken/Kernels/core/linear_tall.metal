// Sums may be regrouped by the compiler (Metal's default is more; infinities
// and NaNs still count): 5% faster on M5 Max. The same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/linear_tensor.h"
#include "../include/lanes.h"

// ---- int4 prefill linear in tall tiles, for calls with many of them -----------------
//
// linear_lanes' product from the same split rows, but a simdgroup takes 64 rows x
// 32 outputs, so that each weight is read and unpacked half as often, and sums all
// of k by itself: 32 values at a time, staged as halves in threadgroup memory (64 rows
// leave no registers for them), scales applied. The accelerators read the rows from
// device memory.
//
// M5 Max, 2026-12-30, one product per activation, TFLOPS, linear_lanes : this:
// 2048 x 8192, 128 / 512 / 2048 rows 43.6 : 47.1 / 44.3 : 49.2 / 44.0 : 49.0; 4096 x 2048, 256 / 512 rows
// 41.5 : 38.2 / 43.1 : 49.3; 2048 x 512, 512 / 2048 rows 39.2 : 21.6 / 44.8 : 47.7. Too few tiles leave
// GPU cores idle: hence `numerics.tensorLinearTallFrom`, rows x outputs. Two simdgroups on one stage,
// 96 or 128 rows, 64 outputs, 64 values of k at a time: no faster.
//
// Not linear_lanes' bits (k is summed in another order), but a row's do not
// depend on the others. Requires what linear_tensor does, and 64 rows to read.

constant constexpr uint kTallRows = 64;

// FULL: at least 64 rows. A kernel of its own for fewer: checking each row anywhere in it
// keeps the compiler from joining neighbouring stores (20% slower).
// Threadgroups: (ceil(out / 32), ceil(rows / 64)) x 32.
template <bool FULL>
kernel void linear_tall(device half *split             [[buffer(0)]],
                        device const uint *w           [[buffer(1)]],
                        device float *y                [[buffer(2)]],
                        constant LinearParams &p       [[buffer(3)]],
                        device const ushort *s         [[buffer(4)]],
                        device const float *scale      [[buffer(5)]],
                        uint2 tg    [[threadgroup_position_in_grid]],
                        uint lane   [[thread_index_in_simdgroup]])
{
    typedef tensor<device half, extents<int, kXTK, kTallRows>, tensor_inline> Rows;
    typedef tensor<threadgroup half, extents<int, kXTK, 32>, tensor_inline> Weights;
    matmul2d<matmul2d_descriptor(kTallRows, 32, kXTK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> op;
    threadgroup half stage[32 * kXTK];
    threadgroup float power[32];
    Weights b(stage, extents<int, kXTK, 32>(), array<int, 2>{1, int(kXTK)});
    auto acc = op.template get_destination_cooperative_tensor<Rows, Weights, float>();
    xt_clear(acc);

    uint o0 = min(tg.x * 32, p.outDim - 32), r0 = min(tg.y * kTallRows, max(p.rows, kTallRows) - kTallRows);
    device half *a = split + ulong(r0) * kXTHalves * p.inDim;
    array<int, 2> stride = {1, int(kXTHalves * p.inDim)};
    ulong row = ulong(o0 + lane) * p.wStride;           // this lane's weight row
    float mine = xt_weight_scale(s + ulong(o0) * (p.wStride / 32), lane, 32, p.inDim, p.wStride, 5);
    power[lane] = mine;
    threadgroup half4 *to = (threadgroup half4 *)(stage + kXTK * lane);
    for (uint k = 0; k < p.inDim; k += kXTK) {
        uint4 q = *(device const packed_uint4 *)(w + (row + k) / 8);
        half c = half(bf16(s[(row + k) / 32]) * mine);   // exact, as the products are
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 8; ++i) to[i] = lane_int4(ushort(q[i / 2] >> (16 * (i % 2)))) * c;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Rows hi(a + k, extents<int, kXTK, kTallRows>(), stride);
        op.run(hi, b, acc);
        if (kXTHalves == 1) continue;
        Rows lo(a + p.inDim + k, extents<int, kXTK, kTallRows>(), stride);
        op.run(lo, b, acc);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint r = r0 + at[1];
        if (FULL || r < p.rows) y[ulong(r) * p.outStride + o0 + at[0]] = acc[i] / power[at[0]] / scale[r];
    }
}

template [[host_name("linear_tall_int4")]] kernel void linear_tall<true>(
    device half *, device const uint *, device float *, constant LinearParams &, device const ushort *, device const float *, uint2, uint);
template [[host_name("linear_tall_short_int4")]] kernel void linear_tall<false>(
    device half *, device const uint *, device float *, constant LinearParams &, device const ushort *, device const float *, uint2, uint);
