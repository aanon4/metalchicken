// Sums may be regrouped by the compiler (Metal's default is more; infinities
// and NaNs still count): 5% faster on M5 Max. The same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/lanes.h"
#include "../include/core.h"

// ---- int4 prefill linear with both operands in registers --------------------------
//
// Y[rows, out] = X[rows, in] W[out, in]^T for int4 weights, as linear_tensor,
// from the same split rows (linear_split_rows), but each lane loads its part of
// both operands straight into matmul2d's registers (include/lanes.h), with the
// scales already applied: linear_tensor multiplies the stored q + 8 and corrects
// and scales all its sums after every 32 values of k.
//
// M5 Max, 2026-12-29, one product per activation, 512 rows and more: 36 -> 43-44
// TFLOPS (the matrix units' limit is ~50). One simdgroup per tile that sums all of k
// at once: 47-49, but a third of the speed where there are few tiles; two runs
// of k: 46-47, slower below 100 rows. BF16 weights gain nothing (40-43 both
// ways). Holding the runs' sums in registers: slower than linear_tensor.
//
// k is summed in kLLRuns runs, each by a simdgroup of its own, added in order:
// always the same ones, so a row's bits depend neither on the tile's height
// nor on the other rows. Requires what linear_tensor does.

constant constexpr uint kLLRuns = 4;                  // simdgroups per tile

// Threadgroups: (ceil(out / 32), ceil(rows / (16 PARTS))) x 128 threads.
template <ushort PARTS>
kernel void linear_lanes(device const half *split       [[buffer(0)]],
                         device const uint *w           [[buffer(1)]],
                         device float *y                [[buffer(2)]],
                         constant LinearParams &p       [[buffer(3)]],
                         device const ushort *s         [[buffer(4)]],
                         device const float *scale      [[buffer(5)]],
                         uint2 tg    [[threadgroup_position_in_grid]],
                         uint sg     [[simdgroup_index_in_threadgroup]],
                         uint thread_lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[kLLRuns][4 * PARTS][32];  // [run][this lane's four sums, by row and output][lane]
    constexpr uint tile = 16 * PARTS;
    ushort lane = ushort(thread_lane);
    uint o0 = min(tg.x * 32, p.outDim - 32), r0 = min(tg.y * tile, max(p.rows, tile) - tile);
    ushort2 at = lane_at(lane);
    uint row = kXTHalves * p.inDim, plane = p.inDim;
    device const half *a = split + ulong(r0 + at.y) * row + at.x;
    auto load = [&](ushort i, ushort z, uint k) { return *(device const half4 *)(a + ulong(8 * i) * row + z * plane + k); };
    device const uint *w0 = w + ulong(o0) * (p.wStride / 8);
    device const ushort *s0 = s + ulong(o0) * (p.wStride / 32);
    float mine = xt_weight_scale(s0, lane, 32, p.inDim, p.wStride, 5);
    float4 ws;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) ws[j] = simd_shuffle(mine, ushort(at.y + 8 * j));

    LaneAcc a0, a1;
    xt_clear(a0);
    xt_clear(a1);
    uint steps = p.inDim / 32;
    lane_walk<PARTS>(load, w0, s0, p.wStride, sg * steps / kLLRuns * 32, (sg + 1) * steps / kLLRuns * 32, 5, ws, lane, a0, a1);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        part[sg][i][lane] = float4(a0[4 * i], a0[4 * i + 1], a0[4 * i + 2], a0[4 * i + 3]);
        if (PARTS == 2) part[sg][4 + i][lane] = float4(a1[4 * i], a1[4 * i + 1], a1[4 * i + 2], a1[4 * i + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sums i: rows y + 8 (i % 2) + 16 (i / 4), outputs x + 16 (i / 2 % 2) and the three after.
    float4 undo[2];
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) {
        undo[0][j] = 1.0f / simd_shuffle(mine, ushort(at.x + j));
        undo[1][j] = 1.0f / simd_shuffle(mine, ushort(at.x + 16 + j));
    }
    for (uint i = sg; i < 4 * PARTS; i += kLLRuns) {
        uint r = r0 + at.y + 8 * (i % 2) + 16 * (i / 4), high = i / 2 % 2;
        if (r >= p.rows) continue;
        float4 v = part[0][i][lane];
        #pragma clang loop unroll(full)
        for (uint q = 1; q < kLLRuns; ++q) v += part[q][i][lane];
        *(device packed_float4 *)(y + ulong(r) * p.outStride + o0 + at.x + 16 * high) = v * undo[high] / scale[r];
    }
}

#define INSTANTIATE_LINEAR_LANES(SUFFIX, PARTS)                                                                   \
template [[host_name("linear_lanes_" SUFFIX)]] kernel void linear_lanes<PARTS>(                           \
    device const half *, device const uint *, device float *, constant LinearParams &, device const ushort *,    \
    device const float *, uint2, uint, uint);
INSTANTIATE_LINEAR_LANES("r16_int4", 1)
INSTANTIATE_LINEAR_LANES("r32_int4", 2)
