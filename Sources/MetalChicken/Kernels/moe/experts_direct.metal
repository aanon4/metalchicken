#include "../include/tensor.h"
#include "../include/moe.h"

// ---- prefill: fp4 routed experts on TensorOps, weights read in place -----------------
//
// moe/experts_tensor.metal stages both operands in threadgroup memory. Here
// the accelerators read them from device memory: the expert's FP4 words as
// they are stored, and activations split once into halves (hi + lo,
// include/tensor.h) with the rows of one expert next to each other. Each
// 32-wide k step is one scale group, so its products are scaled as floats
// and added up: the weights are never decoded or rounded.
//
// Rows are positions in moe_worklist_slots' list (a tile's are consecutive).
// A split row holds, for every 32 values, 32 hi halves then 32 lo halves:
// the size of the float row, so h is split in place and x into y's buffer.
// A short tile still reads 32 rows: the buffers end with 31 spare ones.

constant constexpr uint kXDRows = 32, kXDOuts = 32;     // one simdgroup's tile

struct SplitRowParams { uint cols, topK; };                // topK 0: split rows in place

// dst[pos] = row pos split, scale[pos] = its power of two. One simdgroup per row.
kernel void moe_split_rows(device const float *src      [[buffer(0)]],
                           device half *dst             [[buffer(1)]],
                           device float *scale          [[buffer(2)]],
                           device const int *slotList   [[buffer(3)]],
                           constant SplitRowParams &p      [[buffer(4)]],
                           uint pos   [[threadgroup_position_in_grid]],
                           uint lane  [[thread_index_in_simdgroup]])
{
    ulong row = p.topK == 0 ? pos : uint(slotList[pos]) / p.topK;
    device const float4 *x = (device const float4 *)(src + row * p.cols);
    device half *d = dst + ulong(pos) * 2 * p.cols;
    float s = xt_row_scale(src + row * p.cols, p.cols, lane);
    if (lane == 0) scale[pos] = s;
    simdgroup_barrier(mem_flags::mem_device);
    for (uint k = 0; k < p.cols / 4; k += 32) {         // four 32-value blocks per pass
        uint i = k + lane;
        bool mine = i < p.cols / 4;
        float4 v = mine ? x[i] * s : 0.0f;
        half4 hi = half4(v), lo = half4(v - float4(hi));
        simdgroup_barrier(mem_flags::mem_device);       // in place: every lane has read
        if (mine) {
            uint at = (i / 8) * 64 + (i % 8) * 4;
            *(device half4 *)(d + at) = hi;
            if (kXTHalves == 2) *(device half4 *)(d + at + 32) = lo;
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
}

// One product's operands in place: 32 x 32 blocks of longer rows.
typedef tensor<device half, extents<int, kXTK, kXDRows>, tensor_inline> XDRows;
typedef tensor<device metal_fp4_e2m1_format, extents<int, kXTK, kXDOuts>, tensor_inline> XDWeights;
typedef matmul2d<matmul2d_descriptor(kXDRows, kXDOuts, kXTK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> XDOp;
typedef decltype(metal::declval<thread XDOp &>()
                     .template get_destination_cooperative_tensor<XDRows, XDWeights, float>()) XDAcc;

// total += scale (of each output's group g) x (rows . weights) over the
// group's 32 values. a: the tile's first split row, cols values long; w and
// scales: output o0's row of weights and scales.
static inline void xd_step(device half *a, uint cols, device uint *w, device const ushort *scales, uint g, uint lane,
                           thread XDAcc &total) {
    XDOp op;
    XDAcc part;
    xt_clear(part);
    array<int, 2> as = {1, int(2 * cols)}, ws = {1, int(cols)};
    XDWeights b((device uchar *)(w + 4 * g), extents<int, kXTK, kXDOuts>(), ws);
    XDRows hi(a + 64 * g, extents<int, kXTK, kXDRows>(), as), lo(a + 64 * g + 32, extents<int, kXTK, kXDRows>(), as);
    op.run(hi, b, part);
    if (kXTHalves == 2) op.run(lo, b, part);
    float s = bf16(scales[lane * (cols / kXTK) + g]);     // each lane reads one output's
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < part.get_capacity(); ++i)
        total[i] += part[i] * simd_shuffle(s, ushort(part.get_multidimensional_index(i)[0]));
}

// h[pos, i] = expert_glu(x . gate_e[i], x . up_e[i]). Threadgroups
// (indirect): (inter / kXDOuts, tiles), one simdgroup.
kernel void moe_gate_up_direct_fp4(device half *x                                [[buffer(0)]],
                                   device const ExpertPtrs<uint> *experts        [[buffer(1)]],
                                   device const uint4 *tiles                     [[buffer(3)]],
                                   device float *h                               [[buffer(4)]],
                                   constant ExpertParams &p                      [[buffer(5)]],
                                   device const float *xScale                    [[buffer(6)]],
                                   uint2 tg   [[threadgroup_position_in_grid]],
                                   uint lane  [[thread_index_in_simdgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    if (e.gate == nullptr) return;
    uint o0 = tg.x * kXDOuts, groups = p.hidden / kXTK;
    device half *a = x + ulong(tile.y) * 2 * p.hidden;
    ulong w0 = ulong(o0) * (p.hidden / 8), s0 = ulong(o0) * groups;
    XDAcc g, u;
    xt_clear(g);
    xt_clear(u);
    for (uint k = 0; k < groups; ++k) xd_step(a, p.hidden, (device uint *)e.gate + w0, e.gateScale + s0, k, lane, g);
    for (uint k = 0; k < groups; ++k) xd_step(a, p.hidden, (device uint *)e.up + w0, e.upScale + s0, k, lane, u);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < g.get_capacity(); ++i) {
        if (!g.is_valid_element(i)) continue;
        auto at = g.get_multidimensional_index(i);
        uint pos = tile.y + at[1], o = o0 + at[0];
        if (uint(at[1]) >= tile.z) continue;
        float xs = xScale[pos];
        h[ulong(pos) * p.inter + o] = expert_glu(e, o, g[i] / xs, u[i] / xs, p);
    }
}

// y[slot, o] = h[pos, :] . down_e[o, :] (zeros if not owned), h split in place.
// Threadgroups (indirect): (hidden / kXDOuts, tiles), one simdgroup.
kernel void moe_down_direct_fp4(device half *h                                   [[buffer(0)]],
                                device const ExpertPtrs<uint> *experts           [[buffer(1)]],
                                device const int *slotList                       [[buffer(2)]],
                                device const uint4 *tiles                        [[buffer(3)]],
                                device float *y                                  [[buffer(4)]],
                                constant ExpertParams &p                         [[buffer(5)]],
                                device const float *hScale                       [[buffer(6)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint lane  [[thread_index_in_simdgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<uint> e = experts[tile.x];
    uint o0 = tg.x * kXDOuts, groups = p.inter / kXTK;
    if (e.down == nullptr) {
        for (uint r = 0; r < tile.z; ++r) y[ulong(slotList[tile.y + r]) * p.hidden + o0 + lane] = 0.0f;
        return;
    }
    device half *a = h + ulong(tile.y) * 2 * p.inter;
    device uint *w = (device uint *)e.down + ulong(o0) * (p.inter / 8);
    device const ushort *scales = e.downScale + ulong(o0) * groups;
    XDAcc acc;
    xt_clear(acc);
    for (uint k = 0; k < groups; ++k) xd_step(a, p.inter, w, scales, k, lane, acc);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        if (uint(at[1]) >= tile.z) continue;
        uint pos = tile.y + at[1], o = o0 + at[0];
        y[ulong(slotList[pos]) * p.hidden + o] = expert_down(e, o, acc[i] / hScale[pos]);
    }
}
