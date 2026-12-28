#include "../include/tensor.h"
#include "../include/moe.h"

// ---- prefill: routed experts batched by expert, on TensorOps ---------------------
//
// The same work and buffers as moe/experts_mm.metal (tiles from moe_worklist,
// h and y per slot), with the products done by Metal's matmul2d, which runs
// on the GPU's neural accelerators (Apple10, M5) for 16-bit operands. For
// 4-bit experts (int4, fp4), whose values fit half exactly.
//
// Number format, products and staging: include/tensor.h. Each output is
// computed from its own row in a fixed k order by a product of one fixed
// shape, so results do not depend on how slots are tiled.

constant constexpr uint kXTOuts = 64;       // outputs per tile
#define kXTSimdgroups(ROWS) (((ROWS) / kXTSubRows) * (kXTOuts / kXTSubOuts))

struct RowScaleParams { uint cols; };

// scale[row]: the activation row's power of two. One simdgroup per row.
kernel void moe_row_scale(device const float *x         [[buffer(0)]],
                          device float *scale           [[buffer(1)]],
                          constant RowScaleParams &p    [[buffer(2)]],
                          uint row   [[threadgroup_position_in_grid]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    float s = xt_row_scale(x + ulong(row) * p.cols, p.cols, lane);
    if (lane == 0) scale[row] = s;
}

// h[slot, i] = expert_glu(x[t] . gate_e[i], x[t] . up_e[i]) for the tile's
// slots; Gated false (moe_up_tensor_*): one matrix, expert_glu(u, u), as moe_up_mm.
// Threadgroups (indirect): (ceil(inter / kXTOuts), tiles) x 32 kXTSimdgroups(ROWS).
template <uint ROWS, typename W, bool Gated>
kernel void moe_gate_up_tensor(device const float *x                                  [[buffer(0)]],
                               device const ExpertPtrs<typename W::storage> *experts  [[buffer(1)]],
                               device const int *slotList                             [[buffer(2)]],
                               device const uint4 *tiles                              [[buffer(3)]],
                               device float *h                                        [[buffer(4)]],
                               constant ExpertParams &p                               [[buffer(5)]],
                               device const float *xScale                             [[buffer(6)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<typename W::storage> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    constexpr uint M = Gated ? 2 : 1, threads = 32 * kXTSimdgroups(ROWS);
    uint n = tile.z, o0 = tg.x * kXTOuts, shift = ctz(p.group);
    device const int *slots = slotList + tile.y;
    threadgroup half A[2 * ROWS * kXTK], B[M * kXTOuts * kXTK];
    threadgroup float wScale[M * kXTOuts];
    for (uint i = tid; i < M * kXTOuts; i += threads)
        wScale[i] = xt_weight_scale(i < kXTOuts ? e.gateScale : e.upScale, o0 + i % kXTOuts, p.inter, p.hidden,
                                    p.hidden, shift);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sr = (sg / 2) * kXTSubRows, so = (sg % 2) * kXTSubOuts;
    bool active = sr < n;                       // short tiles leave whole simdgroups without rows
    auto row = [&](uint r) {
        uint t = uint(slots[r]) / p.topK;
        return XTRow{x + ulong(t) * p.hidden, xScale[t]};
    };
    XTAcc g, u;
    xt_clear(g);
    if (Gated) xt_clear(u);
    for (uint k0 = 0; k0 < p.hidden; k0 += kXTK) {
        xt_stage_act<ROWS, threads>(A, tid, k0, n, p.hidden, row);
        xt_stage_weight<kXTOuts, threads, W>(B, tid, k0, o0, p.inter, p.hidden, p.hidden, shift, wScale, e.gate, e.gateScale);
        if (Gated) xt_stage_weight<kXTOuts, threads, W>(B + kXTOuts * kXTK, tid, k0, o0, p.inter, p.hidden, p.hidden,
                                                        shift, wScale + kXTOuts, e.up, e.upScale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            xt_products<ROWS>(A, sr, XTStaged<half>(B + so * kXTK, extents<int, kXTK, kXTSubOuts>()), g);
            if (Gated) xt_products<ROWS>(A, sr, XTStaged<half>(B + (kXTOuts + so) * kXTK, extents<int, kXTK, kXTSubOuts>()), u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < g.get_capacity(); ++i) {
        if (!g.is_valid_element(i)) continue;
        auto at = g.get_multidimensional_index(i);      // (output, row) in this product
        uint r = sr + at[1], o = so + at[0];
        if (r >= n || o0 + o >= p.inter) continue;
        uint slot = uint(slots[r]);
        float xs = xScale[slot / p.topK];
        float gv = g[i] / xs / wScale[o];
        float uv = Gated ? u[i] / xs / wScale[(M - 1) * kXTOuts + o] : gv;
        h[ulong(slot) * p.inter + o0 + o] = expert_glu(e, o0 + o, gv, uv, p);
    }
}

// y[slot, o] = h[slot, :] . down_e[o, :] for the tile's slots (zeros if not owned).
// Threadgroups (indirect): (ceil(hidden / kXTOuts), tiles) x 32 kXTSimdgroups(ROWS).
template <uint ROWS, typename W>
kernel void moe_down_tensor(device const float *h                                    [[buffer(0)]],
                            device const ExpertPtrs<typename W::storage> *experts    [[buffer(1)]],
                            device const int *slotList                               [[buffer(2)]],
                            device const uint4 *tiles                                [[buffer(3)]],
                            device float *y                                          [[buffer(4)]],
                            constant ExpertParams &p                                 [[buffer(5)]],
                            device const float *hScale                               [[buffer(6)]],
                            uint2 tg   [[threadgroup_position_in_grid]],
                            uint tid   [[thread_index_in_threadgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<typename W::storage> e = experts[tile.x];
    constexpr uint threads = 32 * kXTSimdgroups(ROWS);
    uint n = tile.z, o0 = tg.x * kXTOuts, shift = ctz(p.group);
    device const int *slots = slotList + tile.y;
    if (e.down == nullptr) {
        for (uint c = tid; c < n * kXTOuts; c += threads) {
            uint o = o0 + c % kXTOuts;
            if (o < p.hidden) y[ulong(slots[c / kXTOuts]) * p.hidden + o] = 0.0f;
        }
        return;
    }
    threadgroup half A[2 * ROWS * kXTK], B[kXTOuts * kXTK];
    threadgroup float wScale[kXTOuts];
    for (uint i = tid; i < kXTOuts; i += threads)
        wScale[i] = xt_weight_scale(e.downScale, o0 + i, p.hidden, p.inter, p.inter, shift);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sr = (sg / 2) * kXTSubRows, so = (sg % 2) * kXTSubOuts;
    bool active = sr < n;
    auto row = [&](uint r) {
        uint slot = uint(slots[r]);
        return XTRow{h + ulong(slot) * p.inter, hScale[slot]};
    };
    XTAcc acc;
    xt_clear(acc);
    for (uint k0 = 0; k0 < p.inter; k0 += kXTK) {
        xt_stage_act<ROWS, threads>(A, tid, k0, n, p.inter, row);
        xt_stage_weight<kXTOuts, threads, W>(B, tid, k0, o0, p.hidden, p.inter, p.inter, shift, wScale, e.down, e.downScale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) xt_products<ROWS>(A, sr, XTStaged<half>(B + so * kXTK, extents<int, kXTK, kXTSubOuts>()), acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint r = sr + at[1], o = so + at[0];
        if (r >= n || o0 + o >= p.hidden) continue;
        uint slot = uint(slots[r]);
        y[ulong(slot) * p.hidden + o0 + o] = expert_down(e, o0 + o, acc[i] / hScale[slot] / wScale[o]);
    }
}

#define INSTANTIATE_XT(SUFFIX, ROWS, W)                                                               \
template [[host_name("moe_gate_up_tensor_" SUFFIX)]] kernel void moe_gate_up_tensor<ROWS, W, true>(  \
    device const float *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, device const float *, uint2, uint, uint);               \
template [[host_name("moe_up_tensor_" SUFFIX)]] kernel void moe_gate_up_tensor<ROWS, W, false>(      \
    device const float *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, device const float *, uint2, uint, uint);               \
template [[host_name("moe_down_tensor_" SUFFIX)]] kernel void moe_down_tensor<ROWS, W>(              \
    device const float *, device const ExpertPtrs<uint> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, device const float *, uint2, uint, uint);

INSTANTIATE_XT("r16_int4", 16, Load8Int4)
INSTANTIATE_XT("r32_int4", 32, Load8Int4)
INSTANTIATE_XT("r16_fp4", 16, Load8FP4)
INSTANTIATE_XT("r32_fp4", 32, Load8FP4)
