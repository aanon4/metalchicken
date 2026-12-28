#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "../include/load8.h"
#include "../include/moe.h"

// ---- prefill: routed experts batched by expert, on TensorOps ---------------------
//
// The same work and buffers as moe/experts_mm.metal (tiles from moe_worklist,
// h and y per slot), with the products done by Metal's matmul2d, which runs
// on the GPU's neural accelerators (Apple10, M5) for 16-bit operands. For
// 4-bit experts (int4, fp4), whose values fit half exactly.
//
// float32 operands do not reach the accelerators, and rounding activations
// to half loses accuracy (~8e-4 of the output's RMS), so an activation is
// split into two halves, v = hi + lo, and both are multiplied: 3.5e-6, as
// float32 products give. (M5 Max, 2026-12-27, Moonlight's shape: float32
// 7 TFLOPS, hi + lo 17, hi alone 22.)
//
// Half's range is narrow, so every row is scaled by an exact power of two
// first and the product scaled back: activation rows to a largest magnitude
// in [2^14, 2^15) (moe_row_scale), weight rows to a largest scale in
// [2^11, 2^12) (so |value| < 2^15). Nothing overflows, and what falls below
// half's smallest step (2^-24) is under 2^-35 of the row's largest value.
//
// Each output is computed from its own row in a fixed k order by a product
// of one fixed shape, so results do not depend on how slots are tiled.

using namespace mpp::tensor_ops;

constant constexpr uint kXTOuts = 64, kXTK = 32;            // outputs per tile, k per step
constant constexpr uint kXTSubRows = 16, kXTSubOuts = 32;   // one simdgroup's product
#define kXTSimdgroups(ROWS) (((ROWS) / kXTSubRows) * (kXTOuts / kXTSubOuts))

typedef tensor<threadgroup half, extents<int, kXTK, kXTSubRows>, tensor_inline> XTAct;
typedef tensor<threadgroup half, extents<int, kXTK, kXTSubOuts>, tensor_inline> XTWeight;
typedef matmul2d<matmul2d_descriptor(kXTSubRows, kXTSubOuts, kXTK, false, true, false,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> XTOp;
typedef decltype(metal::declval<thread XTOp &>().get_destination_cooperative_tensor<XTAct, XTWeight, float>()) XTAcc;

// 2^(target - exponent of m) for a row's largest magnitude m; 1 for zero or
// non-finite rows (those give the NaN / infinity they should).
static inline float xt_scale(float m, int target) {
    if (m == 0.0f || !isfinite(m)) return 1.0f;
    return ldexp(1.0f, clamp(target - ilogb(m), -126, 126));
}

struct RowScaleParams { uint cols; };

// scale[row]: the activation row's power of two. One simdgroup per row.
kernel void moe_row_scale(device const float *x         [[buffer(0)]],
                          device float *scale           [[buffer(1)]],
                          constant RowScaleParams &p    [[buffer(2)]],
                          uint row   [[threadgroup_position_in_grid]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    device const float4 *v = (device const float4 *)(x + ulong(row) * p.cols);
    float4 m = 0.0f;
    for (uint i = lane; i < p.cols / 4; i += 32) m = max(m, abs(v[i]));
    float r = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    if (lane == 0) scale[row] = xt_scale(r, 14);
}

// Weight row o's power of two, from its group scales.
static inline float xt_weight_scale(device const ushort *scales, uint o, uint outDim, uint inDim, uint groupShift) {
    if (o >= outDim) return 1.0f;
    uint n = inDim >> groupShift;
    device const ushort *s = scales + ulong(o) * n;
    ushort m = 0;                                   // BF16 magnitudes order as integers
    for (uint g = 0; g < n; ++g) m = max(m, ushort(s[g] & 0x7FFF));
    return xt_scale(bf16(m), 11);
}

// Stages this thread's words of one k step: the slots' activations as two
// planes (hi, then lo) of ROWS x kXTK.
template <uint ROWS>
static inline void xt_stage_act(threadgroup half *A, uint tid, uint k0, uint n, uint inDim, uint rowDiv,
                                device const float *x, device const float *xScale, device const int *slots) {
    for (uint w = tid; w < ROWS * kXTK / 8; w += 32 * kXTSimdgroups(ROWS)) {
        uint r = w / (kXTK / 8), kk = (w % (kXTK / 8)) * 8;
        float4 v[2] = {0.0f, 0.0f};
        if (r < n && k0 + kk < inDim) {
            uint row = uint(slots[r]) / rowDiv;
            device const float4 *p = (device const float4 *)(x + ulong(row) * inDim + k0 + kk);
            float s = xScale[row];
            v[0] = p[0] * s; v[1] = p[1] * s;
        }
        for (uint j = 0; j < 2; ++j) {
            half4 hi = half4(v[j]);
            *(threadgroup half4 *)(A + r * kXTK + kk + 4 * j) = hi;
            *(threadgroup half4 *)(A + (ROWS + r) * kXTK + kk + 4 * j) = half4(v[j] - float4(hi));
        }
    }
}

// ... and one weight matrix's, kXTOuts x kXTK.
template <uint ROWS, typename W>
static inline void xt_stage_weight(threadgroup half *B, uint tid, uint k0, uint o0, uint outDim, uint inDim,
                                   uint groupShift, threadgroup const float *wScale,
                                   device const typename W::storage *p, device const ushort *scales) {
    for (uint w = tid; w < kXTOuts * kXTK / 8; w += 32 * kXTSimdgroups(ROWS)) {
        uint r = w / (kXTK / 8), kk = (w % (kXTK / 8)) * 8;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (o0 + r < outDim && k0 + kk < inDim) {
            typename W::Raw raw = W::fetch(p, scales, (o0 + r) * inDim + k0 + kk, groupShift);
            raw.sc *= wScale[r];
            W::decode(raw, v);
        }
        *(threadgroup half4 *)(B + r * kXTK + kk) = half4(v[0], v[1], v[2], v[3]);
        *(threadgroup half4 *)(B + r * kXTK + kk + 4) = half4(v[4], v[5], v[6], v[7]);
    }
}

static inline void xt_clear(thread XTAcc &c) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
}

// acc += (hi, then lo) x weights for simdgroup rows sr.. and outputs so..
template <uint ROWS>
static inline void xt_step(threadgroup half *A, threadgroup half *B, uint sr, uint so, thread XTAcc &acc) {
    XTOp op;
    XTWeight b(B + so * kXTK, extents<int, kXTK, kXTSubOuts>());
    XTAct hi(A + sr * kXTK, extents<int, kXTK, kXTSubRows>());
    op.run(hi, b, acc);
    XTAct lo(A + (ROWS + sr) * kXTK, extents<int, kXTK, kXTSubRows>());
    op.run(lo, b, acc);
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
        wScale[i] = xt_weight_scale(i < kXTOuts ? e.gateScale : e.upScale, o0 + i % kXTOuts, p.inter, p.hidden, shift);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sr = (sg / 2) * kXTSubRows, so = (sg % 2) * kXTSubOuts;
    bool active = sr < n;                       // short tiles leave whole simdgroups without rows
    XTAcc g, u;
    xt_clear(g);
    if (Gated) xt_clear(u);
    for (uint k0 = 0; k0 < p.hidden; k0 += kXTK) {
        xt_stage_act<ROWS>(A, tid, k0, n, p.hidden, p.topK, x, xScale, slots);
        xt_stage_weight<ROWS, W>(B, tid, k0, o0, p.inter, p.hidden, shift, wScale, e.gate, e.gateScale);
        if (Gated) xt_stage_weight<ROWS, W>(B + kXTOuts * kXTK, tid, k0, o0, p.inter, p.hidden, shift,
                                            wScale + kXTOuts, e.up, e.upScale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            xt_step<ROWS>(A, B, sr, so, g);
            if (Gated) xt_step<ROWS>(A, B + kXTOuts * kXTK, sr, so, u);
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
        wScale[i] = xt_weight_scale(e.downScale, o0 + i, p.hidden, p.inter, shift);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sr = (sg / 2) * kXTSubRows, so = (sg % 2) * kXTSubOuts;
    bool active = sr < n;
    XTAcc acc;
    xt_clear(acc);
    for (uint k0 = 0; k0 < p.inter; k0 += kXTK) {
        xt_stage_act<ROWS>(A, tid, k0, n, p.inter, 1, h, hScale, slots);
        xt_stage_weight<ROWS, W>(B, tid, k0, o0, p.hidden, p.inter, shift, wScale, e.down, e.downScale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) xt_step<ROWS>(A, B, sr, so, acc);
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
