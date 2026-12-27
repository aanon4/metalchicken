#include "../include/moe_fast.h"

// h[t, k, i] = silu(x[t] . gate_e[i]) * (x[t] . up_e[i]).
// Gated false (moe_up_fast_*): the up product only, as moe_up_* (ref).
// Threadgroups: (ceil(inter / kRowsPerGroup), topK, tokens) x (32 * kRowsPerGroup).
template <typename L, bool Gated>
kernel void moe_gate_up_fast(device const float *x                                  [[buffer(0)]],
                             device const ExpertPtrs<typename L::storage> *experts  [[buffer(1)]],
                             device const int *indices                              [[buffer(2)]],
                             device float *h                                        [[buffer(3)]],
                             constant ExpertParams &p                               [[buffer(4)]],
                             uint3 tg   [[threadgroup_position_in_grid]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    uint i = tg.x * kRowsPerGroup + sg, k = tg.y, t = tg.z;
    if (i >= p.inter) return;   // uniform per simdgroup
    uint slot = t * p.topK + k;
    ExpertPtrs<typename L::storage> e = experts[indices[slot]];
    if (e.gate == nullptr) { if (lane == 0) h[slot * p.inter + i] = 0.0f; return; }   // not owned
    device const float *xt = x + t * p.hidden;
    uint words = p.hidden / 8, row = i * p.hidden;
    float g = 0.0f, u = 0.0f;
    float xv[8];
    for (uint w = lane; w < words; w += 32) {
        load8(xt + 8 * w, xv);
        if (Gated) g += L::dot8(e.gate, e.gateScale, row + 8 * w, xv, ctz(p.group));
        u += L::dot8(e.up, e.upScale, row + 8 * w, xv, ctz(p.group));
    }
    if (Gated) g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0) h[slot * p.inter + i] = expert_glu(e, i, Gated ? g : u, u, p);
}

// y[t, k, o] = h[t, k, :] . down_e[o, :].
// Threadgroups: (ceil(hidden / kRowsPerGroup), topK, tokens) x (32 * kRowsPerGroup).
template <typename L>
kernel void moe_down_fast(device const float *h                                    [[buffer(0)]],
                          device const ExpertPtrs<typename L::storage> *experts    [[buffer(1)]],
                          device const int *indices                                [[buffer(2)]],
                          device float *y                                          [[buffer(3)]],
                          constant ExpertParams &p                                 [[buffer(4)]],
                          uint3 tg   [[threadgroup_position_in_grid]],
                          uint sg    [[simdgroup_index_in_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    uint o = tg.x * kRowsPerGroup + sg, k = tg.y, t = tg.z;
    if (o >= p.hidden) return;
    uint slot = t * p.topK + k;
    ExpertPtrs<typename L::storage> e = experts[indices[slot]];
    if (e.down == nullptr) { if (lane == 0) y[slot * p.hidden + o] = 0.0f; return; }
    device const float *ht = h + slot * p.inter;
    uint words = p.inter / 8, row = o * p.inter;
    float a = 0.0f;
    float hv[8];
    for (uint w = lane; w < words; w += 32) {
        load8(ht + 8 * w, hv);
        a += L::dot8(e.down, e.downScale, row + 8 * w, hv, ctz(p.group));
    }
    a = simd_sum(a);
    if (lane == 0) y[slot * p.hidden + o] = expert_down(e, o, a);
}

#define INSTANTIATE_FAST(SUFFIX, L, T)                                                           \
template [[host_name("moe_gate_up_fast_" SUFFIX)]] kernel void moe_gate_up_fast<L, true>(        \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3, uint, uint);                                                 \
template [[host_name("moe_up_fast_" SUFFIX)]] kernel void moe_gate_up_fast<L, false>(            \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3, uint, uint);                                                 \
template [[host_name("moe_down_fast_" SUFFIX)]] kernel void moe_down_fast<L>(                    \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3, uint, uint);

INSTANTIATE_FAST("f32", Dot8F32, float)
INSTANTIATE_FAST("bf16", Dot8BF16, ushort)
INSTANTIATE_FAST("int4", Dot8Int4, uint)
INSTANTIATE_FAST("fp4", Dot8FP4, uint)
