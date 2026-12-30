#include "../include/linear_tensor.h"
#include "../include/rows.h"

// The gated norm of DeltaNet's output, written straight as the split rows the
// output projection reads (prefill, numerics.deltaNetKernels tensor):
// norm_rows_gate and linear_split_rows in one pass, without storing the
// normed rows in float32.

constant constexpr uint kDGHead = 128;       // vDim: one head per simdgroup and pass
constant constexpr uint kDGGroups = 16;      // simdgroups per row

struct DeltaGateParams { uint heads, silu; float eps; };

// core, z: [rows, heads, 128]. HEADS: heads per simdgroup (kDGGroups * HEADS
// at least p.heads). Threadgroups: rows x 512.
template <typename L, uint HEADS>
kernel void deltanet_gate_split(device const float *core                [[buffer(0)]],
                                device const float *z                   [[buffer(1)]],
                                device const typename L::storage *norm  [[buffer(2)]],
                                device half *split                      [[buffer(3)]],
                                device float *scale                     [[buffer(4)]],
                                device float *sums                      [[buffer(5)]],
                                constant DeltaGateParams &p             [[buffer(6)]],
                                uint r     [[threadgroup_position_in_grid]],
                                uint sg    [[simdgroup_index_in_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float largest[kDGGroups];
    uint width = p.heads * kDGHead;
    device const float4 *x = (device const float4 *)(core + ulong(r) * width);
    device const float4 *g = (device const float4 *)(z + ulong(r) * width);
    float4 weight = L::load4(norm, lane), v[HEADS];
    float m = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < HEADS; ++i) {
        uint at = (i * kDGGroups + sg) * 32 + lane;
        v[i] = 0.0f;
        if (at >= width / 4) continue;
        float4 a = x[at], b = g[at];
        float inv = rsqrt(simd_sum(dot(a, a)) / float(kDGHead) + p.eps);
        float4 s = 1.0f / (1.0f + exp(-b));
        v[i] = (a * inv) * weight * (p.silu ? b * s : s);
        a = abs(v[i]);
        m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
    }
    m = simd_max(m);
    if (lane == 0) largest[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < kDGGroups; ++s) m = max(m, largest[s]);
    float sc = xt_scale(m, 14);
    if (sg == 0 && lane == 0) scale[r] = sc;
    device half4 *hi = (device half4 *)(split + ulong(r) * kXTHalves * width), *lo = hi + width / 4;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < HEADS; ++i) {
        uint at = (i * kDGGroups + sg) * 32 + lane;
        if (at >= width / 4) continue;
        float4 f = v[i] * sc;
        half4 h = half4(f);
        hi[at] = h;
        if (kXTHalves == 1) f = float4(h);
        else lo[at] = half4(f - float4(h));
        float t = (f.x + f.y) + (f.z + f.w);
        t += simd_shuffle_xor(t, 1);
        t += simd_shuffle_xor(t, 2);
        t += simd_shuffle_xor(t, 4);
        if (lane % 8 == 0) sums[(ulong(r) * width) / kXTK + at / 8] = t;
    }
}

#define INSTANTIATE_DELTA_GATE(SUFFIX, L, W, HEADS)                                                       \
template [[host_name("deltanet_gate_split_" SUFFIX)]] kernel void deltanet_gate_split<L, HEADS>(          \
    device const float *, device const float *, device const W *, device half *, device float *,          \
    device float *, constant DeltaGateParams &, uint, uint, uint);
INSTANTIATE_DELTA_GATE("n1_f32", LoadF32, float, 1)
INSTANTIATE_DELTA_GATE("n2_f32", LoadF32, float, 2)
INSTANTIATE_DELTA_GATE("n4_f32", LoadF32, float, 4)
INSTANTIATE_DELTA_GATE("n1_bf16", LoadBF16, ushort, 1)
INSTANTIATE_DELTA_GATE("n2_bf16", LoadBF16, ushort, 2)
INSTANTIATE_DELTA_GATE("n4_bf16", LoadBF16, ushort, 4)
