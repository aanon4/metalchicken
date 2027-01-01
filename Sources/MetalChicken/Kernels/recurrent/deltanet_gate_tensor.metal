#include "../include/linear_tensor.h"
#include "../include/rows.h"
#include "../include/int8.h"

// The gated norm of DeltaNet's output, written straight as the split rows the
// output projection reads (prefill, numerics.deltaNetKernels tensor):
// norm_rows_gate and linear_split_rows in one pass, without storing the
// normed rows in float32. CODES: in 8 bits instead (include/int8.h), for a projection
// that reads them so: `split` holds the codes, `scale` their scales.

constant constexpr uint kDGHead = 128;       // vDim: one head per simdgroup and pass
constant constexpr uint kDGGroups = 16;      // simdgroups per row

struct DeltaGateParams { uint heads, silu; float eps; };

// core, z: [rows, heads, 128]. HEADS: heads per simdgroup (kDGGroups * HEADS
// at least p.heads). Threadgroups: rows x 512.
template <typename L, uint HEADS, bool CODES>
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
        if (CODES) continue;
        a = abs(v[i]);
        m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
    }
    if (CODES) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < HEADS; ++i)
            int8_store(v[i], (i * kDGGroups + sg) * 32 + lane, width, 1.0f, (device char4 *)split + ulong(r) * (width / 4),
                       scale + ulong(r) * (width / 64), lane);
        return;
    }
    m = simd_max(m);
    if (lane == 0) largest[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < kDGGroups; ++s) m = max(m, largest[s]);
    float sc = xt_scale(m, 14);
    if (sg == 0 && lane == 0) scale[r] = sc;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < HEADS; ++i)
        xl_store_split(v[i] * sc, (i * kDGGroups + sg) * 32 + lane, r, width, lane, split, sums);
}

#define INSTANTIATE_DELTA_GATE(NAME, L, W, HEADS, CODES)                                                  \
template [[host_name(NAME)]] kernel void deltanet_gate_split<L, HEADS, CODES>(                           \
    device const float *, device const float *, device const W *, device half *, device float *,          \
    device float *, constant DeltaGateParams &, uint, uint, uint);
INSTANTIATE_DELTA_GATE("deltanet_gate_split_n1_f32", LoadF32, float, 1, false)
INSTANTIATE_DELTA_GATE("deltanet_gate_split_n2_f32", LoadF32, float, 2, false)
INSTANTIATE_DELTA_GATE("deltanet_gate_split_n4_f32", LoadF32, float, 4, false)
INSTANTIATE_DELTA_GATE("deltanet_gate_split_n1_bf16", LoadBF16, ushort, 1, false)
INSTANTIATE_DELTA_GATE("deltanet_gate_split_n2_bf16", LoadBF16, ushort, 2, false)
INSTANTIATE_DELTA_GATE("deltanet_gate_split_n4_bf16", LoadBF16, ushort, 4, false)
INSTANTIATE_DELTA_GATE("deltanet_gate_codes_n1_f32", LoadF32, float, 1, true)
INSTANTIATE_DELTA_GATE("deltanet_gate_codes_n2_f32", LoadF32, float, 2, true)
INSTANTIATE_DELTA_GATE("deltanet_gate_codes_n4_f32", LoadF32, float, 4, true)
INSTANTIATE_DELTA_GATE("deltanet_gate_codes_n1_bf16", LoadBF16, ushort, 1, true)
INSTANTIATE_DELTA_GATE("deltanet_gate_codes_n2_bf16", LoadBF16, ushort, 2, true)
INSTANTIATE_DELTA_GATE("deltanet_gate_codes_n4_bf16", LoadBF16, ushort, 4, true)

// The same into codes where the recurrence and z's projection left their results in 16 bits. core: by
// block of 16 tokens, [blocks][heads][128][16 tokens] (deltanet_tensor_scan); z: [rows, heads, 128]. A
// simdgroup takes four tokens of a head. Threadgroups: (blocks, heads) x 128.
template <typename L>
kernel void deltanet_gate_blocks(device const half *core                 [[buffer(0)]],
                                 device const half *z                    [[buffer(1)]],
                                 device const typename L::storage *norm  [[buffer(2)]],
                                 device char4 *codes                     [[buffer(3)]],
                                 device float *scale                     [[buffer(4)]],
                                 constant uint &rows                     [[buffer(5)]],
                                 constant DeltaGateParams &p             [[buffer(6)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint sg    [[simdgroup_index_in_threadgroup]],
                                 uint lane  [[thread_index_in_simdgroup]])
{
    uint width = p.heads * kDGHead, at = tg.y * 32 + lane;
    device const half *x = core + ((ulong(tg.x) * p.heads + tg.y) * kDGHead + 4 * lane) * 16 + 4 * sg;
    float4 weight = L::load4(norm, lane), c[4];                // c[i]: value i of the four tokens
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) c[i] = float4(*(device const half4 *)(x + 16 * i));
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        uint r = tg.x * 16 + 4 * sg + i;
        if (r >= rows) return;
        float4 a = {c[0][i], c[1][i], c[2][i], c[3][i]};
        float4 b = float4(((device const half4 *)(z + ulong(r) * width))[at]);
        float inv = rsqrt(simd_sum(dot(a, a)) / float(kDGHead) + p.eps);
        float4 s = 1.0f / (1.0f + exp(-b));
        int8_store((a * inv) * weight * (p.silu ? b * s : s), at, width, 1.0f, codes + ulong(r) * (width / 4),
                   scale + ulong(r) * (width / 64), lane);
    }
}

#define INSTANTIATE_DELTA_GATE_BLOCKS(NAME, L, W)                                                         \
template [[host_name(NAME)]] kernel void deltanet_gate_blocks<L>(                                        \
    device const half *, device const half *, device const W *, device char4 *, device float *,          \
    constant uint &, constant DeltaGateParams &, uint2, uint, uint);
INSTANTIATE_DELTA_GATE_BLOCKS("deltanet_gate_blocks_f32", LoadF32, float)
INSTANTIATE_DELTA_GATE_BLOCKS("deltanet_gate_blocks_bf16", LoadBF16, ushort)
