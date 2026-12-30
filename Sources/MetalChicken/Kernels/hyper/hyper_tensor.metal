#include "../include/linear_tensor.h"
#include "../include/hyper.h"

// Hyper-connection reads of prompt chunks, in fewer passes over memory
// (numerics.hyperKernels tensor): hc_norm_split, linear_tensor (down),
// scale_silu, linear_split_rows, hc_up_mix_tensor instead of hc_write,
// norm_rows, linear_split_rows, linear_tensor, scale_silu, linear_split_rows,
// linear_tensor, hc_mix and linear_wide. The normed streams are never stored
// in float32: the down projection reads their split rows, and the mix works
// them out again from the streams (the same bits). Learnt from Splash 1.9.2
// (github.com/incoai/splash).

constant constexpr uint kHTStreams = 4;               // at most
constant constexpr uint kHTThreads = 512;             // per row of hc_norm_split

struct HyperTensorParams {
    uint rows, hidden, streams;
    uint write;      // 1: first streams += y * 2 sigmoid(inject / streams), as hc_write
    uint inject;     // 1: the row's inject logits
    float eps, offset;
};

// Sums over the row's threads, in a fixed order.
static inline float4 ht_sum(float4 v, threadgroup float4 *partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = partial[0];
    for (uint s = 1; s < kHTThreads / 32; ++s) total += partial[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// One row: [the last block's output into the streams], each stream's RMS norm
// (inv[r, s] = 1 / rms), the normed row as linear_split_rows writes it (split,
// scale, sums) and its inject logits, wi x normed, over the old ones.
// N: values of four per thread (streams * hidden = 4 * 512 * N at most).
// Threadgroups: rows x 512.
template <typename L, uint N>
kernel void hc_norm_split(device float *streams                   [[buffer(0)]],
                          device const float *y                   [[buffer(1)]],
                          device float *logits                    [[buffer(2)]],
                          device const typename L::storage *norm  [[buffer(3)]],
                          device const typename L::storage *wi    [[buffer(4)]],
                          device half *split                      [[buffer(5)]],
                          device float *scale                     [[buffer(6)]],
                          device float *sums                      [[buffer(7)]],
                          device float *inv                       [[buffer(8)]],
                          constant HyperTensorParams &p           [[buffer(9)]],
                          uint r     [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]],
                          uint sg    [[simdgroup_index_in_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 partial[kHTThreads / 32];
    uint width = p.streams * p.hidden, hidden4 = p.hidden / 4;
    device float4 *x = (device float4 *)(streams + ulong(r) * width);
    device float *own = logits + r * p.streams;
    float4 old = 0.0f;
    if (p.write) for (uint s = 0; s < p.streams; ++s) old[s] = 2.0f * sigmoid_f(own[s] / float(p.streams));

    float4 v[N], ss = 0.0f, big = 0.0f;
    uint stream[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHTThreads + tid;
        stream[i] = at / hidden4;
        v[i] = 0.0f;
        if (at >= width / 4) continue;
        v[i] = x[at];
        if (p.write) {
            v[i] += ((device const float4 *)(y + ulong(r) * p.hidden))[at % hidden4] * old[stream[i]];
            x[at] = v[i];
        }
        ss = select(ss, ss + dot(v[i], v[i]), uint4(0, 1, 2, 3) == stream[i]);
    }
    float4 rms = rsqrt(ht_sum(ss, partial, lane, sg) / float(p.hidden) + p.eps);
    if (tid < p.streams) inv[r * p.streams + tid] = rms[tid];
    float m = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHTThreads + tid;
        if (at >= width / 4) continue;
        v[i] = (v[i] * rms[stream[i]]) * (p.offset + L::load4(norm, at));
        float4 a = abs(v[i]);
        m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
    }
    m = simd_max(m);
    if (lane == 0) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < kHTThreads / 32; ++s) m = max(m, partial[s].x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = xt_scale(m, 14);
    if (tid == 0) scale[r] = sc;

    device half4 *hi = (device half4 *)(split + ulong(r) * kXTHalves * width), *lo = hi + width / 4;
    float4 d = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        uint at = i * kHTThreads + tid;
        bool mine = at < width / 4;
        if (p.inject && mine)
            for (uint j = 0; j < p.streams; ++j) d[j] += dot(L::load4(wi, j * (width / 4) + at), v[i]);
        float4 f = mine ? v[i] * sc : 0.0f;
        half4 h = half4(f);
        if (mine) hi[at] = h;
        if (kXTHalves == 1) f = float4(h);
        else if (mine) lo[at] = half4(f - float4(h));
        float t = (f.x + f.y) + (f.z + f.w);
        t += simd_shuffle_xor(t, 1);
        t += simd_shuffle_xor(t, 2);
        t += simd_shuffle_xor(t, 4);
        if (mine && lane % 8 == 0) sums[ulong(r) * (width / kXTK) + at / 8] = t;
    }
    if (!p.inject) return;
    d = ht_sum(d, partial, lane, sg);
    if (tid < p.streams) own[tid] = d[tid];
}

// mixed[r, j] = mean over s of sigmoid(up[s * h + j] . down[r]) * normed[r, s * h + j]
// (linear_tensor for the up projection, then hc_mix), from down's split rows;
// normed = (streams * inv) * (offset + norm) as hc_norm_split has it.
// One simdgroup per stream; q.outDim = streams * hidden, q.inDim the rank.
// Threadgroups: (hidden / 32, ceil(rows / 32)) x 32 * streams.
template <typename W, typename L>
kernel void hc_up_mix_tensor(device half *split                      [[buffer(0)]],
                             device const typename W::storage *up    [[buffer(1)]],
                             device float *mixed                     [[buffer(2)]],
                             constant LinearParams &q                [[buffer(3)]],
                             device const ushort *us                 [[buffer(4)]],
                             device const float *scale               [[buffer(5)]],
                             device const float *sums                [[buffer(6)]],
                             device const float *streams             [[buffer(7)]],
                             device const typename L::storage *norm  [[buffer(8)]],
                             device const float *inv                 [[buffer(9)]],
                             constant HyperTensorParams &p           [[buffer(10)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 part[kHTStreams][kXLTile * kXLTile / 4];
    typedef decltype(metal::declval<thread XLOp &>()
                         .template get_destination_cooperative_tensor<XLRows, typename W::Weights, float>()) Acc;
    Acc acc;
    xt_clear(acc);
    uint j0 = tg.x * kXLTile, o0 = sg * p.hidden + j0;
    uint r0 = min(tg.y * kXLTile, max(p.rows, kXLTile) - kXLTile);
    device half *a = split + ulong(r0) * kXTHalves * q.inDim;
    for (uint k = 0; k < q.inDim; k += kXTK) W::add(a, k, r0, o0, lane, q, up, us, sums, acc);
    threadgroup float *mine = (threadgroup float *)part[sg];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        mine[at[1] * kXLTile + at[0]] = acc[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < kXLTile * kXLTile / 4; i += 32) {
        uint r = r0 + i / (kXLTile / 4), c = o0 / 4 + i % (kXLTile / 4);
        if (r >= p.rows) break;
        float4 x = ((device const float4 *)(streams + ulong(r) * q.outDim))[c];
        float4 xn = (x * inv[r * p.streams + sg]) * (p.offset + L::load4(norm, c));
        float4 u = part[sg][i] / scale[r];
        part[sg][i] = float4(sigmoid_f(u.x), sigmoid_f(u.y), sigmoid_f(u.z), sigmoid_f(u.w)) * xn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg * 32 + lane; i < kXLTile * kXLTile / 4; i += p.streams * 32) {
        uint r = r0 + i / (kXLTile / 4);
        if (r >= p.rows) break;
        float4 v = part[0][i];
        for (uint s = 1; s < p.streams; ++s) v += part[s][i];
        ((device float4 *)(mixed + ulong(r) * p.hidden))[j0 / 4 + i % (kXLTile / 4)] = v / float(p.streams);
    }
}

struct HTF32 {
    typedef float storage;
    static float4 load4(device const float *w, uint at) { return ((device const float4 *)w)[at]; }
};
struct HTBF16 {
    typedef ushort storage;
    static float4 load4(device const ushort *w, uint at) {
        return as_type<float4>(uint4(((device const ushort4 *)w)[at]) << 16);
    }
};

#define INSTANTIATE_HC_NORM_SPLIT(SUFFIX, L, T, N, NS)                                                           \
template [[host_name("hc_norm_split_n" NS "_" SUFFIX)]] kernel void hc_norm_split<L, N>(                        \
    device float *, device const float *, device float *, device const T *, device const T *, device half *,   \
    device float *, device float *, device float *, constant HyperTensorParams &, uint, uint, uint, uint);
INSTANTIATE_HC_NORM_SPLIT("f32", HTF32, float, 1, "1")
INSTANTIATE_HC_NORM_SPLIT("f32", HTF32, float, 4, "4")
INSTANTIATE_HC_NORM_SPLIT("f32", HTF32, float, 8, "8")
INSTANTIATE_HC_NORM_SPLIT("bf16", HTBF16, ushort, 1, "1")
INSTANTIATE_HC_NORM_SPLIT("bf16", HTBF16, ushort, 4, "4")
INSTANTIATE_HC_NORM_SPLIT("bf16", HTBF16, ushort, 8, "8")

#define INSTANTIATE_HC_UP_MIX_TENSOR(SUFFIX, W, WT, L, T)                                                        \
template [[host_name("hc_up_mix_tensor_" SUFFIX)]] kernel void hc_up_mix_tensor<W, L>(                          \
    device half *, device const WT *, device float *, constant LinearParams &, device const ushort *,          \
    device const float *, device const float *, device const float *, device const T *, device const float *,  \
    constant HyperTensorParams &, uint2, uint, uint);
INSTANTIATE_HC_UP_MIX_TENSOR("bf16_f32", XLBF16, ushort, HTF32, float)
INSTANTIATE_HC_UP_MIX_TENSOR("bf16_bf16", XLBF16, ushort, HTBF16, ushort)
INSTANTIATE_HC_UP_MIX_TENSOR("int4_f32", XLInt4, uint, HTF32, float)
INSTANTIATE_HC_UP_MIX_TENSOR("int4_bf16", XLInt4, uint, HTBF16, ushort)
