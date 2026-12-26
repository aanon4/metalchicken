#include "../include/core.h"

// ---- RMSNorm ----------------------------------------------------------------

struct RMSNormParams {
    uint rows;
    uint dim;
    uint inStride;   // elements between rows of x
    uint outStride;  // elements between rows of out
    float eps;
    float offset;    // added to every weight ((1 + w) norms: 1)
};

// A norm weight plus the offset; exactly the weight when there is none (a
// -0 weight stays -0).
static inline float norm_weight(float w, constant RMSNormParams &p) { return p.offset == 0.0f ? w : p.offset + w; }

constant uint kNormThreads = 256;

// out = (offset + w) * x / sqrt(mean(x^2) + eps), per row. One threadgroup of
// kNormThreads per row; reduction order is fixed (deterministic).
template <typename L>
kernel void rms_norm(device const float *x                   [[buffer(0)]],
                     device const typename L::storage *w     [[buffer(1)]],
                     device float *out                       [[buffer(2)]],
                     constant RMSNormParams &p               [[buffer(3)]],
                     uint row  [[threadgroup_position_in_grid]],
                     uint tid  [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device const float *xr = x + row * p.inStride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kNormThreads) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    threadgroup float partial[kNormThreads / 32];
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kNormThreads / 32; ++s) total += partial[s];
    float inv = rsqrt(total / float(p.dim) + p.eps);
    device float *outr = out + row * p.outStride;
    for (uint i = tid; i < p.dim; i += kNormThreads) outr[i] = norm_weight(L::load(w, i), p) * (xr[i] * inv);
}

template [[host_name("rms_norm_f32")]] kernel void rms_norm<LoadF32>(
    device const float *, device const float *, device float *, constant RMSNormParams &, uint, uint, uint, uint);
template [[host_name("rms_norm_bf16")]] kernel void rms_norm<LoadBF16>(
    device const float *, device const ushort *, device float *, constant RMSNormParams &, uint, uint, uint, uint);

// Residual add then RMSNorm (one dispatch for `add` + `rms_norm`, bit-identical
// to them): x += d, written back, and out = rms_norm(x). Rows are dense
// (stride dim) in x, d and out. One threadgroup of kNormThreads per row; each
// thread touches the same elements as rms_norm, so no barrier is needed
// between the add and the norm's reads.
template <typename L>
kernel void add_rms_norm(device float *x                         [[buffer(0)]],
                         device const float *d                   [[buffer(1)]],
                         device const typename L::storage *w     [[buffer(2)]],
                         device float *out                       [[buffer(3)]],
                         constant RMSNormParams &p               [[buffer(4)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device float *xr = x + row * p.dim;
    device const float *dr = d + row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kNormThreads) {
        float v = xr[i] + dr[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float partial[kNormThreads / 32];
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kNormThreads / 32; ++s) total += partial[s];
    float inv = rsqrt(total / float(p.dim) + p.eps);
    device float *outr = out + row * p.dim;
    for (uint i = tid; i < p.dim; i += kNormThreads) outr[i] = norm_weight(L::load(w, i), p) * (xr[i] * inv);
}

template [[host_name("add_rms_norm_f32")]] kernel void add_rms_norm<LoadF32>(
    device float *, device const float *, device const float *, device float *, constant RMSNormParams &,
    uint, uint, uint, uint);
template [[host_name("add_rms_norm_bf16")]] kernel void add_rms_norm<LoadBF16>(
    device float *, device const float *, device const ushort *, device float *, constant RMSNormParams &,
    uint, uint, uint, uint);

// ---- LayerNorm ---------------------------------------------------------------
//
// torch.nn.LayerNorm: out = (x - mean) / sqrt(var + eps) * w (+ b), var the
// biased variance (two passes: mean, then mean of squared deviations), per
// row of `dim` (inStride / outStride as rms_norm). `hasBias` 0: b unread.
// One threadgroup of kNormThreads per row; fixed reduction order.
static inline float ln_row_sum(float v, threadgroup float *partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kNormThreads / 32; ++s) total += partial[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

template <typename L>
kernel void layer_norm(device const float *x                   [[buffer(0)]],
                       device const typename L::storage *w     [[buffer(1)]],
                       device float *out                       [[buffer(2)]],
                       constant RMSNormParams &p               [[buffer(3)]],
                       device const typename L::storage *b     [[buffer(4)]],
                       constant uint &hasBias                  [[buffer(5)]],
                       uint row  [[threadgroup_position_in_grid]],
                       uint tid  [[thread_position_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float partial[kNormThreads / 32];
    device const float *xr = x + row * p.inStride;
    float s = 0.0f;
    for (uint i = tid; i < p.dim; i += kNormThreads) s += xr[i];
    float mean = ln_row_sum(s, partial, lane, sg) / float(p.dim);
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kNormThreads) { float d = xr[i] - mean; ss += d * d; }
    float inv = rsqrt(ln_row_sum(ss, partial, lane, sg) / float(p.dim) + p.eps);
    device float *outr = out + row * p.outStride;
    for (uint i = tid; i < p.dim; i += kNormThreads) {
        float v = (xr[i] - mean) * inv * L::load(w, i);
        outr[i] = hasBias != 0 ? v + L::load(b, i) : v;
    }
}

template [[host_name("layer_norm_f32")]] kernel void layer_norm<LoadF32>(
    device const float *, device const float *, device float *, constant RMSNormParams &, device const float *,
    constant uint &, uint, uint, uint, uint);
template [[host_name("layer_norm_bf16")]] kernel void layer_norm<LoadBF16>(
    device const float *, device const ushort *, device float *, constant RMSNormParams &, device const ushort *,
    constant uint &, uint, uint, uint, uint);
