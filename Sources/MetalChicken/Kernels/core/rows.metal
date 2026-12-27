#include "../include/rows.h"

// ---- RMSNorm over rows with a weight offset ------------------------------------

struct NormRowsParams {
    uint rows;
    uint dim;
    uint groups;     // the weight has `groups` dim-wide parts; row r uses part r % groups
    uint inStride;
    uint outStride;
    float eps;
    float offset;    // 1 for (1 + w) norms, 0 for plain w
};

// out = x / sqrt(mean(x^2) + eps) * (offset + w). One threadgroup per row.
template <typename L>
kernel void norm_rows(device const float *x               [[buffer(0)]],
                      device const typename L::storage *w [[buffer(1)]],
                      device float *out                   [[buffer(2)]],
                      constant NormRowsParams &p          [[buffer(3)]],
                      uint row  [[threadgroup_position_in_grid]],
                      uint tid  [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    if (row >= p.rows) return;
    device const float *xr = x + row * p.inStride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kRowThreads) ss += xr[i] * xr[i];
    float inv = rsqrt(row_sum(ss, partial, lane, sg) / float(p.dim) + p.eps);
    uint wb = (row % p.groups) * p.dim;
    device float *o = out + row * p.outStride;
    for (uint i = tid; i < p.dim; i += kRowThreads) o[i] = (xr[i] * inv) * (p.offset + L::load(w, wb + i));
}

template [[host_name("norm_rows_f32")]] kernel void norm_rows<LoadF32>(
    device const float *, device const float *, device float *, constant NormRowsParams &, uint, uint, uint, uint);
template [[host_name("norm_rows_bf16")]] kernel void norm_rows<LoadBF16>(
    device const float *, device const ushort *, device float *, constant NormRowsParams &, uint, uint, uint, uint);

// norm_rows, then times sigmoid(g[row * gStride + i]), or silu(g) with
// `act` 1 (norm_rows then mul_sigmoid, fused: Ops.fusedDecode). One
// threadgroup per row.
template <typename L>
kernel void norm_rows_gate(device const float *x               [[buffer(0)]],
                           device const typename L::storage *w [[buffer(1)]],
                           device float *out                   [[buffer(2)]],
                           constant NormRowsParams &p          [[buffer(3)]],
                           device const float *g               [[buffer(4)]],
                           constant uint &gStride              [[buffer(5)]],
                           constant uint &act                  [[buffer(6)]],
                           uint row  [[threadgroup_position_in_grid]],
                           uint tid  [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    if (row >= p.rows) return;
    device const float *xr = x + row * p.inStride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kRowThreads) ss += xr[i] * xr[i];
    float inv = rsqrt(row_sum(ss, partial, lane, sg) / float(p.dim) + p.eps);
    uint wb = (row % p.groups) * p.dim;
    device float *o = out + row * p.outStride;
    device const float *gr = g + row * gStride;
    for (uint i = tid; i < p.dim; i += kRowThreads) {
        float n = (xr[i] * inv) * (p.offset + L::load(w, wb + i));
        o[i] = act == 1 ? n * silu_f(gr[i]) : n * sigmoid_f(gr[i]);
    }
}

template [[host_name("norm_rows_gate_f32")]] kernel void norm_rows_gate<LoadF32>(
    device const float *, device const float *, device float *, constant NormRowsParams &, device const float *,
    constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("norm_rows_gate_bf16")]] kernel void norm_rows_gate<LoadBF16>(
    device const float *, device const ushort *, device float *, constant NormRowsParams &, device const float *,
    constant uint &, constant uint &, uint, uint, uint, uint);

// ---- elementwise -----------------------------------------------------------------

// x = silu(x * scale). Grid: count.
kernel void scale_silu(device float *x            [[buffer(0)]],
                       constant float &scale      [[buffer(1)]],
                       constant uint &count       [[buffer(2)]],
                       uint i [[thread_position_in_grid]])
{
    if (i < count) x[i] = silu_f(x[i] * scale);
}

struct MulSigmoidParams { uint rows, cols, xStride, gStride, act; };

// x[r, c] *= sigmoid(g[r, c]), or silu(g[r, c]) with act 1. Grid: (cols, rows).
kernel void mul_sigmoid(device float *x                 [[buffer(0)]],
                        device const float *g           [[buffer(1)]],
                        constant MulSigmoidParams &p    [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    float gv = g[gid.y * p.gStride + gid.x];
    x[gid.y * p.xStride + gid.x] *= p.act == 1 ? silu_f(gv) : sigmoid_f(gv);
}

// x += a + b. Grid: count.
kernel void add_sum(device float *x            [[buffer(0)]],
                    device const float *a      [[buffer(1)]],
                    device const float *b      [[buffer(2)]],
                    constant uint &count       [[buffer(3)]],
                    uint i [[thread_position_in_grid]])
{
    if (i < count) x[i] += a[i] + b[i];
}
