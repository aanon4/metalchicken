#include "../include/core.h"

// ---- element-wise -----------------------------------------------------------

// out[i] = 0
kernel void zero(device float *out        [[buffer(0)]],
                 constant uint &count     [[buffer(1)]],
                 uint i [[thread_position_in_grid]])
{
    if (i < count) out[i] = 0.0f;
}

// out[i] = x[i]
kernel void copy_floats(device const float *x [[buffer(0)]],
                        device float *out     [[buffer(1)]],
                        constant uint &count  [[buffer(2)]],
                        uint i [[thread_position_in_grid]])
{
    if (i < count) out[i] = x[i];
}

// Rows of several sequences to their own buffers (batched steps: each
// session's cache rows): for every target t, rows [srcRow, srcRow + rows)
// of x go to t.dst (a GPU address; the host declares the buffers with
// useResource) row by row. Grid: (width, total rows).
struct ScatterParams { uint width, rows, targets; };

kernel void scatter_rows(device const float *x              [[buffer(0)]],
                         constant ScatterTarget *targets    [[buffer(1)]],
                         constant ScatterParams &p          [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, r = gid.y;
    if (i >= p.width || r >= p.rows) return;
    for (uint t = 0; t < p.targets; ++t) {
        ScatterTarget g = targets[t];
        if (r >= g.srcRow && r < g.srcRow + g.rows) {
            device float *dst = (device float *)g.dst;
            dst[(r - g.srcRow) * p.width + i] = x[r * p.width + i];
            return;
        }
    }
}

// scatter_rows into split rows (include/attention.h, SplitKV): `width` halves, then
// what rounding left. Width % 4 == 0. Grid: (width / 4, total rows).
kernel void scatter_rows_split(device const float4 *x             [[buffer(0)]],
                               constant ScatterTarget *targets    [[buffer(1)]],
                               constant ScatterParams &p          [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]])
{
    uint cols = p.width / 4, i = gid.x, r = gid.y;
    if (i >= cols || r >= p.rows) return;
    for (uint t = 0; t < p.targets; ++t) {
        ScatterTarget g = targets[t];
        if (r >= g.srcRow && r < g.srcRow + g.rows) {
            device half4 *dst = (device half4 *)g.dst + ulong(r - g.srcRow) * 2 * cols;
            float4 v = x[ulong(r) * cols + i];
            dst[i] = half4(v);
            dst[cols + i] = half4(v - float4(half4(v)));
            return;
        }
    }
}

// out[i] = act(gate[i]) * up[i] (glu_act: 0 SiLU, 1 GELU-tanh)
kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up   [[buffer(1)]],
                   device float *out        [[buffer(2)]],
                   constant uint &count     [[buffer(3)]],
                   constant uint &act       [[buffer(4)]],
                   uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    out[i] = glu_act(gate[i], act) * up[i];
}

// x[i] = act(x[i]) (an ungated MLP's activation; codes as glu_act).
kernel void activate_floats(device float *x       [[buffer(0)]],
                            constant uint &count  [[buffer(1)]],
                            constant uint &act    [[buffer(2)]],
                            uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    x[i] = glu_act(x[i], act);
}

// x[r, c] *= v[c] over rows of `cols` (Falcon-H1's Mamba2 in_proj scales).
kernel void scale_columns(device float *x        [[buffer(0)]],
                          device const float *v  [[buffer(1)]],
                          constant uint &cols    [[buffer(2)]],
                          constant uint &count   [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    x[i] *= v[i % cols];
}

// x[i] *= s (Gemma's embedding scale).
kernel void scale_floats(device float *x       [[buffer(0)]],
                         constant float &s     [[buffer(1)]],
                         constant uint &count  [[buffer(2)]],
                         uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    x[i] *= s;
}

// x[i] = cap * tanh(x[i] / cap) (final logit softcapping; as torch: the
// division, a precise tanh, then the product).
kernel void softcap_floats(device float *x       [[buffer(0)]],
                           constant float &cap   [[buffer(1)]],
                           constant uint &count  [[buffer(2)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    x[i] = precise::tanh(x[i] / cap) * cap;
}

// out[i] = a[i] + b[i]
kernel void add(device const float *a [[buffer(0)]],
                device const float *b [[buffer(1)]],
                device float *out     [[buffer(2)]],
                constant uint &count  [[buffer(3)]],
                uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    out[i] = a[i] + b[i];
}

// x[r, c] += b[c] for `rows` rows of `cols` values (row stride `stride`):
// a Linear's bias, added after its product. Grid: (cols, rows).
struct BiasParams { uint cols, rows, stride; };

template <typename L>
kernel void add_bias(device float *x                       [[buffer(0)]],
                     device const typename L::storage *b   [[buffer(1)]],
                     constant BiasParams &p                [[buffer(2)]],
                     uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    x[gid.y * p.stride + gid.x] += L::load(b, gid.x);
}

template [[host_name("add_bias_f32")]] kernel void add_bias<LoadF32>(
    device float *, device const float *, constant BiasParams &, uint2);
template [[host_name("add_bias_bf16")]] kernel void add_bias<LoadBF16>(
    device float *, device const ushort *, constant BiasParams &, uint2);
