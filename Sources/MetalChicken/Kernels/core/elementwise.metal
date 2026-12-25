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
struct ScatterTarget {
    ulong dst;        // device float *, row 0 of the destination
    uint srcRow, rows;
};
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

// out[i] = silu(gate[i]) * up[i]
kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up   [[buffer(1)]],
                   device float *out        [[buffer(2)]],
                   constant uint &count     [[buffer(3)]],
                   uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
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
