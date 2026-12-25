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
