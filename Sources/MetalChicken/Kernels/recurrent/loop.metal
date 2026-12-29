#include "../include/common.h"

// Looped layers (Engine/Loop.swift): after a pass with output x,
//   state += scale[c] * sigmoid(gate) * (x - state);  x = state.
// Grid: (hidden, rows).
kernel void loop_update(device float *state        [[buffer(0)]],
                        device float *x            [[buffer(1)]],
                        device const float *gate   [[buffer(2)]],
                        device const float *scale  [[buffer(3)]],
                        constant uint &hidden      [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= hidden) return;
    uint i = gid.y * hidden + gid.x;
    float s = state[i];
    s += scale[gid.x] * sigmoid_f(gate[i]) * (x[i] - s);
    state[i] = s;
    x[i] = s;
}
