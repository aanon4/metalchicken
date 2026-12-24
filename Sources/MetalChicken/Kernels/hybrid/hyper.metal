#include "../include/hybrid.h"

// ---- hyper-connections -------------------------------------------------------------


// streams[t, s*h + j] = x[t, j]. Grid: (streams * hidden, tokens).
kernel void hc_expand(device const float *x     [[buffer(0)]],
                      device float *streams     [[buffer(1)]],
                      constant HyperParams &p   [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (i >= p.streams * p.hidden || t >= p.tokens) return;
    streams[t * p.streams * p.hidden + i] = x[t * p.hidden + i % p.hidden];
}

// mixed[t, j] = mean over s of sigmoid(up[t, s*h + j]) * xn[t, s*h + j].
// Grid: (hidden, tokens).
kernel void hc_mix(device const float *xn       [[buffer(0)]],
                   device const float *up       [[buffer(1)]],
                   device float *mixed          [[buffer(2)]],
                   constant HyperParams &p      [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.hidden || t >= p.tokens) return;
    uint w = p.streams * p.hidden;
    float acc = 0.0f;
    for (uint s = 0; s < p.streams; ++s) acc += sigmoid_f(up[t * w + s * p.hidden + j]) * xn[t * w + s * p.hidden + j];
    mixed[t * p.hidden + j] = acc / float(p.streams);
}

// streams[t, s*h + j] += y[t, j] * 2 * sigmoid(inject[t, s] / streams).
// Grid: (streams * hidden, tokens).
kernel void hc_write(device float *streams       [[buffer(0)]],
                     device const float *y       [[buffer(1)]],
                     device const float *inject  [[buffer(2)]],
                     constant HyperParams &p     [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = gid.y;
    if (i >= p.streams * p.hidden || t >= p.tokens) return;
    uint s = i / p.hidden, j = i % p.hidden;
    float wgt = 2.0f * sigmoid_f(inject[t * p.streams + s] / float(p.streams));
    streams[t * p.streams * p.hidden + i] += y[t * p.hidden + j] * wgt;
}
