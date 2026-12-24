#include "../include/hybrid.h"

// ---- n-gram embedding gate ------------------------------------------------------------

// gate[t, s] = key[t, s, :] . query[t, s, :] / sqrt(h), then signed sqrt;
// gv[t, s*h + j] = sigmoid(gate) * value[t, j]. One simdgroup per (stream, token).
kernel void ple_gate(device const float *key     [[buffer(0)]],
                     device const float *query   [[buffer(1)]],
                     device const float *value   [[buffer(2)]],
                     device float *gv            [[buffer(3)]],
                     constant HyperParams &p     [[buffer(4)]],
                     uint2 tg  [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]])
{
    uint s = tg.x, t = tg.y;
    if (s >= p.streams || t >= p.tokens) return;
    uint off = t * p.streams * p.hidden + s * p.hidden;
    float d = 0.0f;
    for (uint j = lane; j < p.hidden; j += 32) d += key[off + j] * query[off + j];
    float g = simd_sum(d) / sqrt(float(p.hidden));
    g = sqrt(max(abs(g), 1e-6f)) * sign(g);
    float sg = sigmoid_f(g);
    for (uint j = lane; j < p.hidden; j += 32) gv[off + j] = sg * value[t * p.hidden + j];
}
