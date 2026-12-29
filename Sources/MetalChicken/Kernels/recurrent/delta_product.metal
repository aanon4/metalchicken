#include "../include/recurrent.h"

// ---- Gated DeltaProduct ----------------------------------------------------------
//
// DeltaNet with several updates of the state per token (Engine/
// DeltaProduct.swift). Token t's update s is virtual token t * updates + s of
// the ordinary recurrence (recurrent/deltanet*.metal), whose decay is 1 but
// for s = 0; the output is read at the last. These kernels lay the virtual
// tokens out and pick the outputs.

struct DeltaProductParams {
    uint tokens;
    uint updates;
    uint kHeads;
    uint vHeads;
    uint kDim;       // per head
    uint vDim;       // per head
    uint convDim;    // row width of the conv output: every v | every k | q
    uint outDim;     // row width of `values`: 2 key widths (unused) | v
};

// beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias)) for the
// token's first update, 1 for the others. b [tokens, updates * vHeads], a
// [tokens, vHeads] -> [virtual tokens, vHeads]. Grid: (updates * vHeads, tokens).
template <typename L>
kernel void delta_product_gates(device const float *a                    [[buffer(0)]],
                                device const float *b                    [[buffer(1)]],
                                device const typename L::storage *aLog   [[buffer(2)]],
                                device const typename L::storage *dtBias [[buffer(3)]],
                                device float *beta                       [[buffer(4)]],
                                device float *decay                      [[buffer(5)]],
                                constant DeltaProductParams &p           [[buffer(6)]],
                                uint2 gid [[thread_position_in_grid]])
{
    uint width = p.updates * p.vHeads;
    if (gid.x >= width || gid.y >= p.tokens) return;
    uint i = gid.y * width + gid.x, h = gid.x % p.vHeads;
    beta[i] = sigmoid_f(b[i]);
    decay[i] = gid.x < p.vHeads
        ? exp(-exp(L::load(aLog, h)) * softplus_f(a[gid.y * p.vHeads + h] + L::load(dtBias, h))) : 1.0f;
}

template [[host_name("delta_product_gates_f32")]] kernel void delta_product_gates<LoadF32>(
    device const float *, device const float *, device const float *, device const float *, device float *,
    device float *, constant DeltaProductParams &, uint2);
template [[host_name("delta_product_gates_bf16")]] kernel void delta_product_gates<LoadBF16>(
    device const float *, device const float *, device const ushort *, device const ushort *, device float *,
    device float *, constant DeltaProductParams &, uint2);

// The conv output as virtual tokens: q (the token's, L2-normalised, times
// kDim^-0.5) and k (L2-normalised) of a key head, and the values of its value
// heads. One simdgroup per (key head, virtual token).
kernel void delta_product_expand(device const float *conv     [[buffer(0)]],
                                 device float *qn             [[buffer(1)]],
                                 device float *kn             [[buffer(2)]],
                                 device float *values         [[buffer(3)]],
                                 constant DeltaProductParams &p [[buffer(4)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tg.x, i = tg.y, t = i / p.updates, s = i % p.updates;
    if (h >= p.kHeads || t >= p.tokens) return;
    uint keyDim = p.kHeads * p.kDim, valueDim = p.vHeads * p.vDim;
    device const float *row = conv + t * p.convDim;
    device const float *k = row + p.updates * valueDim + s * keyDim + h * p.kDim;
    device const float *q = row + p.updates * (valueDim + keyDim) + h * p.kDim;
    float sq = 0.0f, sk = 0.0f;
    for (uint j = lane; j < p.kDim; j += 32) { sq += q[j] * q[j]; sk += k[j] * k[j]; }
    float iq = rsqrt(simd_sum(sq) + 1e-6f), ik = rsqrt(simd_sum(sk) + 1e-6f);
    float scale = rsqrt(float(p.kDim));
    device float *qo = qn + (i * p.kHeads + h) * p.kDim;
    device float *ko = kn + (i * p.kHeads + h) * p.kDim;
    for (uint j = lane; j < p.kDim; j += 32) { qo[j] = (q[j] * iq) * scale; ko[j] = k[j] * ik; }
    uint n = p.vHeads / p.kHeads * p.vDim;   // this key head's share of v
    device const float *v = row + s * valueDim + h * n;
    device float *vo = values + i * p.outDim + 2 * keyDim + h * n;
    for (uint j = lane; j < n; j += 32) vo[j] = v[j];
}

// Each token's output: the recurrence's at its last update. Grid: (valueDim, tokens).
kernel void delta_product_read(device const float *core      [[buffer(0)]],
                               device float *out             [[buffer(1)]],
                               constant DeltaProductParams &p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]])
{
    uint valueDim = p.vHeads * p.vDim;
    if (gid.x >= valueDim || gid.y >= p.tokens) return;
    out[gid.y * valueDim + gid.x] = core[((gid.y + 1) * p.updates - 1) * valueDim + gid.x];
}
