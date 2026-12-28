#include "../include/recurrent.h"

// ---- Gated DeltaNet -----------------------------------------------------------------

// beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias)).
// Grid: (vHeads, tokens).
template <typename L>
kernel void deltanet_gates(device const float *a                   [[buffer(0)]],
                           device const float *b                   [[buffer(1)]],
                           device const typename L::storage *aLog  [[buffer(2)]],
                           device const typename L::storage *dtBias [[buffer(3)]],
                           device float *beta                      [[buffer(4)]],
                           device float *decay                     [[buffer(5)]],
                           constant DeltaParams &p                 [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, t = gid.y;
    if (h >= p.vHeads || t >= p.tokens) return;
    uint i = t * p.vHeads + h;
    beta[i] = sigmoid_f(b[i]);
    float g = -exp(L::load(aLog, h)) * softplus_f(a[i] + L::load(dtBias, h));
    decay[i] = exp(g);
}

template [[host_name("deltanet_gates_f32")]] kernel void deltanet_gates<LoadF32>(
    device const float *, device const float *, device const float *, device const float *, device float *,
    device float *, constant DeltaParams &, uint2);
template [[host_name("deltanet_gates_bf16")]] kernel void deltanet_gates<LoadBF16>(
    device const float *, device const float *, device const ushort *, device const ushort *, device float *,
    device float *, constant DeltaParams &, uint2);

// L2-normalises q (then scales it by kDim^-0.5) and k of each key head from
// the conv output. One simdgroup per (key head, token).
kernel void deltanet_qk_norm(device const float *conv     [[buffer(0)]],
                             device float *qn             [[buffer(1)]],
                             device float *kn             [[buffer(2)]],
                             constant DeltaParams &p      [[buffer(3)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tg.x, t = tg.y;
    if (h >= p.kHeads || t >= p.tokens) return;
    uint keyDim = p.kHeads * p.kDim;
    device const float *q = conv + t * p.convDim + h * p.kDim;
    device const float *k = q + keyDim;
    float sq = 0.0f, sk = 0.0f;
    for (uint i = lane; i < p.kDim; i += 32) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
    float iq = rsqrt(simd_sum(sq) + 1e-6f), ik = rsqrt(simd_sum(sk) + 1e-6f);
    float scale = rsqrt(float(p.kDim));
    device float *qo = qn + (t * p.kHeads + h) * p.kDim;
    device float *ko = kn + (t * p.kHeads + h) * p.kDim;
    for (uint i = lane; i < p.kDim; i += 32) { qo[i] = (q[i] * iq) * scale; ko[i] = k[i] * ik; }
}

// The gated delta rule, one token after another. State S[vHead] is
// [kDim, vDim], stored column by column ([vDim, kDim]); column j only ever mixes with itself, so one thread owns
// one column: it copies the column from stateIn to stateOut and updates it
// there:  S *= decay;  delta = (v - S^T k) * beta;  S += k delta^T;
// out = S^T q. Value head h reads key head h / (vHeads / kHeads).
// The states after tokens midTokens.x and .y (if < tokens) are also written to
// stateMid and stateMid2 (speculative decoding rolls back to them).
// Grid: (vDim, vHeads).
kernel void deltanet_recurrent(device const float *qn       [[buffer(0)]],
                               device const float *kn       [[buffer(1)]],
                               device const float *conv     [[buffer(2)]],
                               device const float *beta     [[buffer(3)]],
                               device const float *decay    [[buffer(4)]],
                               device const float *stateIn  [[buffer(5)]],
                               device float *stateOut       [[buffer(6)]],
                               device float *core           [[buffer(7)]],
                               constant DeltaParams &p      [[buffer(8)]],
                               device float *stateMid       [[buffer(9)]],
                               constant uint2 &midTokens    [[buffer(10)]],
                               device float *stateMid2      [[buffer(11)]],
                               uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, h = gid.y;
    if (j >= p.vDim || h >= p.vHeads) return;
    uint kh = h / (p.vHeads / p.kHeads);
    uint base = h * p.kDim * p.vDim;
    device float *S = stateOut + base + j * p.kDim;
    device const float *S0 = stateIn + base + j * p.kDim;
    for (uint i = 0; i < p.kDim; ++i) S[i] = S0[i];
    uint vOff = 2 * p.kHeads * p.kDim + h * p.vDim + j;
    for (uint t = 0; t < p.tokens; ++t) {
        device const float *k = kn + (t * p.kHeads + kh) * p.kDim;
        device const float *q = qn + (t * p.kHeads + kh) * p.kDim;
        float d = decay[t * p.vHeads + h];
        float mem = 0.0f;
        for (uint i = 0; i < p.kDim; ++i) {
            float s = S[i] * d;
            S[i] = s;
            mem += s * k[i];
        }
        float delta = (conv[t * p.convDim + vOff] - mem) * beta[t * p.vHeads + h];
        float o = 0.0f;
        for (uint i = 0; i < p.kDim; ++i) {
            float s = S[i] + k[i] * delta;
            S[i] = s;
            o += s * q[i];
        }
        core[(t * p.vHeads + h) * p.vDim + j] = o;
        if (any(t == midTokens)) {
            device float *mid = t == midTokens.x ? stateMid : stateMid2;
            for (uint i = 0; i < p.kDim; ++i) mid[base + j * p.kDim + i] = S[i];
        }
    }
}
