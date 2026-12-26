#include "../include/hybrid.h"

// ---- Mamba2 (SSD) reference kernels ----------------------------------------------------
//
// Small per-head parameters come in one float buffer `hp`: A_log [heads] |
// dt_bias [heads] | D [heads]. The conv output rows are x [innerDim] |
// B [groups, stateSize] | C [groups, stateSize]; head h belongs to group
// h / (heads / groups). The state is [heads, headDim, stateSize].

// dt = clamp(softplus(dt + dt_bias), dtMin, dtMax), decay = exp(-exp(A_log) * dt).
// Grid: (heads, tokens).
kernel void mamba2_gates(device const float *dtRaw    [[buffer(0)]],
                         device const float *hp       [[buffer(1)]],
                         device float *dt             [[buffer(2)]],
                         device float *decay          [[buffer(3)]],
                         constant Mamba2Params &p     [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, t = gid.y;
    if (h >= p.heads || t >= p.tokens) return;
    uint i = t * p.heads + h;
    float d = clamp(softplus_f(dtRaw[i] + hp[p.heads + h]), p.dtMin, p.dtMax);
    dt[i] = d;
    decay[i] = exp(d * -exp(hp[h]));
}

// The recurrence, one thread per (state row, head), tokens in order:
// S[n] = decay S[n] + dt x B[n]; y = sum_n S[n] C[n] (n in order) + D x.
// The state goes from stateIn to stateOut (may be the same buffer); if
// midToken < tokens, the state after token midToken is also written to
// stateMid (speculative decoding rolls back to it). Grid: (headDim, heads).
kernel void mamba2_scan(device const float *conv      [[buffer(0)]],
                        device const float *dt        [[buffer(1)]],
                        device const float *decay     [[buffer(2)]],
                        device const float *hp        [[buffer(3)]],
                        device const float *stateIn   [[buffer(4)]],
                        device float *stateOut        [[buffer(5)]],
                        device float *y               [[buffer(6)]],
                        constant Mamba2Params &p      [[buffer(7)]],
                        device float *stateMid        [[buffer(8)]],
                        constant uint &midToken       [[buffer(9)]],
                        uint2 gid [[thread_position_in_grid]])
{
    uint r = gid.x, h = gid.y;
    if (r >= p.headDim || h >= p.heads) return;
    uint g = h / (p.heads / p.groups), N = p.stateSize;
    device float *S = stateOut + (h * p.headDim + r) * N;
    device const float *S0 = stateIn + (h * p.headDim + r) * N;
    for (uint n = 0; n < N; ++n) S[n] = S0[n];
    float Dh = hp[2 * p.heads + h];
    for (uint t = 0; t < p.tokens; ++t) {
        device const float *row = conv + t * p.convDim;
        float x = row[h * p.headDim + r];
        float a = decay[t * p.heads + h], dx = dt[t * p.heads + h] * x;
        device const float *B = row + p.innerDim + g * N;
        device const float *C = row + p.innerDim + p.groups * N + g * N;
        float acc = 0.0f;
        for (uint n = 0; n < N; ++n) {
            float s = S[n] * a + dx * B[n];
            S[n] = s;
            acc += s * C[n];
        }
        y[t * p.innerDim + h * p.headDim + r] = acc + Dh * x;
        if (t == midToken) {
            device float *M = stateMid + (h * p.headDim + r) * N;
            for (uint n = 0; n < N; ++n) M[n] = S[n];
        }
    }
}

// out = w * rmsnorm_g(y * silu(z)) over groups of innerDim / groups
// features (gate before the norm). One threadgroup of kRowThreads per
// (group, token).
template <typename L>
kernel void mamba2_gated_norm(device const float *y            [[buffer(0)]],
                              device const float *z            [[buffer(1)]],
                              device const typename L::storage *w [[buffer(2)]],
                              device float *out                [[buffer(3)]],
                              constant Mamba2Params &p         [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[kRowThreads / 32];
    uint g = tg.x, t = tg.y;
    uint gs = p.innerDim / p.groups, base = t * p.innerDim + g * gs;
    float ss = 0.0f;
    for (uint i = tid; i < gs; i += kRowThreads) {
        float v = y[base + i] * silu_f(z[base + i]);
        ss += v * v;
    }
    float r = rsqrt(row_sum(ss, partial, lane, sg) / float(gs) + p.eps);
    for (uint i = tid; i < gs; i += kRowThreads) {
        float v = y[base + i] * silu_f(z[base + i]);
        out[base + i] = L::load(w, g * gs + i) * (v * r);
    }
}

template [[host_name("mamba2_gated_norm_f32")]] kernel void mamba2_gated_norm<LoadF32>(
    device const float *, device const float *, device const float *, device float *, constant Mamba2Params &,
    uint2, uint, uint, uint);
template [[host_name("mamba2_gated_norm_bf16")]] kernel void mamba2_gated_norm<LoadBF16>(
    device const float *, device const float *, device const ushort *, device float *, constant Mamba2Params &,
    uint2, uint, uint, uint);
