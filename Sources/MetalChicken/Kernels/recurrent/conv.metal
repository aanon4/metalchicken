#include "../include/recurrent.h"

// ---- causal depthwise convolution with state -----------------------------------------

// out[t, c] = silu(sum_j w[c, j] * in(t - (kernel - 1 - j) * dilation, c)),
// where in(r) is x[r] for r >= 0 and the saved state row stateRows + r
// before that; plus bias[c] when p.bias (Mamba2). Grid: (channels, tokens).
template <typename L>
kernel void causal_conv_silu(device const float *x               [[buffer(0)]],
                             device const float *state           [[buffer(1)]],
                             device const typename L::storage *w [[buffer(2)]],
                             device float *out                   [[buffer(3)]],
                             constant ConvParams &p              [[buffer(4)]],
                             device const float *bias            [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, t = gid.y;
    if (c >= p.channels || t >= p.tokens) return;
    float acc = 0.0f;
    for (uint j = 0; j < p.taps; ++j) {
        int r = int(t) - int((p.taps - 1 - j) * p.dilation);
        float v = r >= 0 ? x[uint(r) * p.channels + c] : state[uint(int(p.stateRows) + r) * p.channels + c];
        acc += L::load(w, c * p.taps + j) * v;
    }
    if (p.bias) acc += bias[c];
    out[t * p.channels + c] = silu_f(acc);
}

template [[host_name("causal_conv_silu_f32")]] kernel void causal_conv_silu<LoadF32>(
    device const float *, device const float *, device const float *, device float *, constant ConvParams &,
    device const float *, uint2);
template [[host_name("causal_conv_silu_bf16")]] kernel void causal_conv_silu<LoadBF16>(
    device const float *, device const float *, device const ushort *, device float *, constant ConvParams &,
    device const float *, uint2);

// stateOut = the last stateRows rows of [stateIn; x]. Grid: (channels, stateRows).
template <typename T>
kernel void conv_state_update(device const T *x           [[buffer(0)]],
                              device const float *stateIn [[buffer(1)]],
                              device float *stateOut      [[buffer(2)]],
                              constant ConvParams &p      [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, s = gid.y;
    if (c >= p.channels || s >= p.stateRows) return;
    uint r = p.tokens + s;   // row in [stateIn; x]
    stateOut[s * p.channels + c] = r < p.stateRows ? stateIn[r * p.channels + c] : float(x[(r - p.stateRows) * p.channels + c]);
}
template [[host_name("conv_state_update")]] kernel void conv_state_update<float>(
    device const float *, device const float *, device float *, constant ConvParams &, uint2);
template [[host_name("conv_state_update_half")]] kernel void conv_state_update<half>(
    device const half *, device const float *, device float *, constant ConvParams &, uint2);
