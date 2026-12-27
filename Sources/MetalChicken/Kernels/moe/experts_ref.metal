#include "../include/moe_ref.h"

// ---- routed experts ---------------------------------------------------------

// h[t, k, i] = silu(x[t] . gate_e[i]) * (x[t] . up_e[i]), e = indices[t, k]
// (or the activation and biases ExpertParams / ExpertPtrs name: expert_glu).
// Gated false (moe_up_*, ungated relu2 experts): only the up product, then
// expert_glu(u, u): the bits of the gated kernel run with gate = up.
// Grid: (inter, topK, tokens).
template <typename L, bool Gated>
kernel void moe_gate_up(device const float *x                                  [[buffer(0)]],
                        device const ExpertPtrs<typename L::storage> *experts  [[buffer(1)]],
                        device const int *indices                              [[buffer(2)]],
                        device float *h                                        [[buffer(3)]],
                        constant ExpertParams &p                               [[buffer(4)]],
                        uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x, k = gid.y, t = gid.z;
    if (i >= p.inter || k >= p.topK || t >= p.tokens) return;
    ExpertPtrs<typename L::storage> e = experts[indices[t * p.topK + k]];
    if (e.gate == nullptr) { h[(t * p.topK + k) * p.inter + i] = 0.0f; return; }   // expert not owned
    device const float *xt = x + t * p.hidden;
    float g = 0.0f, u = 0.0f;
    for (uint j = 0; j < p.hidden; ++j) {
        if (Gated) g = fma(xt[j], L::load(e.gate, e.gateScale, i * p.hidden + j, p.group), g);
        u = fma(xt[j], L::load(e.up, e.upScale, i * p.hidden + j, p.group), u);
    }
    h[(t * p.topK + k) * p.inter + i] = expert_glu(e, i, Gated ? g : u, u, p);
}

// y[t, k, o] = h[t, k, :] . down_e[o, :]. Grid: (hidden, topK, tokens).
template <typename L>
kernel void moe_down(device const float *h                                    [[buffer(0)]],
                     device const ExpertPtrs<typename L::storage> *experts    [[buffer(1)]],
                     device const int *indices                                [[buffer(2)]],
                     device float *y                                          [[buffer(3)]],
                     constant ExpertParams &p                                 [[buffer(4)]],
                     uint3 gid [[thread_position_in_grid]])
{
    uint o = gid.x, k = gid.y, t = gid.z;
    if (o >= p.hidden || k >= p.topK || t >= p.tokens) return;
    ExpertPtrs<typename L::storage> e = experts[indices[t * p.topK + k]];
    if (e.down == nullptr) { y[(t * p.topK + k) * p.hidden + o] = 0.0f; return; }   // expert not owned
    device const float *ht = h + (t * p.topK + k) * p.inter;
    float acc = 0.0f;
    for (uint i = 0; i < p.inter; ++i) acc = fma(ht[i], L::load(e.down, e.downScale, o * p.inter + i, p.group), acc);
    y[(t * p.topK + k) * p.hidden + o] = expert_down(e, o, acc);
}

#define INSTANTIATE_EXPERTS(SUFFIX, L, T)                                                        \
template [[host_name("moe_gate_up_" SUFFIX)]] kernel void moe_gate_up<L, true>(                  \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3);                                                             \
template [[host_name("moe_up_" SUFFIX)]] kernel void moe_gate_up<L, false>(                      \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3);                                                             \
template [[host_name("moe_down_" SUFFIX)]] kernel void moe_down<L>(                              \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3);

INSTANTIATE_EXPERTS("f32", LoadF32, float)
INSTANTIATE_EXPERTS("bf16", LoadBF16, ushort)
INSTANTIATE_EXPERTS("int4", LoadInt4, uint)
INSTANTIATE_EXPERTS("fp4", LoadFP4, uint)

// out[t, o] = (sum over k, in expert-index order, of w[t, k] * y[t, k, o]) + shared[t, o],
// the shared term scaled by sigmoid(sharedGate[t]) when gated.
// shared.x: has shared experts; shared.y: gated. Grid: (hidden, tokens).
kernel void moe_combine(device const float *y          [[buffer(0)]],
                        device const float *weights    [[buffer(1)]],
                        device const float *shared     [[buffer(2)]],
                        device float *out              [[buffer(3)]],
                        constant ExpertParams &p       [[buffer(4)]],
                        constant uint2 &sharedMode     [[buffer(5)]],
                        device const float *sharedGate [[buffer(6)]],
                        uint2 gid [[thread_position_in_grid]])
{
    uint o = gid.x, t = gid.y;
    if (o >= p.hidden || t >= p.tokens) return;
    float acc = 0.0f;
    for (uint k = 0; k < p.topK; ++k) acc += weights[t * p.topK + k] * y[(t * p.topK + k) * p.hidden + o];
    if (sharedMode.x) {
        float s = shared[t * p.hidden + o];
        acc += sharedMode.y ? sigmoid_f(sharedGate[t]) * s : s;
    }
    out[t * p.hidden + o] = acc;
}
