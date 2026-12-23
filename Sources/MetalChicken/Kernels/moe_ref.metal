#include <metal_stdlib>
using namespace metal;

// Reference MoE: router selection and routed-expert SwiGLU, all on the GPU
// (no CPU round trip between routing and experts).
//
// Determinism rules (CLAUDE.md): top-k breaks ties toward the lowest index;
// selected experts are emitted sorted by expert index; the routed sum runs
// in that order. Replicated routers on every node therefore agree exactly.

// Expert weight loaders: element i (row-major index into [out, in]) of a
// matrix stored as `p`, with per-group scales `s` where the format has them.
struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
    static float load(device const float *p, device const ushort *, uint i, uint) { return p[i]; }
};
struct LoadBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
    static float load(device const ushort *p, device const ushort *, uint i, uint) { return load(p, i); }
};
// Packed int4 (compressed-tensors pack-quantized): 8 values per 32-bit word,
// value k at bits 4k, stored q+8; one BF16 scale per `group` inputs. With
// in % 8 == 0 and in % group == 0 the flat index addresses both directly.
// w = q * scale is exact in fp32 (bf16 mantissa x 4-bit integer).
struct LoadInt4 {
    typedef uint storage;
    static float load(device const uint *p, device const ushort *s, uint i, uint group) {
        int q = int((p[i >> 3] >> ((i & 7u) * 4u)) & 0xFu) - 8;
        return float(q) * as_type<float>(uint(s[i / group]) << 16);
    }
};

constant uint kMaxTopK = 16;
constant uint kMaxGroups = 64;

// ---- router selection -------------------------------------------------------

struct RouterParams {
    uint tokens;
    uint experts;
    uint topK;
    uint groups;
    uint topKGroups;
    uint hasBias;
    uint normalize;
    float scaling;
    uint softmax;    // 1: softmax over all experts (Qwen), 0: sigmoid (DeepSeek)
};

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// One thread per token. Sigmoid scores; selection uses score + bias; groups
// are ranked by the sum of their top-2 biased scores (transformers'
// DeepseekV3TopkRouter); weights use the unbiased scores.
template <typename L>
kernel void router_select(device const float *logits              [[buffer(0)]],
                          device const typename L::storage *bias  [[buffer(1)]],
                          device int *outIndices                  [[buffer(2)]],
                          device float *outWeights                [[buffer(3)]],
                          constant RouterParams &p                [[buffer(4)]],
                          uint t [[thread_position_in_grid]])
{
    if (t >= p.tokens) return;
    device const float *lg = logits + t * p.experts;
    uint perGroup = p.experts / p.groups;

    if (p.softmax) {
        // Softmax probabilities; selection by logit (same order), lowest
        // index on ties; weights renormalised over the chosen experts.
        float m = -INFINITY;
        for (uint e = 0; e < p.experts; ++e) m = max(m, lg[e]);
        float total = 0.0f;
        for (uint e = 0; e < p.experts; ++e) total += exp(lg[e] - m);
        uint chosen[kMaxTopK];
        for (uint k = 0; k < p.topK; ++k) {
            int best = -1;
            for (uint e = 0; e < p.experts; ++e) {
                bool taken = false;
                for (uint j = 0; j < k; ++j) taken |= (chosen[j] == e);
                if (!taken && (best < 0 || lg[e] > lg[best])) best = int(e);
            }
            chosen[k] = uint(best);
        }
        for (uint i = 1; i < p.topK; ++i) {
            uint v = chosen[i];
            int j = int(i) - 1;
            while (j >= 0 && chosen[j] > v) { chosen[j + 1] = chosen[j]; --j; }
            chosen[j + 1] = v;
        }
        float w[kMaxTopK];
        float sum = 0.0f;
        for (uint k = 0; k < p.topK; ++k) { w[k] = exp(lg[chosen[k]] - m) / total; sum += w[k]; }
        float denom = p.normalize ? sum : 1.0f;
        for (uint k = 0; k < p.topK; ++k) {
            outIndices[t * p.topK + k] = int(chosen[k]);
            outWeights[t * p.topK + k] = (w[k] / denom) * p.scaling;
        }
        return;
    }

    // Group mask: pick topKGroups groups by top-2 sum, lowest index on ties.
    ulong groupMask = 0;
    if (p.topKGroups >= p.groups) {
        groupMask = (p.groups >= 64) ? ~0ul : ((1ul << p.groups) - 1);
    } else {
        for (uint pick = 0; pick < p.topKGroups; ++pick) {
            int best = -1;
            float bestScore = -INFINITY;
            for (uint g = 0; g < p.groups; ++g) {
                if (groupMask & (1ul << g)) continue;
                float m1 = -INFINITY, m2 = -INFINITY;
                for (uint e = g * perGroup; e < (g + 1) * perGroup; ++e) {
                    float c = sigmoid_f(lg[e]) + (p.hasBias ? L::load(bias, e) : 0.0f);
                    if (c > m1) { m2 = m1; m1 = c; } else if (c > m2) { m2 = c; }
                }
                float s = (perGroup >= 2) ? m1 + m2 : m1;
                if (best < 0 || s > bestScore) { best = int(g); bestScore = s; }
            }
            groupMask |= (1ul << uint(best));
        }
    }

    // Top-k experts within the chosen groups, lowest index on ties.
    uint chosen[kMaxTopK];
    for (uint k = 0; k < p.topK; ++k) {
        int best = -1;
        float bestScore = -INFINITY;
        for (uint e = 0; e < p.experts; ++e) {
            if (!(groupMask & (1ul << (e / perGroup)))) continue;
            bool taken = false;
            for (uint j = 0; j < k; ++j) taken |= (chosen[j] == e);
            if (taken) continue;
            float c = sigmoid_f(lg[e]) + (p.hasBias ? L::load(bias, e) : 0.0f);
            if (best < 0 || c > bestScore) { best = int(e); bestScore = c; }
        }
        chosen[k] = uint(best);
    }

    // Emit sorted by expert index (insertion sort, k is small).
    for (uint i = 1; i < p.topK; ++i) {
        uint v = chosen[i];
        int j = int(i) - 1;
        while (j >= 0 && chosen[j] > v) { chosen[j + 1] = chosen[j]; --j; }
        chosen[j + 1] = v;
    }
    float w[kMaxTopK];
    float sum = 0.0f;
    for (uint k = 0; k < p.topK; ++k) { w[k] = sigmoid_f(lg[chosen[k]]); sum += w[k]; }
    float denom = p.normalize ? (sum + 1e-20f) : 1.0f;
    for (uint k = 0; k < p.topK; ++k) {
        outIndices[t * p.topK + k] = int(chosen[k]);
        outWeights[t * p.topK + k] = (w[k] / denom) * p.scaling;
    }
}

template [[host_name("router_select_f32")]] kernel void router_select<LoadF32>(
    device const float *, device const float *, device int *, device float *, constant RouterParams &, uint);
template [[host_name("router_select_bf16")]] kernel void router_select<LoadBF16>(
    device const float *, device const ushort *, device int *, device float *, constant RouterParams &, uint);

// ---- routed experts ---------------------------------------------------------

// Per expert: GPU addresses of its gate [inter, hidden], up [inter, hidden]
// and down [hidden, inter] weights.
template <typename T>
struct ExpertPtrs {
    device const T *gate;
    device const ushort *gateScale;   // null unless the format has scales
    device const T *up;
    device const ushort *upScale;
    device const T *down;
    device const ushort *downScale;
};

struct ExpertParams {
    uint tokens;
    uint topK;
    uint hidden;
    uint inter;
    uint group;   // int4 scale group size (0 for float formats)
};

// h[t, k, i] = silu(x[t] . gate_e[i]) * (x[t] . up_e[i]), e = indices[t, k].
// Grid: (inter, topK, tokens).
template <typename L>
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
        g = fma(xt[j], L::load(e.gate, e.gateScale, i * p.hidden + j, p.group), g);
        u = fma(xt[j], L::load(e.up, e.upScale, i * p.hidden + j, p.group), u);
    }
    h[(t * p.topK + k) * p.inter + i] = (g / (1.0f + exp(-g))) * u;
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
    y[(t * p.topK + k) * p.hidden + o] = acc;
}

#define INSTANTIATE_EXPERTS(SUFFIX, L, T)                                                        \
template [[host_name("moe_gate_up_" SUFFIX)]] kernel void moe_gate_up<L>(                        \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3);                                                             \
template [[host_name("moe_down_" SUFFIX)]] kernel void moe_down<L>(                              \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3);

INSTANTIATE_EXPERTS("f32", LoadF32, float)
INSTANTIATE_EXPERTS("bf16", LoadBF16, ushort)
INSTANTIATE_EXPERTS("int4", LoadInt4, uint)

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
