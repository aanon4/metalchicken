#include <metal_stdlib>
using namespace metal;

// Decode-oriented routed-expert kernels (one simdgroup per output row).
// Same buffers and results layout as moe_ref.metal's moe_gate_up / moe_down,
// which remain the reference these are tested against.
//
// Each simdgroup computes one output row: lane l handles input words
// l, l + 32, ... (8 inputs per word, so a simdgroup reads 32 consecutive
// words per iteration: contiguous memory), keeps a partial sum, and the
// partials are combined with simd_sum. The order is fixed, so results are
// deterministic and identical on every node, though not bit-identical to the
// reference kernels (different summation order).
//
// Requirements (checked on the host): row lengths are multiples of 8; for
// int4, the scale group is a multiple of 8 (a word never spans groups).

struct ExpertParams {
    uint tokens;
    uint topK;
    uint hidden;
    uint inter;
    uint group;
};

template <typename T>
struct ExpertPtrs {
    device const T *gate;
    device const ushort *gateScale;
    device const T *up;
    device const ushort *upScale;
    device const T *down;
    device const ushort *downScale;
};

static inline float bf16(ushort v) { return as_type<float>(uint(v) << 16); }

// dot8(p, s, e, x, group): sum over j < 8 of w[e + j] * x[j], where e is a
// multiple of 8 (row-major element index into the matrix).
struct Dot8F32 {
    typedef float storage;
    static float dot8(device const float *p, device const ushort *, uint e, thread const float *x, uint) {
        float a = 0.0f;
        for (uint j = 0; j < 8; ++j) a = fma(p[e + j], x[j], a);
        return a;
    }
};
struct Dot8BF16 {
    typedef ushort storage;
    // Tensors are 4-byte aligned and e is a multiple of 8: read 4 uints.
    static float dot8(device const ushort *p, device const ushort *, uint e, thread const float *x, uint) {
        device const uint *u = (device const uint *)(p + e);
        float a = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            a = fma(as_type<float>(v << 16), x[2 * j], a);
            a = fma(as_type<float>(v & 0xffff0000u), x[2 * j + 1], a);
        }
        return a;
    }
};
struct Dot8Int4 {
    typedef uint storage;
    // One packed word: value j at bits 4j, stored q + 8; one scale per group.
    static float dot8(device const uint *p, device const ushort *s, uint e, thread const float *x, uint group) {
        uint w = p[e >> 3];
        float a = 0.0f;
        for (uint j = 0; j < 8; ++j) a = fma(float(int((w >> (4 * j)) & 0xFu) - 8), x[j], a);
        return a * bf16(s[e / group]);
    }
};

static inline void load8(device const float *v, thread float *x) {
    for (uint j = 0; j < 8; ++j) x[j] = v[j];
}

constant uint kRowsPerGroup = 4;   // simdgroups (rows) per threadgroup

// h[t, k, i] = silu(x[t] . gate_e[i]) * (x[t] . up_e[i]).
// Threadgroups: (ceil(inter / kRowsPerGroup), topK, tokens) x (32 * kRowsPerGroup).
template <typename L>
kernel void moe_gate_up_fast(device const float *x                                  [[buffer(0)]],
                             device const ExpertPtrs<typename L::storage> *experts  [[buffer(1)]],
                             device const int *indices                              [[buffer(2)]],
                             device float *h                                        [[buffer(3)]],
                             constant ExpertParams &p                               [[buffer(4)]],
                             uint3 tg   [[threadgroup_position_in_grid]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint lane  [[thread_index_in_simdgroup]])
{
    uint i = tg.x * kRowsPerGroup + sg, k = tg.y, t = tg.z;
    if (i >= p.inter) return;   // uniform per simdgroup
    uint slot = t * p.topK + k;
    ExpertPtrs<typename L::storage> e = experts[indices[slot]];
    if (e.gate == nullptr) { if (lane == 0) h[slot * p.inter + i] = 0.0f; return; }   // not owned
    device const float *xt = x + t * p.hidden;
    uint words = p.hidden / 8, row = i * p.hidden;
    float g = 0.0f, u = 0.0f;
    float xv[8];
    for (uint w = lane; w < words; w += 32) {
        load8(xt + 8 * w, xv);
        g += L::dot8(e.gate, e.gateScale, row + 8 * w, xv, p.group);
        u += L::dot8(e.up, e.upScale, row + 8 * w, xv, p.group);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0) h[slot * p.inter + i] = (g / (1.0f + exp(-g))) * u;
}

// y[t, k, o] = h[t, k, :] . down_e[o, :].
// Threadgroups: (ceil(hidden / kRowsPerGroup), topK, tokens) x (32 * kRowsPerGroup).
template <typename L>
kernel void moe_down_fast(device const float *h                                    [[buffer(0)]],
                          device const ExpertPtrs<typename L::storage> *experts    [[buffer(1)]],
                          device const int *indices                                [[buffer(2)]],
                          device float *y                                          [[buffer(3)]],
                          constant ExpertParams &p                                 [[buffer(4)]],
                          uint3 tg   [[threadgroup_position_in_grid]],
                          uint sg    [[simdgroup_index_in_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    uint o = tg.x * kRowsPerGroup + sg, k = tg.y, t = tg.z;
    if (o >= p.hidden) return;
    uint slot = t * p.topK + k;
    ExpertPtrs<typename L::storage> e = experts[indices[slot]];
    if (e.down == nullptr) { if (lane == 0) y[slot * p.hidden + o] = 0.0f; return; }
    device const float *ht = h + slot * p.inter;
    uint words = p.inter / 8, row = o * p.inter;
    float a = 0.0f;
    float hv[8];
    for (uint w = lane; w < words; w += 32) {
        load8(ht + 8 * w, hv);
        a += L::dot8(e.down, e.downScale, row + 8 * w, hv, p.group);
    }
    a = simd_sum(a);
    if (lane == 0) y[slot * p.hidden + o] = a;
}

#define INSTANTIATE_FAST(SUFFIX, L, T)                                                           \
template [[host_name("moe_gate_up_fast_" SUFFIX)]] kernel void moe_gate_up_fast<L>(              \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3, uint, uint);                                                 \
template [[host_name("moe_down_fast_" SUFFIX)]] kernel void moe_down_fast<L>(                    \
    device const float *, device const ExpertPtrs<T> *, device const int *, device float *,      \
    constant ExpertParams &, uint3, uint, uint);

INSTANTIATE_FAST("f32", Dot8F32, float)
INSTANTIATE_FAST("bf16", Dot8BF16, ushort)
INSTANTIATE_FAST("int4", Dot8Int4, uint)
