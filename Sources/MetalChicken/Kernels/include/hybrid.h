#include <metal_stdlib>
using namespace metal;

// Reference kernels for Qwen3-Next / Qwen4-style blocks: (1 + w) RMSNorms,
// gated hyper-connections, causal depthwise convolutions with state,
// Gated DeltaNet, indexed (sparse) grouped-query attention and the n-gram
// embedding gate. Activations are float32 [rows, features]; weights are
// float32 or bfloat16. Straightforward on purpose: these are the oracle
// for optimised kernels. Every reduction has a fixed order.

struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};
struct LoadBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu_f(float x) { return x * sigmoid_f(x); }
// torch.nn.functional.softplus (beta 1, threshold 20).
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

constant uint kRowThreads = 256;

// Sum over a threadgroup of kRowThreads threads, in a fixed order.
static inline float row_sum(float v, threadgroup float *partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kRowThreads / 32; ++s) total += partial[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

struct HyperParams { uint tokens, hidden, streams; };
