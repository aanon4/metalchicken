#include "load.h"

// Reference kernels for Qwen3-Next / Qwen4-style blocks: (1 + w) RMSNorms,
// gated hyper-connections, causal depthwise convolutions with state,
// Gated DeltaNet, indexed (sparse) grouped-query attention and the n-gram
// embedding gate. Activations are float32 [rows, features]; weights are
// float32 or bfloat16. Straightforward on purpose: these are the oracle
// for optimised kernels. Every reduction has a fixed order.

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

// Causal depthwise convolutions (hybrid/conv.metal, hybrid/deltanet_fused.metal).
struct ConvParams {
    uint tokens;
    uint channels;
    uint taps;       // kernel size
    uint dilation;
    uint stateRows;   // (kernel - 1) * dilation previous inputs
    uint bias;        // 1: add bias[c] before the activation (Mamba2)
};

// Mamba2 (hybrid/mamba2.metal).
struct Mamba2Params {
    uint tokens;
    uint heads;
    uint headDim;
    uint stateSize;
    uint groups;
    uint convDim;    // row width of the conv output: x | B | C
    uint innerDim;   // heads * headDim
    float dtMin, dtMax;
    float eps;       // gated norm
    uint normMode;   // 0: y silu(z) then RMS norm; 1: norm then silu(z); 2: y silu(z), no norm
};

// Gated DeltaNet (hybrid/deltanet.metal, hybrid/deltanet_fast.metal).
struct DeltaParams {
    uint tokens;
    uint kHeads;
    uint vHeads;
    uint kDim;       // per head
    uint vDim;       // per head
    uint convDim;    // row width of the conv output: q | k | v
};
