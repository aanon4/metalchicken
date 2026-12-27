#include "rows.h"

// Recurrent mixers: causal depthwise convolutions with state, Gated
// DeltaNet and Mamba2 (recurrent/). Activations are float32 [rows,
// features]; weights float32 or bfloat16. Every reduction has a fixed order.

// Causal depthwise convolutions (recurrent/conv.metal, recurrent/deltanet_fused.metal).
struct ConvParams {
    uint tokens;
    uint channels;
    uint taps;       // kernel size
    uint dilation;
    uint stateRows;   // (kernel - 1) * dilation previous inputs
    uint bias;        // 1: add bias[c] before the activation (Mamba2)
};

// Mamba2 (recurrent/mamba2.metal).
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

// Gated DeltaNet (recurrent/deltanet*.metal).
struct DeltaParams {
    uint tokens;
    uint kHeads;
    uint vHeads;
    uint kDim;       // per head
    uint vDim;       // per head
    uint convDim;    // row width of the conv output: q | k | v
};
