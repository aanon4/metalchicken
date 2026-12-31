#include "load.h"

// Straightforward reference kernels: activations are float32, weights are
// float32 or bfloat16 (read as raw bits), accumulation is float32. They are
// the correctness baseline that optimised TensorOps kernels are checked
// against, so clarity beats speed here.

// A target of scatter_rows (core/elementwise.metal).
struct ScatterTarget {
    ulong dst;        // device float *, row 0 of the destination
    uint srcRow, rows;
};

// ---- linear -----------------------------------------------------------------

struct LinearParams {
    uint rows;
    uint inDim;
    uint outDim;
    uint inStride;   // elements between rows of x
    uint outStride;  // elements between rows of y
    uint wStride;    // elements between rows of w (> inDim for a column view)
    uint groupShift; // int4 weights: log2 of the scale group (float: unused)
    uint activation; // linear_swiglu_fast: glu_act's selector (0 SiLU)
};
