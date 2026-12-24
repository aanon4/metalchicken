#include <metal_stdlib>
using namespace metal;

// Straightforward reference kernels: activations are float32, weights are
// float32 or bfloat16 (read as raw bits), accumulation is float32. They are
// the correctness baseline that optimised TensorOps kernels are checked
// against, so clarity beats speed here.

// ---- weight element loaders -------------------------------------------------

struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};

struct LoadBF16 {
    typedef ushort storage;
    // bfloat16 is the top half of a float32: exact conversion by shifting.
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

// ---- linear -----------------------------------------------------------------

struct LinearParams {
    uint rows;
    uint inDim;
    uint outDim;
    uint inStride;   // elements between rows of x
    uint outStride;  // elements between rows of y
    uint wStride;    // elements between rows of w (> inDim for a column view)
};
