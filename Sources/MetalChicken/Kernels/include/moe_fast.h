#include "load8.h"
#include "moe.h"

// Decode-oriented routed-expert kernels (one simdgroup per output row).
// Same buffers and results layout as moe/experts_ref.metal's moe_gate_up / moe_down,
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
// int4, the scale group is a power of two >= 8 (a word never spans groups;
// the scale index is a shift).

// dot8(p, s, e, x, groupShift): sum over j < 8 of w[e + j] * x[j], where e is
// a multiple of 8 (row-major element index into the matrix); int4 scale
// groups are 2^groupShift inputs.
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
    // One packed word: value j at bits 4j, stored q + 8; one scale per
    // 2^groupShift inputs (a runtime division here cost ~20% on M1 Pro).
    static float dot8(device const uint *p, device const ushort *s, uint e, thread const float *x, uint groupShift) {
        uint w = p[e >> 3];
        float a = 0.0f;
        for (uint j = 0; j < 8; ++j) a = fma(int4_value(w, j), x[j], a);
        return a * bf16(s[e >> groupShift]);
    }
};

// FP4: the same with twice-values and half the scale (exact, as Load8FP4).
struct Dot8FP4 {
    typedef uint storage;
    static float dot8(device const uint *p, device const ushort *s, uint e, thread const float *x, uint groupShift) {
        uint w = p[e >> 3];
        float a = 0.0f;
        for (uint j = 0; j < 8; ++j) a = fma(fp4_value2(w, j), x[j], a);
        return a * (0.5f * bf16(s[e >> groupShift]));
    }
};

static inline void load8(device const float *v, thread float *x) {
    for (uint j = 0; j < 8; ++j) x[j] = v[j];
}

constant uint kRowsPerGroup = 4;   // simdgroups (rows) per threadgroup
