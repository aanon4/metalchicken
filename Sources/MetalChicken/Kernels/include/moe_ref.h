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

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
