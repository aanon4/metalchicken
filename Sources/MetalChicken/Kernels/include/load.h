#include "common.h"

// Element loaders, the template parameter of kernels over weight formats:
// load(p, i) is element i (row-major index) of a tensor stored as `p`, as
// float32, load4(p, i) elements 4 i to 4 i + 3 (float formats). The scaled overload load(p, s, i, group) takes per-group scales
// `s` (one per `group` elements), so the routed-expert reference kernels
// take every expert format; float formats ignore the scales.
struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
    static float load(device const float *p, device const ushort *, uint i, uint) { return p[i]; }
    static float4 load4(device const float *p, uint i) { return ((device const float4 *)p)[i]; }
};
struct LoadBF16 {
    typedef ushort storage;
    static float load(device const ushort *p, uint i) { return bf16(p[i]); }
    static float load(device const ushort *p, device const ushort *, uint i, uint) { return load(p, i); }
    static float4 load4(device const ushort *p, uint i) { return as_type<float4>(uint4(((device const ushort4 *)p)[i]) << 16); }
};
// Packed int4 (compressed-tensors pack-quantized): 8 values per 32-bit word,
// value k at bits 4k, stored q+8; one BF16 scale per `group` inputs. With
// in % 8 == 0 and in % group == 0 the flat index addresses both directly.
// w = q * scale is exact in fp32 (bf16 mantissa x 4-bit integer). The
// straightforward decode, for the reference kernels; load8.h has the fast one.
struct LoadInt4 {
    typedef uint storage;
    static float load(device const uint *p, device const ushort *s, uint i, uint group) {
        int q = int((p[i >> 3] >> ((i & 7u) * 4u)) & 0xFu) - 8;
        return float(q) * bf16(s[i / group]);
    }
};
// Packed FP4 (MXFP4's e2m1 codes, the same packing as LoadInt4: code k of a
// word at bits 4k; bit 3 the sign) with one BF16 scale per `group` inputs.
// The straightforward decode by table, for the reference kernels.
constant float kFP4Values[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
struct LoadFP4 {
    typedef uint storage;
    static float load(device const uint *p, device const ushort *s, uint i, uint group) {
        return kFP4Values[(p[i >> 3] >> ((i & 7u) * 4u)) & 0xFu] * bf16(s[i / group]);
    }
};
