#include "common.h"

// 8-wide loaders, the template parameter of word-at-a-time kernels:
// load8(p, e, o) writes the 8 weights at element e (e % 8 == 0, row-major)
// to o as float32; load8(p, s, e, groupShift, o) also applies per-group
// scales (one per 2^groupShift elements; float formats ignore them).
// BF16 reads 4 uints, so rows must be 4-byte aligned (checked on the host).

// Value j (0..7) of a packed int4 word (stored q + 8) as the float q - 8,
// built from bits: 0x4B000000 | n is 2^23 + n exactly, so subtracting
// 2^23 + 8 gives n - 8 exactly (cheaper than an int-to-float conversion;
// measured +21% for the decode kernels on M1 Pro).
static inline float int4_value(uint w, uint j) {
    return as_type<float>(0x4B000000u | ((w >> (4 * j)) & 0xFu)) - 8388616.0f;
}

struct Load8F32 {
    typedef float storage;
    static void load8(device const float *p, uint e, thread float *o) {
        for (uint j = 0; j < 8; ++j) o[j] = p[e + j];
    }
    static void load8(device const float *p, device const ushort *, uint e, uint, thread float *o) { load8(p, e, o); }
};
struct Load8BF16 {
    typedef ushort storage;
    static void load8(device const ushort *p, uint e, thread float *o) {
        device const uint *u = (device const uint *)(p + e);
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            o[2 * j] = as_type<float>(v << 16);
            o[2 * j + 1] = as_type<float>(v & 0xffff0000u);
        }
    }
    static void load8(device const ushort *p, device const ushort *, uint e, uint, thread float *o) { load8(p, e, o); }
};
// Int4 (format as LoadInt4): each value times its group's scale.
struct Load8Int4 {
    typedef uint storage;
    static void load8(device const uint *p, device const ushort *s, uint e, uint groupShift, thread float *o) {
        uint w = p[e >> 3];
        float sc = bf16(s[e >> groupShift]);
        for (uint j = 0; j < 8; ++j) o[j] = int4_value(w, j) * sc;
    }
};
