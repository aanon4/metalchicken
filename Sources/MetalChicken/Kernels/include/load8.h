#include "common.h"

// 8-wide loaders, the template parameter of word-at-a-time kernels:
// load8(p, e, o) writes the 8 weights at element e (e % 8 == 0, row-major)
// to o as float32; load8(p, s, e, groupShift, o) also applies per-group
// scales (one per 2^groupShift elements; float formats ignore them).
// BF16 reads 4 uints, so rows must be 4-byte aligned (checked on the host).
// fetch(p, s, e, groupShift) reads the same 8 weights undecoded (a Raw:
// int4 one word and its scale, bf16 four words) and decode(raw, o) finishes
// the scaled load8, so a kernel can hold raw words in registers while
// they are in flight (moe/experts_thin.metal); load8 is fetch then decode.

// Value j (0..7) of a packed int4 word (stored q + 8) as the float q - 8,
// built from bits: 0x4B000000 | n is 2^23 + n exactly, so subtracting
// 2^23 + 8 gives n - 8 exactly (cheaper than an int-to-float conversion;
// measured +21% for the decode kernels on M1 Pro).
static inline float int4_value(uint w, uint j) {
    return as_type<float>(0x4B000000u | ((w >> (4 * j)) & 0xFu)) - 8388616.0f;
}

// Code j (0..7) of a packed FP4 word as twice its e2m1 value (an integer
// 0, 1, 2, 3, 4, 6, 8 or 12 with the code's sign), built from bits: the
// magnitudes are the nibbles of 0xC8643210, made float by the 2^23 trick
// above. Scaled by half the group scale (Load8FP4), the product is the
// value exactly.
static inline float fp4_value2(uint w, uint j) {
    uint n = (w >> (4 * j)) & 0xFu;
    float m = as_type<float>(0x4B000000u | ((0xC8643210u >> (4 * (n & 7u))) & 0xFu)) - 8388608.0f;
    return as_type<float>(as_type<uint>(m) | ((n & 8u) << 28));
}

struct Load8F32 {
    typedef float storage;
    static void load8(device const float *p, uint e, thread float *o) {
        for (uint j = 0; j < 8; ++j) o[j] = p[e + j];
    }
    static void load8(device const float *p, device const ushort *, uint e, uint, thread float *o) { load8(p, e, o); }
    struct Raw { float v[8]; };
    static Raw fetch(device const float *p, device const ushort *, uint e, uint) {
        Raw r;
        for (uint j = 0; j < 8; ++j) r.v[j] = p[e + j];
        return r;
    }
    static void decode(thread const Raw &r, thread float *o) { for (uint j = 0; j < 8; ++j) o[j] = r.v[j]; }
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
    struct Raw { uint v[4]; };
    static Raw fetch(device const ushort *p, device const ushort *, uint e, uint) {
        device const uint *u = (device const uint *)(p + e);
        Raw r;
        for (uint j = 0; j < 4; ++j) r.v[j] = u[j];
        return r;
    }
    static void decode(thread const Raw &r, thread float *o) {
        for (uint j = 0; j < 4; ++j) {
            o[2 * j] = as_type<float>(r.v[j] << 16);
            o[2 * j + 1] = as_type<float>(r.v[j] & 0xffff0000u);
        }
    }
};
// Int4 (format as LoadInt4): each value times its group's scale.
struct Load8Int4 {
    typedef uint storage;
    struct Raw { uint w; float sc; };
    static Raw fetch(device const uint *p, device const ushort *s, uint e, uint groupShift) {
        return Raw{p[e >> 3], bf16(s[e >> groupShift])};
    }
    static void decode(thread const Raw &r, thread float *o) {
        for (uint j = 0; j < 8; ++j) o[j] = int4_value(r.w, j) * r.sc;
    }
    static void load8(device const uint *p, device const ushort *s, uint e, uint groupShift, thread float *o) {
        decode(fetch(p, s, e, groupShift), o);
    }
};
// FP4 (format as LoadFP4): twice each value times half its group's scale
// (exact: halving a BF16 scale of at least 2^-125 stays a normal float).
struct Load8FP4 {
    typedef uint storage;
    struct Raw { uint w; float sc; };
    static Raw fetch(device const uint *p, device const ushort *s, uint e, uint groupShift) {
        return Raw{p[e >> 3], 0.5f * bf16(s[e >> groupShift])};
    }
    static void decode(thread const Raw &r, thread float *o) {
        for (uint j = 0; j < 8; ++j) o[j] = fp4_value2(r.w, j) * r.sc;
    }
    static void load8(device const uint *p, device const ushort *s, uint e, uint groupShift, thread float *o) {
        decode(fetch(p, s, e, groupShift), o);
    }
};
