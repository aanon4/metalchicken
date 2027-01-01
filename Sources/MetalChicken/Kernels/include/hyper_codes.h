#include "int8.h"

// 8-bit weights of hyper-connections (`numerics.hyperBits`; made from the BF16 ones when a
// model is loaded, `HyperCodes`): int8 with a BF16 scale for every 64 values of an
// output's row, in tiles of 32 outputs x 64 values of k that follow each other along k:
// codes [outputs / 32][inDim / 64][32 outputs][64], scales [outputs / 32][inDim / 64][32 outputs].
// (Tiles in the order of the lanes that load them were no faster.)

constant constexpr uint kHCTile = 32, kHCGroup = 64;

static inline float4 bf16x4(device const ushort *p) { return float4(as_type<bfloat4>(*(device const ushort4 *)p)); }

// A lane's part of a tile: [t][j] values k + 16 t + x .. + 3 of output y + 8 j, and its sums' scales
// (outputs x .. x + 3, x + 16 .. x + 19).
static inline void hc_codes_load(device const uint *codes, device const ushort *scales, uint tile, ushort2 at,
                                 thread uint4 (&c)[4], thread float4 (&s)[2])
{
    device const uint *w = codes + tile * (kHCTile * kHCGroup / 4) + (at.y * kHCGroup + at.x) / 4;
    device const packed_ushort4 *sp = (device const packed_ushort4 *)(scales + tile * kHCTile + at.x);
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < 4; ++t)
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) c[t][j] = w[8 * j * kHCGroup / 4 + 4 * t];
    s[0] = float4(as_type<bfloat4>(ushort4(sp[0])));
    s[1] = float4(as_type<bfloat4>(ushort4(sp[4])));
}

// sums (int8.h's layout) = 32 rows x the 32 outputs of a tile row over tiles from .. to of k.
// x: this lane's first code of its rows (y + 8 i, `width` apart), in the order of k;
// xs: their scales, one for every GROUP (32 or 64) values, `groups` a row.
template <uint GROUP>
__attribute__((always_inline))
static inline void hc_codes_walk(device const char *x, uint width, device const float *xs, uint groups, device const uint *codes,
                                 device const ushort *scales, uint from, uint to, ushort lane, thread Int8Sums &sums)
{
    ushort2 at = lane_at(lane);
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) sums[f][e] = 0.0f;
    Int8Op op;
    Int8First first;
    auto l = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto r = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    Int8Acc a0, a1;
    constexpr ushort parts = kHCGroup / GROUP, each = 4 / parts;
    for (uint g = from; g < to; ++g) {
        uint4 c[4];
        float4 s[2];
        char4 v[4][4];
        float f[parts][4];
        hc_codes_load(codes, scales, g, at, c, s);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) {
            #pragma clang loop unroll(full)
            for (ushort q = 0; q < parts; ++q) f[q][i] = xs[ulong(8 * i) * groups + g * parts + q];
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < 4; ++t) v[t][i] = *(device const char4 *)(x + ulong(8 * i) * width + g * kHCGroup + 16 * t);
        }
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < 4; ++t) {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                char4 w = as_type<char4>(c[t][j]);
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) r[4 * j + i] = w[i];
            }
            bool fresh = t % each == 0;
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h) {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; ++i) { l[i] = v[t][2 * h][i]; l[4 + i] = v[t][2 * h + 1][i]; }
                if (h == 0) { if (fresh) first.run(l, r, a0); else op.run(l, r, a0); }
                else { if (fresh) first.run(l, r, a1); else op.run(l, r, a1); }
            }
            if (t % each != each - 1) continue;
            #pragma clang loop unroll(full)
            for (ushort h = 0; h < 2; ++h)
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < 16; ++e)
                    sums[h][e] = fma(float(h == 0 ? a0[e] : a1[e]), s[e / 8][e % 4] * f[t / each][2 * h + e / 4 % 2], sums[h][e]);
        }
    }
}

// v in 8 bits: the largest of the LANES neighbouring lanes' values (a power of two) as 127; m: that largest.
template <ushort LANES>
static inline char4 hc_code(float4 v, thread float &m) {
    float4 a = abs(v);
    m = max(max(a.x, a.y), max(a.z, a.w));
    #pragma clang loop unroll(full)
    for (ushort b = 1; b < LANES; b *= 2) m = max(m, simd_shuffle_xor(m, b));
    return char4(rint(v * (m > 0.0f ? 127.0f / m : 0.0f)));
}
