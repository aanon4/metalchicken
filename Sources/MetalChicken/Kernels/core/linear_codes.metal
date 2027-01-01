#pragma METAL fp math_mode(relaxed)
#include "../include/int8.h"
#include "../include/core.h"

// ---- prefill linears with weights and activations in 8 bits (`numerics.linearCodesMB`) ----
//
// Engine/LinearCodes.swift makes the weights from int4 ones when a model is loaded: int8 with a
// BF16 scale for every 64 values of an output's row, the activations' groups, so 64 values of k are
// summed in the matrix units before any scale is applied. That is what makes these faster than
// `linear_int8` (93 against 73 TFLOPS, 2048 rows x 2048 -> 8192, at the units' limit); bytes with
// int4's scales, one per 32 values, gain nothing, and float scales, which take twice the registers
// while the products run, lose half of it.
//
// In the order the lanes load them, by tiles of 32 outputs:
//   codes  [tile][k / 32][row y 0-7][k / 8 % 4][rows y, y + 8, y + 16, y + 24][8 values, int8.h's order]
//   scales [tile][k / 64][output x / 4 % 4][outputs x .. x + 3, x + 16 .. x + 19]

// 32 more values of k to the same sums.
typedef matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> Int8LongMore;

// y = codes . w, outputs and inputs in whole tiles and groups. Rows, FULL and threadgroups as `linear_int8`.
// (Loading ahead, or a barrier every so many groups to keep a threadgroup together: slower.)
template <bool FULL, typename T>
kernel void linear_codes(device const char *codes      [[buffer(0)]],
                         device const uint4 *w         [[buffer(1)]],
                         device T *y                   [[buffer(2)]],
                         constant LinearParams &p      [[buffer(3)]],
                         device const ushort4 *s       [[buffer(4)]],
                         device const float *scales    [[buffer(5)]],
                         uint2 tg    [[threadgroup_position_in_grid]],
                         uint lane   [[thread_index_in_simdgroup]],
                         uint sg     [[simdgroup_index_in_threadgroup]],
                         uint each   [[simdgroups_per_threadgroup]])
{
    ushort2 at = lane_at(lane);
    uint tile = tg.x * each + sg, n = p.inDim, g = n / 64;
    if (tile * 32 >= p.outDim) return;
    uint o0 = tile * 32, r0 = min(tg.y * 32, max(p.rows, 32u) - 32);
    device const uint4 *wp = w + ulong(tile) * (2 * n) + at.y * 8 + at.x / 2;
    device const ushort4 *sp = s + ulong(tile) * (8 * g) + at.x / 2;
    device const char *a = codes + ulong(r0 + at.y) * n + 2 * at.x;
    device const float *as = scales + ulong(r0 + at.y) * g;
    Int8Long first;
    Int8LongMore more;
    Int8LongRows l;
    Int8LongWeights r;
    Int8LongAcc a0, a1;
    Int8Sums sums;
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e) sums[f][e] = 0.0f;
    auto product = [&](uint k, bool start) __attribute__((always_inline)) {
        device const uint4 *q = wp + 2 * k;
        device const char *t = a + k;
        uint4 w0 = q[0], w1 = q[1];
        uint2 x0 = *(device const uint2 *)t, x1 = *(device const uint2 *)(t + 8 * n);
        uint2 x2 = *(device const uint2 *)(t + 16 * n), x3 = *(device const uint2 *)(t + 24 * n);
        int8_put(r, 0, as_type<char4>(w0.x));  int8_put(r, 16, as_type<char4>(w0.y));
        int8_put(r, 4, as_type<char4>(w0.z));  int8_put(r, 20, as_type<char4>(w0.w));
        int8_put(r, 8, as_type<char4>(w1.x));  int8_put(r, 24, as_type<char4>(w1.y));
        int8_put(r, 12, as_type<char4>(w1.z)); int8_put(r, 28, as_type<char4>(w1.w));
        int8_put(l, 0, as_type<char4>(x0.x)); int8_put(l, 4, as_type<char4>(x1.x));
        int8_put(l, 8, as_type<char4>(x0.y)); int8_put(l, 12, as_type<char4>(x1.y));
        if (start) first.run(l, r, a0); else more.run(l, r, a0);
        int8_put(l, 0, as_type<char4>(x2.x)); int8_put(l, 4, as_type<char4>(x3.x));
        int8_put(l, 8, as_type<char4>(x2.y)); int8_put(l, 12, as_type<char4>(x3.y));
        if (start) first.run(l, r, a1); else more.run(l, r, a1);
    };
    auto add = [&](ushort f, thread Int8LongAcc &t, float4 w0, float4 w1, float2 x) __attribute__((always_inline)) {
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < 16; ++e)
            sums[f][e] = fma(float(t[e]), (e < 8 ? w0[e % 4] : w1[e % 4]) * x[e / 4 % 2], sums[f][e]);
    };
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < n; k += 64) {
        device const ushort4 *q = sp + k / 8;
        float4 w0 = float4(as_type<bfloat4>(q[0])), w1 = float4(as_type<bfloat4>(q[1]));
        device const float *xk = as + k / 64;
        float4 xs = {xk[0], xk[8 * g], xk[16 * g], xk[24 * g]};
        product(k, true);
        product(k + 32, false);
        add(0, a0, w0, w1, xs.xy);
        add(1, a1, w0, w1, xs.zw);
    }
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        uint r = r0 + at.y + 8 * q;
        if (!FULL && r >= p.rows) return;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h)
            *(device vec<T, 4> *)(y + ulong(r) * p.outStride + o0 + at.x + 16 * h) = xt_stored<T>(int8_four(sums, q, h));
    }
}

// _half: the results in 16 bits, for a kernel that reads them so (DeltaNet's).
template [[host_name("linear_codes")]] kernel void linear_codes<true, float>(
    device const char *, device const uint4 *, device float *, constant LinearParams &, device const ushort4 *, device const float *, uint2, uint, uint, uint);
template [[host_name("linear_codes_half")]] kernel void linear_codes<true, half>(
    device const char *, device const uint4 *, device half *, constant LinearParams &, device const ushort4 *, device const float *, uint2, uint, uint, uint);
template [[host_name("linear_codes_short")]] kernel void linear_codes<false, float>(
    device const char *, device const uint4 *, device float *, constant LinearParams &, device const ushort4 *, device const float *, uint2, uint, uint, uint);
template [[host_name("linear_codes_short_half")]] kernel void linear_codes<false, half>(
    device const char *, device const uint4 *, device half *, constant LinearParams &, device const ushort4 *, device const float *, uint2, uint, uint, uint);
