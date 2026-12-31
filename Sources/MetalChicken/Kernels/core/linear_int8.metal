// Sums may be regrouped by the compiler (infinities and NaNs still count). The
// same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/int8.h"
#include "../include/core.h"

// ---- int4 prefill linears with activations in 8 bits (include/int8.h) -----------------

// ok[lane] = 1 where the registers hold what include/int8.h assumes.
kernel void int8_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    Int8Op op;
    auto l = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto r = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    Int8Acc a;
    ushort2 c = lane_at(lane);
    bool good = l.get_capacity() == 8 && r.get_capacity() == 16 && a.get_capacity() == 16;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < l.get_capacity(); ++i) {
        auto at = l.get_multidimensional_index(i);
        good = good && at[0] == c.x + i % 4 && at[1] == c.y + 8 * (i / 4);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < r.get_capacity(); ++i) {
        auto at = r.get_multidimensional_index(i);
        good = good && at[0] == c.x + i % 4 && at[1] == c.y + 8 * (i / 4);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a.get_capacity(); ++i) {
        auto at = a.get_multidimensional_index(i);
        good = good && a.is_valid_element(i) && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    ok[lane] = good;
}

// Rows of halves (linear_split_rows and its kin, a power of two per row) as codes,
// with a scale per 64 values that undoes that power too. cols: a multiple of 64.
// Threadgroups: rows x 32.
kernel void int8_rows(device const half *x          [[buffer(0)]],
                      device char4 *codes           [[buffer(1)]],
                      device float *scales          [[buffer(2)]],
                      constant uint &cols           [[buffer(3)]],
                      device const float *power     [[buffer(4)]],
                      uint r     [[threadgroup_position_in_grid]],
                      uint lane  [[thread_index_in_simdgroup]])
{
    ulong row = ulong(r) * cols;
    device const half4 *in = (device const half4 *)(x + row);
    for (uint i = lane; i < cols / 4; i += 32) {
        half4 v = in[i], a = abs(v);
        half m = max(max(a.x, a.y), max(a.z, a.w));
        #pragma clang loop unroll(full)
        for (ushort b = 1; b < 16; b *= 2) m = max(m, simd_shuffle_xor(m, b));
        codes[row / 4 + i] = char4(rint(float4(int8_order(v, lane % 2)) * (m > 0.0h ? 127.0f / float(m) : 0.0f)));
        if (lane % 16 == 0) scales[row / 64 + i / 16] = float(m) / 127.0f / power[r];
    }
}

// y = codes . w: one simdgroup per tile of 32 rows x 32 outputs. The last tiles move
// back to be whole; both write the same bits. FULL: at least 32 rows (a check
// anywhere in the kernel keeps the compiler from joining neighbouring stores).
// Tiles of 64 rows spill (2.5 times slower).
// Threadgroups: (ceil(out / 32), ceil(rows / 32)) x 32.
template <bool FULL>
kernel void linear_int8(device const char *codes      [[buffer(0)]],
                        device const uint *w          [[buffer(1)]],
                        device float *y               [[buffer(2)]],
                        constant LinearParams &p      [[buffer(3)]],
                        device const ushort *s        [[buffer(4)]],
                        device const float *scales    [[buffer(5)]],
                        uint2 tg    [[threadgroup_position_in_grid]],
                        uint lane   [[thread_index_in_simdgroup]])
{
    ushort2 at = lane_at(lane);
    uint o0 = min(tg.x * 32, p.outDim - 32), r0 = min(tg.y * 32, max(p.rows, 32u) - 32);
    device const char *a = codes + ulong(r0 + at.y) * p.inDim + 2 * at.x;
    device const float *as = scales + ulong(r0 + at.y) * (p.inDim / 64);
    auto load = [&](ushort i, uint k) { return *(device const uint2 *)(a + ulong(8 * i) * p.inDim + k); };
    auto scale = [&](ushort i, uint k) { return as[8 * i * (p.inDim / 64) + k / 64]; };
    Int8Sums sums;
    int8_walk<2>(load, scale, w + ulong(o0) * (p.wStride / 8), s + ulong(o0) * (p.wStride / 32), p.inDim, p.wStride, lane, sums);
    #pragma clang loop unroll(full)
    for (ushort q = 0; q < 4; ++q) {
        uint r = r0 + at.y + 8 * q;
        if (!FULL && r >= p.rows) return;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h)
            *(device float4 *)(y + ulong(r) * p.outStride + o0 + at.x + 16 * h) = int8_four(sums, q, h);
    }
}

template [[host_name("linear_int8_int4")]] kernel void linear_int8<true>(
    device const char *, device const uint *, device float *, constant LinearParams &, device const ushort *, device const float *, uint2, uint);
template [[host_name("linear_int8_short_int4")]] kernel void linear_int8<false>(
    device const char *, device const uint *, device float *, constant LinearParams &, device const ushort *, device const float *, uint2, uint);
