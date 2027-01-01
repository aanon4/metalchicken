// Sums may be regrouped by the compiler (infinities and NaNs still count). The
// same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/int8.h"
#include "../include/core.h"

// ---- int4 prefill linears with activations in 8 bits (include/int8.h) -----------------

// Whether the operands and sums of a 16 x 32 product are where include/int8.h says.
template <typename Rows, typename Weights, typename Sums>
static bool int8_layout_ok(thread Rows &l, thread Weights &r, thread Sums &a, ushort lane, ushort inputs) {
    ushort2 c = lane_at(lane);
    bool good = l.get_capacity() == inputs / 2 && r.get_capacity() == inputs && a.get_capacity() == 16;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < l.get_capacity(); ++i) {
        auto at = l.get_multidimensional_index(i);
        good = good && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < r.get_capacity(); ++i) {
        auto at = r.get_multidimensional_index(i);
        good = good && at[0] == c.x + 16 * (i / 16) + i % 4 && at[1] == c.y + 8 * (i / 4 % 4);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a.get_capacity(); ++i) {
        auto at = a.get_multidimensional_index(i);
        good = good && a.is_valid_element(i) && at[0] == c.x + 16 * (i / 8) + i % 4 && at[1] == c.y + 8 * (i / 4 % 2);
    }
    return good;
}

// ok[lane] = 1 where they are, for products over 16 and over 32 values of k.
kernel void int8_layout(device uint *ok [[buffer(0)]], uint lane [[thread_index_in_simdgroup]])
{
    Int8Rows l;
    Int8Weights r;
    Int8Acc a;
    Int8LongRows ll;
    Int8LongWeights lr;
    Int8LongAcc la;
    ok[lane] = int8_layout_ok(l, r, a, lane, 16) && int8_layout_ok(ll, lr, la, lane, 32);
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
    for (uint i = lane; i < cols / 4; i += 32)
        int8_store(float4(in[i]), i, cols, 1.0f / power[r], codes + row / 4, scales + row / 64, lane);
}

// y = codes . w: one simdgroup per tile of 32 rows x 32 outputs. The last tiles move
// back to be whole; both write the same bits. FULL: at least 32 rows (a check
// anywhere in the kernel keeps the compiler from joining neighbouring stores).
// Tiles of 64 rows spill (2.5 times slower). A threadgroup's simdgroups take tiles
// side by side: with many tiles, 4 that read the same rows are 2% faster than 1.
// Threadgroups: (ceil(out / 32 / simdgroups), ceil(rows / 32)) x (32 simdgroups).
template <bool FULL, typename T>
kernel void linear_int8(device const char *codes      [[buffer(0)]],
                        device const uint *w          [[buffer(1)]],
                        device T *y                   [[buffer(2)]],
                        constant LinearParams &p      [[buffer(3)]],
                        device const ushort *s        [[buffer(4)]],
                        device const float *scales    [[buffer(5)]],
                        uint2 tg    [[threadgroup_position_in_grid]],
                        uint lane   [[thread_index_in_simdgroup]],
                        uint sg     [[simdgroup_index_in_threadgroup]],
                        uint each   [[simdgroups_per_threadgroup]])
{
    ushort2 at = lane_at(lane);
    uint tile = tg.x * each + sg, n = p.inDim;
    if (tile * 32 >= p.outDim) return;
    uint o0 = min(tile * 32, p.outDim - 32), r0 = min(tg.y * 32, max(p.rows, 32u) - 32);
    device const char *a = codes + ulong(r0 + at.y) * n + 2 * at.x;
    device const float *as = scales + ulong(r0 + at.y) * (n / 64);
    auto load = [&](ushort i, uint k) { return *(device const uint2 *)(a + k + 8 * i * n); };
    auto scale = [&](ushort i, uint k) { return as[8 * i * (n / 64) + k / 64]; };
    Int8Sums sums;
    int8_walk<2>(load, scale, w + ulong(o0) * (p.wStride / 8), s + ulong(o0) * (p.wStride / 32), n, p.wStride, lane, sums);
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
template [[host_name("linear_int8_int4")]] kernel void linear_int8<true, float>(
    device const char *, device const uint *, device float *, constant LinearParams &, device const ushort *, device const float *, uint2, uint, uint, uint);
template [[host_name("linear_int8_int4_half")]] kernel void linear_int8<true, half>(
    device const char *, device const uint *, device half *, constant LinearParams &, device const ushort *, device const float *, uint2, uint, uint, uint);
template [[host_name("linear_int8_short_int4")]] kernel void linear_int8<false, float>(
    device const char *, device const uint *, device float *, constant LinearParams &, device const ushort *, device const float *, uint2, uint, uint, uint);
