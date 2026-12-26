#include "../include/core.h"
#include "../include/load8.h"

// ---- tiled linear (prefill) -----------------------------------------------------
//
// Y[rows, out] = X[rows, in] W[out, in]^T on the simdgroup matrix units.
// Threadgroup tile: kMMRows rows x kMMOuts outputs; 4 simdgroups in 2 x 2,
// each owning 16 x 16 (2 x 2 tiles of 8 x 8). K is consumed in chunks of
// kMMK staged in threadgroup memory (weights converted to float), always in
// the same order, and each output element depends only on its own row of X,
// so a row's result does not depend on which rows share its tile.

constant uint kMMRows = 32, kMMOuts = 32, kMMK = 32;
constant uint kLMK = 16;   // linear_mm's k slice (one staged word per thread)

// Requires inDim % 8 == 0 and, for BF16, 4-byte aligned rows (as linear_fast).
// Threadgroups: (ceil(out / kMMOuts), ceil(rows / kMMRows)) x 128.
template <typename L>
kernel void linear_mm(device const float *x                   [[buffer(0)]],
                      device const typename L::storage *w     [[buffer(1)]],
                      device float *y                         [[buffer(2)]],
                      constant LinearParams &p                [[buffer(3)]],
                      device const ushort *s                  [[buffer(4)]],
                      uint2 tg   [[threadgroup_position_in_grid]],
                      uint tid   [[thread_index_in_threadgroup]],
                      uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[kMMRows * kLMK];
    threadgroup float Bs[kMMOuts * kLMK];      // [out][k]
    threadgroup float Cs[kMMRows * kMMOuts];
    uint o0 = tg.x * kMMOuts, r0 = tg.y * kMMRows;
    uint sr = (sg / 2) * 16, so = (sg % 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    // Each thread stages one 8-element word per slice: threads 0..63 of X
    // (row line), 64..127 of W (output line); the next slice is prefetched
    // into registers during the products.
    constexpr uint lineWords = kLMK / 8;
    bool isX = tid < kMMRows * lineWords;
    uint u = isX ? tid : tid - kMMRows * lineWords;
    uint line = u / lineWords, kw = 8 * (u % lineWords);
    bool lineOk = isX ? r0 + line < p.rows : o0 + line < p.outDim;
    device const float *xr = x + (isX && lineOk ? r0 + line : 0) * p.inStride;
    uint wrow = (!isX && lineOk ? o0 + line : 0) * p.wStride;
    threadgroup float *dst = (isX ? As : Bs) + line * kLMK + kw;
    float v[8];
    auto fetch = [&](uint k0) {
        uint k = k0 + kw;
        if (!lineOk || k >= p.inDim) { for (uint j = 0; j < 8; ++j) v[j] = 0.0f; }
        else if (isX) { for (uint j = 0; j < 8; ++j) v[j] = xr[k + j]; }
        else L::load8(w, s, wrow + k, p.groupShift, v);
    };
    fetch(0);
    for (uint k0 = 0; k0 < p.inDim; k0 += kLMK) {
        for (uint j = 0; j < 8; ++j) dst[j] = v[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + kLMK < p.inDim) fetch(k0 + kLMK);
        for (uint kk = 0; kk < kLMK; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], As, kLMK, ulong2(kk, sr + 8 * i));
            for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Bs, kLMK, ulong2(kk, so + 8 * j), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Cs, kMMOuts, ulong2(so + 8 * j, sr + 8 * i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < kMMRows * kMMOuts; e += 128) {
        uint r = e / kMMOuts, o = e % kMMOuts;
        if (r0 + r < p.rows && o0 + o < p.outDim) y[(r0 + r) * p.outStride + o0 + o] = Cs[e];
    }
}

// Large tile: kMM64 rows x kMM64 outputs, 4 simdgroups in 2 x 2, each
// owning 32 x 32 (4 x 4 tiles of 8 x 8), so each staged a / b fragment feeds
// 4 products instead of 2. The same k slices and order as linear_mm, so
// every output is bit-identical to it (FastLinearTests); the host picks
// the tile by shape (Ops.linear).
// Shaped after measuring MPS (2026-12-24, M1 Pro, 1024 x 2048 x 8192 bf16:
// 2.91 -> 3.6 TFLOPS, same bits): each thread stages one word of X and
// one of W per slice, loaded just before it is stored (prefetching the
// next slice into registers was slower here); whole tiles run without
// bounds checks and store results straight from the accumulators, so
// threadgroup memory holds only the staging (11 KB, was 16).
constant uint kMM64 = 64;
constant uint kMM64LD = kLMK + 4;   // staged line stride (floats)

template <typename L, bool Whole>
static inline void mm64_products(device const float *x, device const typename L::storage *w,
                                 device const ushort *s, constant LinearParams &p, uint o0, uint r0, uint tid, uint sr, uint so,
                                 threadgroup float *As, threadgroup float *Bs, thread simdgroup_float8x8 *acc)
{
    uint line = tid / 2, kw = 8 * (tid % 2);
    bool okX = Whole || r0 + line < p.rows, okW = Whole || o0 + line < p.outDim;
    device const float *xr = x + (okX ? r0 + line : 0) * p.inStride + kw;
    uint wr = (okW ? o0 + line : 0) * p.wStride + kw;
    threadgroup float *ad = As + line * kMM64LD + kw, *bd = Bs + line * kMM64LD + kw;
    for (uint k0 = 0; k0 < p.inDim; k0 += kLMK) {
        float vx[8], vw[8];
        bool kin = Whole || k0 + kw < p.inDim;
        if (okX && kin) { _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) vx[j] = xr[k0 + j]; }
        else { _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) vx[j] = 0.0f; }
        if (okW && kin) L::load8(w, s, wr + k0, p.groupShift, vw);
        else { _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) vw[j] = 0.0f; }
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) { ad[j] = vx[j]; bd[j] = vw[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint kk = 0; kk < kLMK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], As, kMM64LD, ulong2(kk, sr + 8 * i));
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Bs, kMM64LD, ulong2(kk, so + 8 * j), true);
            _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; ++i)
                _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[4 * i + j], a[i], b[j], acc[4 * i + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Threadgroups: (ceil(out / 64), ceil(rows / 64)) x 128.
template <typename L>
kernel void linear_mm64(device const float *x                   [[buffer(0)]],
                        device const typename L::storage *w     [[buffer(1)]],
                        device float *y                         [[buffer(2)]],
                        constant LinearParams &p                [[buffer(3)]],
                        device const ushort *s                  [[buffer(4)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint tid   [[thread_index_in_threadgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]])
{
    // Staged lines are kMM64LD floats apart (padded: 16 would put a
    // fragment's 8 rows on 2 banks; ~5% faster). Then 64 floats per
    // simdgroup for edge tiles' results.
    threadgroup float As[kMM64 * kMM64LD], Bs[kMM64 * kMM64LD], edge[4 * 64];
    uint o0 = tg.x * kMM64, r0 = tg.y * kMM64;
    uint sr = (sg / 2) * 32, so = (sg % 2) * 32;
    simdgroup_float8x8 acc[16];
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 16; ++i) acc[i] = simdgroup_float8x8(0.0f);
    bool whole = r0 + kMM64 <= p.rows && o0 + kMM64 <= p.outDim && p.inDim % kLMK == 0;
    if (whole) mm64_products<L, true>(x, w, s, p, o0, r0, tid, sr, so, As, Bs, acc);
    else mm64_products<L, false>(x, w, s, p, o0, r0, tid, sr, so, As, Bs, acc);
    threadgroup float *mine = edge + 64 * sg;
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; ++i)
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
            uint r = r0 + sr + 8 * i, o = o0 + so + 8 * j;
            if (whole) { simdgroup_store(acc[4 * i + j], y + r * p.outStride + o, p.outStride); continue; }
            simdgroup_store(acc[4 * i + j], mine, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32) {
                uint rr = r + e / 8, oo = o + e % 8;
                if (rr < p.rows && oo < p.outDim) y[rr * p.outStride + oo] = mine[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// Batched form, one matrix product per batch b (grid z), general strides:
//   Y_b[r, o] = sum_k X_b[r, k] W_b(o, k)
//   X_b[r, k] = x[b * xBatch + r * xRow + k],  Y_b[r, o] = y[b * yBatch + r * yRow + o]
//   W_b(o, k) = w[b * wBatch + o * wOut + k * wK]
// KMajor = false: W rows contiguous along k (wK == 1); true: contiguous along
// o (wOut == 1), e.g. a transposed weight. Same tiles and k order as
// linear_mm. Requires inDim % 8 == 0 (and outDim % 8 == 0 when KMajor), BF16
// strides and offsets keeping 8-element runs 4-byte aligned (host checks).
struct BMMParams {
    uint rows, outDim, inDim;
    uint xRow, xBatch, yRow, yBatch;
    uint wBatch, wOut, wK;
};

template <typename L, bool KMajor>
kernel void linear_mm_batched(device const float *x                   [[buffer(0)]],
                              device const typename L::storage *w     [[buffer(1)]],
                              device float *y                         [[buffer(2)]],
                              constant BMMParams &p                   [[buffer(3)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[kMMRows * kMMK];
    threadgroup float Bs[kMMOuts * kMMK];      // [out][k]
    threadgroup float Cs[kMMRows * kMMOuts];
    uint o0 = tg.x * kMMOuts, r0 = tg.y * kMMRows, b = tg.z;
    x += b * p.xBatch; y += b * p.yBatch; w += b * p.wBatch;
    uint sr = (sg / 2) * 16, so = (sg % 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    uint r = tid / 4, kw = 8 * (tid % 4);      // X: row r, word kw; W (k contiguous): output r, word kw
    bool rowOk = r0 + r < p.rows;
    device const float *xr = x + (rowOk ? r0 + r : 0) * p.xRow;
    for (uint k0 = 0; k0 < p.inDim; k0 += kMMK) {
        float v[8];
        bool kOk = k0 + kw < p.inDim;
        for (uint j = 0; j < 8; ++j) As[r * kMMK + kw + j] = rowOk && kOk ? xr[k0 + kw + j] : 0.0f;
        if (KMajor) {
            // Thread: k = k0 + r, outputs o0 + kw .. +8 (contiguous in memory).
            bool ok = k0 + r < p.inDim && o0 + kw < p.outDim;
            if (ok) L::load8(w, (o0 + kw) * p.wOut + (k0 + r) * p.wK, v);
            for (uint j = 0; j < 8; ++j) Bs[(kw + j) * kMMK + r] = ok ? v[j] : 0.0f;
        } else {
            bool ok = o0 + r < p.outDim && kOk;
            if (ok) L::load8(w, (o0 + r) * p.wOut + (k0 + kw) * p.wK, v);
            for (uint j = 0; j < 8; ++j) Bs[r * kMMK + kw + j] = ok ? v[j] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < kMMK; kk += 8) {
            simdgroup_float8x8 a[2], bm[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], As, kMMK, ulong2(kk, sr + 8 * i));
            for (uint j = 0; j < 2; ++j) simdgroup_load(bm[j], Bs, kMMK, ulong2(kk, so + 8 * j), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Cs, kMMOuts, ulong2(so + 8 * j, sr + 8 * i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < kMMRows * kMMOuts; e += 128) {
        uint rr = e / kMMOuts, o = e % kMMOuts;
        if (r0 + rr < p.rows && o0 + o < p.outDim) y[(r0 + rr) * p.yRow + o0 + o] = Cs[e];
    }
}

#define INSTANTIATE_BMM(NAME, L, T, KM)                                                          \
template [[host_name(NAME)]] kernel void linear_mm_batched<L, KM>(                              \
    device const float *, device const T *, device float *, constant BMMParams &, uint3, uint, uint);
INSTANTIATE_BMM("linear_mm_batched_f32", Load8F32, float, false)
INSTANTIATE_BMM("linear_mm_batched_bf16", Load8BF16, ushort, false)
INSTANTIATE_BMM("linear_mm_batched_kmajor_f32", Load8F32, float, true)
INSTANTIATE_BMM("linear_mm_batched_kmajor_bf16", Load8BF16, ushort, true)

#define INSTANTIATE_LINEAR_MM(SUFFIX, L, T)                                                                      \
template [[host_name("linear_mm_" SUFFIX)]] kernel void linear_mm<L>(                                        \
    device const float *, device const T *, device float *, constant LinearParams &, device const ushort *, \
    uint2, uint, uint);                                                                                       \
template [[host_name("linear_mm64_" SUFFIX)]] kernel void linear_mm64<L>(                                    \
    device const float *, device const T *, device float *, constant LinearParams &, device const ushort *, \
    uint2, uint, uint, uint);
INSTANTIATE_LINEAR_MM("f32", Load8F32, float)
INSTANTIATE_LINEAR_MM("bf16", Load8BF16, ushort)
INSTANTIATE_LINEAR_MM("int4", Load8Int4, uint)
