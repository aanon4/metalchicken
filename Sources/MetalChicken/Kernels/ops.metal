#include <metal_stdlib>
using namespace metal;

// Straightforward reference kernels: activations are float32, weights are
// float32 or bfloat16 (read as raw bits), accumulation is float32. They are
// the correctness baseline that optimised TensorOps kernels are checked
// against, so clarity beats speed here.

// ---- weight element loaders -------------------------------------------------

struct LoadF32 {
    typedef float storage;
    static float load(device const float *p, uint i) { return p[i]; }
};

struct LoadBF16 {
    typedef ushort storage;
    // bfloat16 is the top half of a float32: exact conversion by shifting.
    static float load(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }
};

// ---- embedding --------------------------------------------------------------

struct EmbeddingParams {
    uint tokens;
    uint hidden;
    uint vocab;
};

// out[t, :] = table[ids[t], :]. Grid: (hidden, tokens).
template <typename L>
kernel void embedding(device const typename L::storage *table [[buffer(0)]],
                      device const int *ids                   [[buffer(1)]],
                      device float *out                       [[buffer(2)]],
                      constant EmbeddingParams &p             [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, t = gid.y;
    if (h >= p.hidden || t >= p.tokens) return;
    int id = ids[t];
    out[t * p.hidden + h] = (id >= 0 && uint(id) < p.vocab) ? L::load(table, uint(id) * p.hidden + h) : 0.0f;
}

template [[host_name("embedding_f32")]] kernel void embedding<LoadF32>(
    device const float *, device const int *, device float *, constant EmbeddingParams &, uint2);
template [[host_name("embedding_bf16")]] kernel void embedding<LoadBF16>(
    device const ushort *, device const int *, device float *, constant EmbeddingParams &, uint2);

// ---- RMSNorm ----------------------------------------------------------------

struct RMSNormParams {
    uint rows;
    uint dim;
    uint inStride;   // elements between rows of x
    uint outStride;  // elements between rows of out
    float eps;
};

constant uint kNormThreads = 256;

// out = w * x / sqrt(mean(x^2) + eps), per row. One threadgroup of
// kNormThreads per row; reduction order is fixed (deterministic).
template <typename L>
kernel void rms_norm(device const float *x                   [[buffer(0)]],
                     device const typename L::storage *w     [[buffer(1)]],
                     device float *out                       [[buffer(2)]],
                     constant RMSNormParams &p               [[buffer(3)]],
                     uint row  [[threadgroup_position_in_grid]],
                     uint tid  [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device const float *xr = x + row * p.inStride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kNormThreads) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    threadgroup float partial[kNormThreads / 32];
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kNormThreads / 32; ++s) total += partial[s];
    float inv = rsqrt(total / float(p.dim) + p.eps);
    device float *outr = out + row * p.outStride;
    for (uint i = tid; i < p.dim; i += kNormThreads) outr[i] = L::load(w, i) * (xr[i] * inv);
}

template [[host_name("rms_norm_f32")]] kernel void rms_norm<LoadF32>(
    device const float *, device const float *, device float *, constant RMSNormParams &, uint, uint, uint, uint);
template [[host_name("rms_norm_bf16")]] kernel void rms_norm<LoadBF16>(
    device const float *, device const ushort *, device float *, constant RMSNormParams &, uint, uint, uint, uint);

// Residual add then RMSNorm (one dispatch for `add` + `rms_norm`, bit-identical
// to them): x += d, written back, and out = rms_norm(x). Rows are dense
// (stride dim) in x, d and out. One threadgroup of kNormThreads per row; each
// thread touches the same elements as rms_norm, so no barrier is needed
// between the add and the norm's reads.
template <typename L>
kernel void add_rms_norm(device float *x                         [[buffer(0)]],
                         device const float *d                   [[buffer(1)]],
                         device const typename L::storage *w     [[buffer(2)]],
                         device float *out                       [[buffer(3)]],
                         constant RMSNormParams &p               [[buffer(4)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device float *xr = x + row * p.dim;
    device const float *dr = d + row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += kNormThreads) {
        float v = xr[i] + dr[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float partial[kNormThreads / 32];
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < kNormThreads / 32; ++s) total += partial[s];
    float inv = rsqrt(total / float(p.dim) + p.eps);
    device float *outr = out + row * p.dim;
    for (uint i = tid; i < p.dim; i += kNormThreads) outr[i] = L::load(w, i) * (xr[i] * inv);
}

template [[host_name("add_rms_norm_f32")]] kernel void add_rms_norm<LoadF32>(
    device float *, device const float *, device const float *, device float *, constant RMSNormParams &,
    uint, uint, uint, uint);
template [[host_name("add_rms_norm_bf16")]] kernel void add_rms_norm<LoadBF16>(
    device float *, device const float *, device const ushort *, device float *, constant RMSNormParams &,
    uint, uint, uint, uint);

// ---- linear -----------------------------------------------------------------

struct LinearParams {
    uint rows;
    uint inDim;
    uint outDim;
    uint inStride;   // elements between rows of x
    uint outStride;  // elements between rows of y
    uint wStride;    // elements between rows of w (> inDim for a column view)
};

// y[r, o] = sum_i x[r, i] * w[o, i]  (PyTorch Linear layout, w is [out, in]).
// Grid: (outDim, rows). One thread per output element.
template <typename L>
kernel void linear(device const float *x                   [[buffer(0)]],
                   device const typename L::storage *w     [[buffer(1)]],
                   device float *y                         [[buffer(2)]],
                   constant LinearParams &p                [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint o = gid.x, r = gid.y;
    if (o >= p.outDim || r >= p.rows) return;
    device const float *xr = x + r * p.inStride;
    uint base = o * p.wStride;
    float acc = 0.0f;
    for (uint i = 0; i < p.inDim; ++i) acc = fma(xr[i], L::load(w, base + i), acc);
    y[r * p.outStride + o] = acc;
}

template [[host_name("linear_f32")]] kernel void linear<LoadF32>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2);
template [[host_name("linear_bf16")]] kernel void linear<LoadBF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2);

// ---- fast linear (decode-oriented) -------------------------------------------
//
// One simdgroup per output o and block of up to kLinRows input rows: lane l
// takes 8-element words l, l + 32, ... of w[o] (contiguous reads across the
// simdgroup), each word read once and applied to every row of the block;
// partials are combined with simd_sum. Each row's result is computed the
// same way whatever the block, so chunking never changes a bit. Summation
// order differs from `linear` (the reference), so results are close, not equal.
// Host requirements: inDim % 8 == 0; for BF16, weight rows 4-byte aligned
// (even wStride, buffer offset % 4 == 0).

constant uint kLinRows = 8;
constant uint kLinOutsPerGroup = 4;   // simdgroups per threadgroup

struct Dot8F32 {
    typedef float storage;
    static void load(device const float *p, uint e, thread float *w) {
        for (uint j = 0; j < 8; ++j) w[j] = p[e + j];
    }
};
struct Dot8BF16 {
    typedef ushort storage;
    static void load(device const ushort *p, uint e, thread float *w) {
        device const uint *u = (device const uint *)(p + e);
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            w[2 * j] = as_type<float>(v << 16);
            w[2 * j + 1] = as_type<float>(v & 0xffff0000u);
        }
    }
};

// Threadgroups: (ceil(outDim / kLinOutsPerGroup), ceil(rows / kLinRows)) x (32 * kLinOutsPerGroup).
template <typename L>
kernel void linear_fast(device const float *x                   [[buffer(0)]],
                        device const typename L::storage *w     [[buffer(1)]],
                        device float *y                         [[buffer(2)]],
                        constant LinearParams &p                [[buffer(3)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]])
{
    uint o = tg.x * kLinOutsPerGroup + sg;
    if (o >= p.outDim) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    uint words = p.inDim / 8, base = o * p.wStride;
    float acc[kLinRows];
    for (uint r = 0; r < kLinRows; ++r) acc[r] = 0.0f;
    float wv[8];
    for (uint k = lane; k < words; k += 32) {
        L::load(w, base + 8 * k, wv);
        for (uint r = 0; r < nr; ++r) {
            device const float *xr = x + (r0 + r) * p.inStride + 8 * k;
            float a = acc[r];
            for (uint j = 0; j < 8; ++j) a = fma(wv[j], xr[j], a);
            acc[r] = a;
        }
    }
    for (uint r = 0; r < nr; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0) y[(r0 + r) * p.outStride + o] = s;
    }
}

// SwiGLU input half in one dispatch: y[r, o] = silu(gate[o] . x[r]) * (up[o] . x[r]),
// each dot product computed exactly as linear_fast does, and silu as `swiglu`,
// so the result is bit-identical to linear_fast (gate), linear_fast (up),
// swiglu. Gate and up share wStride. Grid as linear_fast.
template <typename L>
kernel void linear_swiglu_fast(device const float *x                   [[buffer(0)]],
                               device const typename L::storage *wg    [[buffer(1)]],
                               device const typename L::storage *wu    [[buffer(2)]],
                               device float *y                         [[buffer(3)]],
                               constant LinearParams &p                [[buffer(4)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint o = tg.x * kLinOutsPerGroup + sg;
    if (o >= p.outDim) return;
    uint r0 = tg.y * kLinRows;
    uint nr = min(kLinRows, p.rows - r0);
    uint words = p.inDim / 8, base = o * p.wStride;
    float accG[kLinRows], accU[kLinRows];
    for (uint r = 0; r < kLinRows; ++r) { accG[r] = 0.0f; accU[r] = 0.0f; }
    float gv[8], uv[8];
    for (uint k = lane; k < words; k += 32) {
        L::load(wg, base + 8 * k, gv);
        L::load(wu, base + 8 * k, uv);
        for (uint r = 0; r < nr; ++r) {
            device const float *xr = x + (r0 + r) * p.inStride + 8 * k;
            float a = accG[r], b = accU[r];
            for (uint j = 0; j < 8; ++j) { a = fma(gv[j], xr[j], a); b = fma(uv[j], xr[j], b); }
            accG[r] = a; accU[r] = b;
        }
    }
    for (uint r = 0; r < nr; ++r) {
        float g = simd_sum(accG[r]), u = simd_sum(accU[r]);
        if (lane == 0) y[(r0 + r) * p.outStride + o] = (g / (1.0f + exp(-g))) * u;
    }
}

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

// load8(p, i, out): 8 consecutive weights from element i (i % 8 == 0) as floats.
struct MMLoadF32 {
    typedef float storage;
    static void load8(device const float *p, uint i, thread float *o) { for (uint j = 0; j < 8; ++j) o[j] = p[i + j]; }
};
struct MMLoadBF16 {
    typedef ushort storage;
    static void load8(device const ushort *p, uint i, thread float *o) {
        device const uint *u = (device const uint *)(p + i);   // 4-byte aligned (checked on the host)
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            o[2 * j] = as_type<float>(v << 16);
            o[2 * j + 1] = as_type<float>(v & 0xffff0000u);
        }
    }
};

// Requires inDim % 8 == 0 and, for BF16, 4-byte aligned rows (as linear_fast).
// Threadgroups: (ceil(out / kMMOuts), ceil(rows / kMMRows)) x 128.
template <typename L>
kernel void linear_mm(device const float *x                   [[buffer(0)]],
                      device const typename L::storage *w     [[buffer(1)]],
                      device float *y                         [[buffer(2)]],
                      constant LinearParams &p                [[buffer(3)]],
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
        else L::load8(w, wrow + k, v);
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
INSTANTIATE_BMM("linear_mm_batched_f32", MMLoadF32, float, false)
INSTANTIATE_BMM("linear_mm_batched_bf16", MMLoadBF16, ushort, false)
INSTANTIATE_BMM("linear_mm_batched_kmajor_f32", MMLoadF32, float, true)
INSTANTIATE_BMM("linear_mm_batched_kmajor_bf16", MMLoadBF16, ushort, true)

template [[host_name("linear_mm_f32")]] kernel void linear_mm<MMLoadF32>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_mm_bf16")]] kernel void linear_mm<MMLoadBF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);

template [[host_name("linear_fast_f32")]] kernel void linear_fast<Dot8F32>(
    device const float *, device const float *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_fast_bf16")]] kernel void linear_fast<Dot8BF16>(
    device const float *, device const ushort *, device float *, constant LinearParams &, uint2, uint, uint);
template [[host_name("linear_swiglu_fast_f32")]] kernel void linear_swiglu_fast<Dot8F32>(
    device const float *, device const float *, device const float *, device float *, constant LinearParams &,
    uint2, uint, uint);
template [[host_name("linear_swiglu_fast_bf16")]] kernel void linear_swiglu_fast<Dot8BF16>(
    device const float *, device const ushort *, device const ushort *, device float *, constant LinearParams &,
    uint2, uint, uint);

// ---- element-wise -----------------------------------------------------------

// out[i] = 0
kernel void zero(device float *out        [[buffer(0)]],
                 constant uint &count     [[buffer(1)]],
                 uint i [[thread_position_in_grid]])
{
    if (i < count) out[i] = 0.0f;
}

// out[i] = silu(gate[i]) * up[i]
kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up   [[buffer(1)]],
                   device float *out        [[buffer(2)]],
                   constant uint &count     [[buffer(3)]],
                   uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
}

// out[i] = a[i] + b[i]
kernel void add(device const float *a [[buffer(0)]],
                device const float *b [[buffer(1)]],
                device float *out     [[buffer(2)]],
                constant uint &count  [[buffer(3)]],
                uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    out[i] = a[i] + b[i];
}

// ---- greedy sampler -----------------------------------------------------------

struct ArgmaxParams {
    uint vocab;
    uint outIndex;   // where to record the token in `generated`
};

constant uint kMaxSimdgroups = 32;

// Better candidate: larger value, or equal value at a lower index. NaN never wins.
static inline bool better(float v, uint i, float bv, uint bi) {
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    return v > bv || (v == bv && i < bi);
}

// Deterministic argmax over one logits row (lowest index wins ties). Writes
// the token to nextId[0] (the next step's input) and generated[outIndex].
// One threadgroup whose size is a multiple of 32 (at most 1024); the result
// does not depend on the size.
kernel void argmax_sample(device const float *logits   [[buffer(0)]],
                          device int *nextId           [[buffer(1)]],
                          device int *generated        [[buffer(2)]],
                          constant ArgmaxParams &p     [[buffer(3)]],
                          uint tid      [[thread_index_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]],
                          uint lane     [[thread_index_in_simdgroup]],
                          uint sg       [[simdgroup_index_in_threadgroup]],
                          uint nsg      [[simdgroups_per_threadgroup]])
{
    float bv = NAN;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < p.vocab; i += nthreads) {
        float v = logits[i];
        if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    // Reduce within the simdgroup, then across simdgroups, in fixed order.
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint oi = simd_shuffle_down(bi, off);
        if (lane + off < 32 && better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    threadgroup float tv[kMaxSimdgroups];
    threadgroup uint ti[kMaxSimdgroups];
    if (lane == 0) { tv[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = tv[0];
        uint idx = ti[0];
        for (uint s = 1; s < nsg; ++s)
            if (better(tv[s], ti[s], v, idx)) { v = tv[s]; idx = ti[s]; }
        int tok = (idx == 0xffffffffu) ? 0 : int(idx);   // all NaN: token 0
        nextId[0] = tok;
        generated[p.outIndex] = tok;
    }
}
