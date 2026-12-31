// Archived 2026-12-31, not compiled or tested: see Archive/README.md.
//
// General attention over a key / value cache in 16 bits (BF16): half the memory, no faster
// (numerics.kvCacheBF16 was off on every chip; the draft model's cache had it until then).
// Not a file of its own: each piece below belongs in the file named above it, whose kernels
// still take the cache's format as a template parameter (KV). attention/split.metal beside
// this file has its own.

// ---- include/common.h
// float32 to bfloat16, rounded to nearest even (as torch); NaN stays a quiet NaN.
static inline ushort bf16_round(float x) {
    uint u = as_type<uint>(x);
    if (isnan(x)) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// ---- include/attention.h
static inline float4 kv_load4(device const ushort *p, uint i) {
    ushort4 u = *(device const ushort4 *)(p + i);
    return float4(bf16(u.x), bf16(u.y), bf16(u.z), bf16(u.w));
}

// ---- include/fragment.h
static inline void kv_fragment(thread simdgroup_float8x8 &f, device const ushort *p, uint stride, ulong2 origin,
                               bool transpose) {
    simdgroup_bfloat8x8 b;
    simdgroup_load(b, (device const bfloat *)p, stride, origin, transpose);
    f.thread_elements()[0] = float(b.thread_elements()[0]);
    f.thread_elements()[1] = float(b.thread_elements()[1]);
}

// ---- core/elementwise.metal
// scatter_rows into BF16 targets (a BF16 KV cache), rounded to nearest even.
kernel void scatter_rows_bf16(device const float *x              [[buffer(0)]],
                              constant ScatterTarget *targets    [[buffer(1)]],
                              constant ScatterParams &p          [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, r = gid.y;
    if (i >= p.width || r >= p.rows) return;
    for (uint t = 0; t < p.targets; ++t) {
        ScatterTarget g = targets[t];
        if (r >= g.srcRow && r < g.srcRow + g.rows) {
            device ushort *dst = (device ushort *)g.dst;
            dst[(r - g.srcRow) * p.width + i] = bf16_round(x[r * p.width + i]);
            return;
        }
    }
}

// ---- attention/attention_ref.metal
template [[host_name("qsa_attention_bf16")]] kernel void qsa_attention<LoadBF16>(
    device const float *, device const ushort *, device const ushort *, device const uchar *, device float *,
    constant QSAParams &, device const float *, uint2, uint);

// ---- attention/matrix.metal
template [[host_name("qsa_attention_mm_bf16")]] kernel void qsa_attention_mm<LoadBF16>(
    device const float *, device const ushort *, device const ushort *, device const uchar *, device float *,
    device float *, constant QSASplitParams &, uint3, uint, uint);

// ---- attention/decode.metal
INSTANTIATE_QSA_DECODE("h1_d1_bf16", 1, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h1_d2_bf16", 1, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h1_d4_bf16", 1, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h2_d1_bf16", 2, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h2_d2_bf16", 2, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h2_d4_bf16", 2, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h4_d1_bf16", 4, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h4_d2_bf16", 4, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h4_d4_bf16", 4, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h8_d1_bf16", 8, 1, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h8_d2_bf16", 8, 2, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("h8_d4_bf16", 8, 4, false, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g1_d1_bf16", 1, 1, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g1_d2_bf16", 1, 2, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g1_d4_bf16", 1, 4, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g2_d1_bf16", 2, 1, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g2_d2_bf16", 2, 2, true, LoadBF16, ushort)
INSTANTIATE_QSA_DECODE("g2_d4_bf16", 2, 4, true, LoadBF16, ushort)

// ---- attention/attend_tensor.metal
INSTANTIATE_QSA_ATTEND("d64_bf16", LoadBF16, ushort, 2)
INSTANTIATE_QSA_ATTEND("d128_bf16", LoadBF16, ushort, 4)
INSTANTIATE_QSA_ATTEND("d256_bf16", LoadBF16, ushort, 8)

// ---- attention/whole.metal
INSTANTIATE_QSA_WHOLE("bf16", LoadBF16, ushort)

// ---- attention/whole_picked.metal
INSTANTIATE_QSA_PICKED("bf16", LoadBF16, ushort)
