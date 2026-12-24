#include <metal_stdlib>
using namespace metal;

// Decode-oriented MLA projections (query absorption, value expansion);
// mla/attention_ref.metal's mla_absorb_q / mla_expand_v are the reference.

struct AbsorbQParams {
    uint tokens;
    uint heads;
    uint nope;
    uint vDim;
    uint qkHead;
    uint kvLora;
};

// out[t, h*v + i] = sum_c outLatent[t, h, c] * W_UV[h][i, c].
// One simdgroup per (i, h, t); lanes over 8-element words of the row.
// Threadgroups: (ceil(vDim / 4), heads, tokens) x 128. Requires kvLora % 8 == 0
// and, for BF16, 4-byte aligned rows (checked on the host).
struct Row8F32 {
    typedef float storage;
    static void load(device const float *p, uint e, thread float *w) { for (uint j = 0; j < 8; ++j) w[j] = p[e + j]; }
};
struct Row8BF16 {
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

constant uint kExpandRows = 4;

template <typename L>
kernel void mla_expand_v_fast(device const float *outLatent          [[buffer(0)]],
                              device const typename L::storage *w    [[buffer(1)]],
                              device float *out                      [[buffer(2)]],
                              constant AbsorbQParams &p              [[buffer(3)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint i = tg.x * kExpandRows + sg, h = tg.y, t = tg.z;
    if (i >= p.vDim) return;
    device const float *ol = outLatent + (t * p.heads + h) * p.kvLora;
    uint row = (h * (p.nope + p.vDim) + p.nope + i) * p.kvLora;
    float acc = 0.0f, wv[8];
    for (uint k = lane; k < p.kvLora / 8; k += 32) {
        L::load(w, row + 8 * k, wv);
        for (uint j = 0; j < 8; ++j) acc = fma(wv[j], ol[8 * k + j], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[(t * p.heads + h) * p.vDim + i] = acc;
}

template [[host_name("mla_expand_v_fast_f32")]] kernel void mla_expand_v_fast<Row8F32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3, uint, uint);
template [[host_name("mla_expand_v_fast_bf16")]] kernel void mla_expand_v_fast<Row8BF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3, uint, uint);

// qAbs[t, h, c] = sum_n q[t, h, n] W_UK[h][n, c] (decode). W_UK rows run
// along c, so each thread owns 8 consecutive c (one 8-element word per n)
// and the threadgroup's 8 simdgroups take n = sg, sg + 8, ...; their partial
// sums are added in simdgroup order through threadgroup memory. Fixed order:
// deterministic. Threadgroups: (ceil(kvLora / kAbsorbCols), heads, tokens)
// x 256. Requires kvLora % 8 == 0 and, for BF16, 4-byte aligned rows.
constant uint kAbsorbCols = 256;              // 32 lanes x 8 columns
constant uint kAbsorbSimdgroups = 8;

template <typename L>
kernel void mla_absorb_q_fast(device const float *q                  [[buffer(0)]],
                              device const typename L::storage *w    [[buffer(1)]],
                              device float *qAbs                     [[buffer(2)]],
                              constant AbsorbQParams &p              [[buffer(3)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tg.y, t = tg.z;
    uint c0 = tg.x * kAbsorbCols + 8 * lane;
    bool ok = c0 < p.kvLora;
    device const float *qh = q + (t * p.heads + h) * p.qkHead;
    uint row0 = h * (p.nope + p.vDim);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (ok) {
        float wv[8];
        for (uint n = sg; n < p.nope; n += kAbsorbSimdgroups) {
            L::load(w, (row0 + n) * p.kvLora + c0, wv);
            float qn = qh[n];
            for (uint j = 0; j < 8; ++j) acc[j] = fma(qn, wv[j], acc[j]);
        }
    }
    threadgroup float part[kAbsorbSimdgroups * kAbsorbCols];
    for (uint j = 0; j < 8; ++j) part[sg * kAbsorbCols + 8 * lane + j] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = tg.x * kAbsorbCols + tid;
    if (c < p.kvLora) {
        float sum = 0.0f;
        for (uint s = 0; s < kAbsorbSimdgroups; ++s) sum += part[s * kAbsorbCols + tid];
        qAbs[(t * p.heads + h) * p.kvLora + c] = sum;
    }
}

template [[host_name("mla_absorb_q_fast_f32")]] kernel void mla_absorb_q_fast<Row8F32>(
    device const float *, device const float *, device float *, constant AbsorbQParams &, uint3, uint, uint, uint);
template [[host_name("mla_absorb_q_fast_bf16")]] kernel void mla_absorb_q_fast<Row8BF16>(
    device const float *, device const ushort *, device float *, constant AbsorbQParams &, uint3, uint, uint, uint);
