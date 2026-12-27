#include "../include/attention.h"

// ---- prefill: the same partials on simdgroup matrices ------------------------------------
//
// qsa_attention_mm writes exactly the partials qsa_attention_split writes
// (same blocks, same (m, l, o) meaning, merged by qsa_attention_merge), with
// the dot products on 8x8 simdgroup matrices: one simdgroup per token,
// whose rows are 8 query heads of the KV head (padded with zero rows when
// the KV head has fewer; octets in turn when more), so S = Q K^T is
// 8 x 64 per block and O = P V 8 x headDim. kQSAMMTokens tokens share a
// threadgroup, so each block of keys and values is read from memory once
// for all of them. Close to the split kernel, not equal (other sum order);
// used for prefill chunks only (Ops.matmulMinRows), like the matrix linears.
// headDim must be a multiple of 8; the caches must hold whole 8-key rows
// past the last position (IndexedAttentionCache pads them).

constant uint kQSAMMTokens = 4;   // simdgroups (tokens) per threadgroup (Ops.qsaMMTokens)
constant uint kQSAMMCols = 64;    // dims per staged chunk; = kQSASplitKeys (one buffer serves both)

// An 8 x 8 fragment of the KV cache as float (BF16 fragments converted
// element by element: the same shape keeps each thread's elements).
static inline void kv_fragment(thread simdgroup_float8x8 &f, device const float *p, uint stride, ulong2 origin,
                               bool transpose) {
    simdgroup_load(f, p, stride, origin, transpose);
}
static inline void kv_fragment(thread simdgroup_float8x8 &f, device const ushort *p, uint stride, ulong2 origin,
                               bool transpose) {
    simdgroup_bfloat8x8 b;
    simdgroup_load(b, (device const bfloat *)p, stride, origin, transpose);
    f.thread_elements()[0] = float(b.thread_elements()[0]);
    f.thread_elements()[1] = float(b.thread_elements()[1]);
}

// Grid: (kvHeads, blocks, ceil(tokens / kQSAMMTokens)) x (32 * kQSAMMTokens).
// KV: the cache's element format (LoadF32 / LoadBF16).
template <typename KV>
kernel void qsa_attention_mm(device const float *q                    [[buffer(0)]],
                             device const typename KV::storage *kCache [[buffer(1)]],
                             device const typename KV::storage *vCache [[buffer(2)]],
                             device const uchar *selected   [[buffer(3)]],
                             device float *partO            [[buffer(4)]],
                             device float *partML           [[buffer(5)]],
                             constant QSASplitParams &p     [[buffer(6)]],
                             uint3 tg  [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]])
{
    // Per simdgroup: a staged Q chunk, then S / P, then an O chunk (8 x 64 each).
    threadgroup float buf[kQSAMMTokens][8][kQSAMMCols];
    threadgroup float (*sb)[kQSAMMCols] = buf[sg];
    uint kv = tg.x, b = tg.y, t = tg.z * kQSAMMTokens + sg;
    if (t >= p.tokens) return;
    uint pos = p.startPos + t;
    uint j0 = b * kQSASplitKeys;
    if (j0 > pos) return;
    uint live = min(kQSASplitKeys, pos + 1 - j0);   // keys j0 .. j0 + live - 1 are causal
    uint lo = qsa_window_start(pos, p);
    if (j0 + live <= lo) return;                     // before the window: not written, not merged
    uint nk = (live + 7) / 8;                        // key fragments read
    uint complete = (pos + 1) / p.ratio;
    uint perKV = p.heads / p.kvHeads, row = p.kvHeads * p.headDim;
    device const typename KV::storage *kBase = kCache + j0 * row + kv * p.headDim;
    device const typename KV::storage *vBase = vCache + j0 * row + kv * p.headDim;

    for (uint h0 = 0; h0 < perKV; h0 += 8) {
        uint rowsValid = min(8u, perKV - h0);
        device const float *qh = q + (t * p.heads + kv * perKV + h0) * p.headDim;

        // S = Q K^T over dim chunks.
        simdgroup_float8x8 S[8];
        for (uint f = 0; f < 8; ++f) S[f] = simdgroup_float8x8(0);
        for (uint c0 = 0; c0 < p.headDim; c0 += kQSAMMCols) {
            uint cw = min(kQSAMMCols, p.headDim - c0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 8; ++r) {
                for (uint c = lane; c < kQSAMMCols; c += 32) {
                    sb[r][c] = r < rowsValid && c < cw ? qh[r * p.headDim + c0 + c] : 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = 0; d < 8; ++d) {
                if (8 * d >= cw) break;
                simdgroup_float8x8 qf;
                simdgroup_load(qf, &sb[0][0], kQSAMMCols, ulong2(8 * d, 0));
                for (uint f = 0; f < 8; ++f) {
                    if (f < nk) {
                        simdgroup_float8x8 kf;
                        kv_fragment(kf, kBase + c0 + 8 * d, row, ulong2(0, 8 * f), true);
                        simdgroup_multiply_accumulate(S[f], qf, kf, S[f]);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint f = 0; f < 8; ++f) simdgroup_store(S[f], &sb[0][0], kQSAMMCols, ulong2(8 * f, 0));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Mask, block max and exponentials: lane takes row lane / 4, keys lane % 4 + 4 i.
        uint r = lane / 4, k0 = lane % 4;
        float mx = -INFINITY;
        for (uint i = 0; i < kQSASplitKeys / 4; ++i) {
            uint k = k0 + 4 * i, j = j0 + k;
            bool skip = k >= live || j < lo;
            if (!skip && p.hasIndexer) {
                uint g = j / p.ratio;
                skip = g < complete && selected[t * p.groups + g] == 0;
            }
            float s = skip ? -INFINITY : sb[r][k] * p.scale;
            sb[r][k] = s;
            mx = max(mx, s);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        float l = 0.0f;
        for (uint i = 0; i < kQSASplitKeys / 4; ++i) {
            uint k = k0 + 4 * i;
            float s = sb[r][k];
            float e = s == -INFINITY ? 0.0f : exp(s - mx);
            sb[r][k] = e;
            l += e;
        }
        l += simd_shuffle_xor(l, 1);
        l += simd_shuffle_xor(l, 2);
        if (k0 == 0 && r < rowsValid) {
            uint slot = (t * p.heads + kv * perKV + h0 + r) * p.maxBlocks + b;
            partML[2 * slot] = mx;
            partML[2 * slot + 1] = l;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 P[8];
        for (uint f = 0; f < 8; ++f) simdgroup_load(P[f], &sb[0][0], kQSAMMCols, ulong2(8 * f, 0));

        // O = P V over dim chunks, through the buffer to the valid rows.
        for (uint c0 = 0; c0 < p.headDim; c0 += kQSAMMCols) {
            uint cw = min(kQSAMMCols, p.headDim - c0);
            simdgroup_float8x8 O[8];
            for (uint d = 0; d < 8; ++d) O[d] = simdgroup_float8x8(0);
            for (uint f = 0; f < 8; ++f) {
                if (f >= nk) break;
                for (uint d = 0; d < 8; ++d) {
                    if (8 * d < cw) {
                        simdgroup_float8x8 vf;
                        kv_fragment(vf, vBase + (8 * f) * row + c0 + 8 * d, row, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O[d], P[f], vf, O[d]);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = 0; d < 8; ++d) {
                if (8 * d < cw) simdgroup_store(O[d], &sb[0][0], kQSAMMCols, ulong2(8 * d, 0));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint rr = 0; rr < rowsValid; ++rr) {
                uint slot = (t * p.heads + kv * perKV + h0 + rr) * p.maxBlocks + b;
                device float *o = partO + slot * p.headDim + c0;
                for (uint c = lane; c < cw; c += 32) o[c] = sb[rr][c];
            }
        }
    }
}

template [[host_name("qsa_attention_mm_f32")]] kernel void qsa_attention_mm<LoadF32>(
    device const float *, device const float *, device const float *, device const uchar *, device float *,
    device float *, constant QSASplitParams &, uint3, uint, uint);
template [[host_name("qsa_attention_mm_bf16")]] kernel void qsa_attention_mm<LoadBF16>(
    device const float *, device const ushort *, device const ushort *, device const uchar *, device float *,
    device float *, constant QSASplitParams &, uint3, uint, uint);
