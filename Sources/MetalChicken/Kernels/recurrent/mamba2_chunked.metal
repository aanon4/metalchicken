#include "../include/recurrent.h"

// ---- Mamba2 scan, chunked (prefill) ----------------------------------------------------
//
// The same recurrence as mamba2_scan (S = a S + dt x B^T; y = S C + D x),
// for groups of kM2Chunk tokens at once on simdgroup matrices (the SSD
// form). Within a group, per head, with l_t = -exp(A_log) dt_t (log a_t),
// g_t their running sum from the group's start (fixed order), G_t =
// exp(g_t) and L the group's last token:
//   M[t, s] = (C_t . B_s) exp(g_t - g_s) dt_s  for s <= t, else 0; M[t, t] += D
//   Y = diag(G) C S0^T + M X                    (rows: tokens; columns: state rows)
//   S^T = G_L S0^T + B^T diag(w) X,  w_s = exp(g_L - g_s) dt_s
// Exact algebra, different rounding from the per-token kernels (close,
// tested). Groups start at the chunk's first token, so results depend on
// how a prompt is cut into chunks (as for the DeltaNet chunked kernels).
//
// Three dispatches: mamba2_chunk_cb (all token groups in parallel) writes
// C B^T per (token group, B/C group), and zero-padded copies of a partial
// last group's C and B; mamba2_chunk_decay (in parallel) the per-head
// terms M, diag(G) and w per (token group, head); mamba2_chunk_state walks
// the token groups in order, one threadgroup per (8 state rows, head)
// whose simdgroups split the state columns (each keeps its S^T fragments
// in registers), the C S0^T partials summed in simdgroup order. Requires
// stateSize % 8 == 0, stateSize / 8 one of the instantiated NF, headDim %
// 8 == 0 (host checks).
//
// Scratch (floats): CB [token groups, groups, L, L], the tail [groups][C |
// B][L, stateSize], then per (token group, head) a decay block: M [L, L],
// diag(G) as L / 8 8x8 matrices, w [L].

constant uint kM2Chunk = 32;   // tokens per group (Ops.mamba2Chunk)
constant uint kM2DecayM = 0, kM2DecayG = kM2Chunk * kM2Chunk, kM2DecayW = kM2DecayG + (kM2Chunk / 8) * 64,
              kM2DecayBlock = kM2DecayW + kM2Chunk;   // floats (Ops.mamba2DecayBlock)

static uint m2_decay_base(constant Mamba2Params &p) {
    constexpr uint L = kM2Chunk;
    uint chunks = (p.tokens + L - 1) / L;
    return chunks * p.groups * L * L + p.groups * 2 * L * p.stateSize;
}

// Grid: (token groups, groups) x 128.
kernel void mamba2_chunk_cb(device const float *conv     [[buffer(0)]],
                            device float *scratch        [[buffer(1)]],
                            constant Mamba2Params &p     [[buffer(2)]],
                            uint2 tg  [[threadgroup_position_in_grid]],
                            uint tid  [[thread_index_in_threadgroup]])
{
    constexpr uint L = kM2Chunk;
    uint c = tg.x, gi = tg.y, N = p.stateSize;
    uint chunks = (p.tokens + L - 1) / L, t0 = c * L, nt = min(L, p.tokens - t0);
    device const float *B = conv + t0 * p.convDim + p.innerDim + gi * N;
    device const float *C = B + p.groups * N;
    device float *cb = scratch + (c * p.groups + gi) * L * L;
    for (uint e = tid; e < L * L; e += 128) {
        uint t = e / L, s = e % L;
        float acc = 0.0f;
        if (t < nt && s <= t)
            for (uint n = 0; n < N; n += 8) {        // in order, 8 loads ahead (N % 8 == 0)
                float4 cv[2], bv[2];
                for (uint i = 0; i < 2; ++i) {
                    cv[i] = float4(*(device const packed_float4 *)(C + t * p.convDim + n + 4 * i));
                    bv[i] = float4(*(device const packed_float4 *)(B + s * p.convDim + n + 4 * i));
                }
                for (uint i = 0; i < 2; ++i)
                    for (uint j = 0; j < 4; ++j) acc += cv[i][j] * bv[i][j];
            }
        cb[e] = acc;
    }
    if (nt < L) {
        device float *tail = scratch + chunks * p.groups * L * L + gi * 2 * L * N;
        for (uint e = tid; e < L * N; e += 128) {
            uint t = e / N, n = e % N;
            tail[e] = t < nt ? C[t * p.convDim + n] : 0.0f;
            tail[L * N + e] = t < nt ? B[t * p.convDim + n] : 0.0f;
        }
    }
}

// Grid: (token groups, heads) x 128.
kernel void mamba2_chunk_decay(device const float *dt       [[buffer(0)]],
                               device const float *hp       [[buffer(1)]],
                               device float *scratch        [[buffer(2)]],
                               constant Mamba2Params &p     [[buffer(3)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint tid  [[thread_index_in_threadgroup]])
{
    constexpr uint L = kM2Chunk;
    threadgroup float gl[L];
    uint c = tg.x, h = tg.y, t0 = c * L, nt = min(L, p.tokens - t0);
    uint gi = h / (p.heads / p.groups);
    float negA = -exp(hp[h]), Dh = hp[2 * p.heads + h];
    if (tid < L) gl[tid] = tid < nt ? dt[(t0 + tid) * p.heads + h] * negA : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        for (uint t = 1; t < L; ++t) gl[t] += gl[t - 1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gL = gl[L - 1];
    device const float *cb = scratch + (c * p.groups + gi) * L * L;
    device float *blk = scratch + m2_decay_base(p) + (c * p.heads + h) * kM2DecayBlock;
    for (uint e = tid; e < L * L; e += 128) {
        uint t = e / L, s = e % L;
        float m = 0.0f;
        if (s <= t && t < nt) m = cb[e] * exp(gl[t] - gl[s]) * dt[(t0 + s) * p.heads + h];
        blk[kM2DecayM + e] = s == t ? m + Dh : m;
    }
    for (uint e = tid; e < L * 8; e += 128) {
        uint t = e / 8, j = e % 8;
        blk[kM2DecayG + (t / 8) * 64 + (t % 8) * 8 + j] = j == t % 8 ? exp(gl[t]) : 0.0f;
    }
    if (tid < L) blk[kM2DecayW + tid] = tid < nt ? exp(gL - gl[tid]) * dt[(t0 + tid) * p.heads + h] : 0.0f;
}

// Grid: (headDim / 8, heads) x 128.
template <uint NF>
kernel void mamba2_chunk_state(device const float *conv      [[buffer(0)]],
                               device const float *stateIn   [[buffer(1)]],
                               device float *stateOut        [[buffer(2)]],
                               device float *y               [[buffer(3)]],
                               constant Mamba2Params &p      [[buffer(4)]],
                               device const float *scratch   [[buffer(5)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    constexpr uint L = kM2Chunk, N = 8 * NF;
    constexpr uint NQ = NF >= 4 ? NF / 4 : 1, S = NF / NQ;   // fragments per simdgroup, simdgroups with columns
    static_assert(L / 8 == 4, "one simdgroup per 8-token block");
    threadgroup float Xs[L * 8], Xw[L * 8];   // x and w x: [token][row]
    threadgroup float Part[4][L / 8][64];      // C S^T partials per simdgroup and token block
    threadgroup float Ysum[L / 8][64];
    uint h = tg.y, r0 = 8 * tg.x;
    uint gi = h / (p.heads / p.groups);
    uint chunks = (p.tokens + L - 1) / L;
    device const float *tail = scratch + chunks * p.groups * L * L + gi * 2 * L * N;
    bool cols = sg < S;
    uint f0 = sg * NQ;

    // st[q][n][r] = S[r0 + r][8 (f0 + q) + n].
    simdgroup_float8x8 st[NQ];
    uint sbase = (h * p.headDim + r0) * N;
    for (uint q = 0; q < NQ; ++q) {
        if (cols) simdgroup_load(st[q], stateIn + sbase + 8 * (f0 + q), N, ulong2(0, 0), true);
        else st[q] = simdgroup_float8x8(0.0f);
    }

    for (uint c = 0; c < chunks; ++c) {
        uint t0 = c * L, nt = min(L, p.tokens - t0);
        device const float *blk = scratch + m2_decay_base(p) + (c * p.heads + h) * kM2DecayBlock;
        for (uint e = tid; e < L * 8; e += 128) {
            uint t = e / 8;
            float x = t < nt ? conv[(t0 + t) * p.convDim + h * p.headDim + r0 + e % 8] : 0.0f;
            Xs[e] = x;
            Xw[e] = blk[kM2DecayW + t] * x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cols) {
            // Full groups read C and B in place; a partial one the padded tail.
            bool full = nt == L;
            device const float *Cp = full ? conv + t0 * p.convDim + p.innerDim + (p.groups + gi) * N : tail;
            device const float *Bp = full ? conv + t0 * p.convDim + p.innerDim + gi * N : tail + L * N;
            uint stride = full ? p.convDim : N;
            for (uint tb = 0; tb < L / 8; ++tb) {
                simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint q = 0; q < NQ; ++q) {
                    simdgroup_float8x8 a;
                    simdgroup_load(a, Cp + 8 * tb * stride + 8 * (f0 + q), stride);
                    simdgroup_multiply_accumulate(acc, a, st[q], acc);
                }
                simdgroup_store(acc, Part[sg][tb], 8);
            }
            // G_L: the last diagonal entry of the last block.
            simdgroup_float8x8 gLd = simdgroup_float8x8(blk[kM2DecayG + (L / 8 - 1) * 64 + 63]);
            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < NQ; ++q) {
                simdgroup_multiply(st[q], st[q], gLd);
                for (uint tb = 0; tb < L / 8; ++tb) {
                    simdgroup_float8x8 a, b;
                    simdgroup_load(a, Bp + 8 * tb * stride + 8 * (f0 + q), stride, ulong2(0, 0), true);
                    simdgroup_load(b, Xw, 8, ulong2(0, 8 * tb));
                    simdgroup_multiply_accumulate(st[q], a, b, st[q]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Simdgroup tb: its token block's partials summed in order, then G, M X and out.
        uint tb = sg;
        for (uint e = lane; e < 64; e += 32) {
            float v = Part[0][tb][e];
            for (uint j = 1; j < S; ++j) v += Part[j][tb][e];
            Ysum[tb][e] = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc, gd;
        simdgroup_load(acc, Ysum[tb], 8);
        simdgroup_load(gd, blk + kM2DecayG + tb * 64, 8);
        simdgroup_multiply(acc, gd, acc);
        for (uint sb = 0; sb <= tb; ++sb) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, blk + kM2DecayM, L, ulong2(8 * sb, 8 * tb));
            simdgroup_load(b, Xs, 8, ulong2(0, 8 * sb));
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        device float *yp = y + (t0 + 8 * tb) * p.innerDim + h * p.headDim + r0;
        if (8 * tb + 8 <= nt) {
            simdgroup_store(acc, yp, p.innerDim);
        } else if (8 * tb < nt) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(acc, Ysum[tb], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32)
                if (8 * tb + e / 8 < nt) yp[(e / 8) * p.innerDim + e % 8] = Ysum[tb][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (cols)
        for (uint q = 0; q < NQ; ++q) simdgroup_store(st[q], stateOut + sbase + 8 * (f0 + q), N, ulong2(0, 0), true);
}

#define INSTANTIATE_M2_CHUNK(SUFFIX, NF)                                                                \
template [[host_name("mamba2_chunk_state_" SUFFIX)]] kernel void mamba2_chunk_state<NF>(              \
    device const float *, device const float *, device float *, device float *, constant Mamba2Params &, \
    device const float *, uint2, uint, uint, uint);

INSTANTIATE_M2_CHUNK("s1", 1)
INSTANTIATE_M2_CHUNK("s2", 2)
INSTANTIATE_M2_CHUNK("s4", 4)
INSTANTIATE_M2_CHUNK("s8", 8)
INSTANTIATE_M2_CHUNK("s16", 16)
INSTANTIATE_M2_CHUNK("s32", 32)
