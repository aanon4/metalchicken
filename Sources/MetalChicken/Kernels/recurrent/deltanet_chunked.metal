#include "../include/recurrent.h"

// ---- Gated DeltaNet recurrence, chunked (prefill) --------------------------------------
//
// The same recurrence as deltanet_recurrent (S *= d; u = beta (v - S^T k);
// S += k u^T; o = S^T q), computed for groups of kDNChunk tokens at once
// on simdgroup matrices. Within a group (per value head), with g_t the
// running sum of log d and G_t = exp(g_t), C the group's last token:
//   A[t, s] = beta_t G_t / G_s (k_t . k_s)  for s < t, else 0
//   T = (I + A)^-1                              (forward substitution)
//   U = T diag(beta) V - T diag(beta G) K S0    (the values written)
//   O = diag(G) Q S0 + P U,  P[t, s] = G_t / G_s (q_t . k_s) for s <= t
//   S = G_C S0 + K^T diag(G_C / G) U
// Exact algebra, different rounding from the per-token kernels (close,
// tested). Groups start at the chunk's first token, so results depend on
// how a prompt is cut into chunks (as for every prefill matrix kernel).
//
// deltanet_chunk_prep (all groups and heads in parallel) writes, per
// (group, value head), its products to a scratch buffer;
// deltanet_chunk_state then walks the groups in order, one threadgroup per
// (16 state columns, value head), keeping those columns in threadgroup
// memory. Both read Q, K and V where they are (a partial last group: from
// zero-padded copies); the state kernel scales Q and K by G as it loads
// them, since scaled copies per value head cost a fifth of the time.
// Sizes swept on M5 Max too (groups of 16 and 32, 8 to 32 columns).
// Requires kDim % 8 == 0, kDim <= 128, vDim % 16 == 0 (host checks).

constant uint kDNChunk = 32;     // tokens per group (Ops.deltaNetChunk)
constant uint kDNChunkCols = 16; // state columns per threadgroup in deltanet_chunk_state

// Scratch tile offsets (floats) within one (group, value head) block: k, q
// and v (partial groups), Wn, Ut, P, G_C, then G_t and G_C / G_t 8 times each.
struct DNChunkLayout {
    uint ks, qs, wn, vs, ut, pm, gend, gt, gd, block;
    DNChunkLayout(uint kDim, uint vDim) {
        constexpr uint C = kDNChunk;
        ks = 0; qs = C * kDim; wn = 2 * C * kDim; vs = 3 * C * kDim;
        ut = vs + C * vDim; pm = ut + C * vDim; gend = pm + C * C;
        gt = gend + 4; gd = gt + 8 * C; block = gd + 8 * C;
    }
};

// Grid: (groups, vHeads) x 128.
kernel void deltanet_chunk_prep(device const float *qn       [[buffer(0)]],
                                device const float *kn       [[buffer(1)]],
                                device const float *conv     [[buffer(2)]],
                                device const float *beta     [[buffer(3)]],
                                device const float *decay    [[buffer(4)]],
                                device float *scratch        [[buffer(5)]],
                                constant DeltaParams &p      [[buffer(6)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]],
                                uint sg    [[simdgroup_index_in_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]])
{
    constexpr uint C = kDNChunk;
    threadgroup float gam[C], bet[C];
    threadgroup float Am[C * C], Tm[C * C];
    uint g = tg.x, h = tg.y, g0 = g * C;
    uint nt = min(C, p.tokens - g0);
    uint kh = h / (p.vHeads / p.kHeads);
    DNChunkLayout L(p.kDim, p.vDim);
    device float *blk = scratch + (g * p.vHeads + h) * L.block;

    // Running log decay (fixed order) and beta; padded tokens: d = 1, beta = 0.
    if (tid < C) {
        gam[tid] = tid < nt ? log(max(decay[(g0 + tid) * p.vHeads + h], 1e-30f)) : 0.0f;
        bet[tid] = tid < nt ? beta[(g0 + tid) * p.vHeads + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float acc = 0.0f;
        for (uint t = 0; t < C; ++t) { acc += gam[t]; gam[t] = acc; }
        blk[L.gend] = exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gC = gam[C - 1];
    for (uint e = tid; e < 8 * C; e += 128) {
        blk[L.gt + e] = exp(gam[e / 8]);
        blk[L.gd + e] = exp(gC - gam[e / 8]);
    }

    // K, Q and V are read in place for a full group, else copied zero-padded.
    bool full = nt == C;
    uint vOff = 2 * p.kHeads * p.kDim + h * p.vDim;
    device const float *Ks = full ? kn + (g0 * p.kHeads + kh) * p.kDim : blk + L.ks;
    device const float *Qs = full ? qn + (g0 * p.kHeads + kh) * p.kDim : blk + L.qs;
    device const float *Vs = full ? conv + g0 * p.convDim + vOff : blk + L.vs;
    uint kStride = full ? p.kHeads * p.kDim : p.kDim, vStride = full ? p.convDim : p.vDim;
    if (!full) {
        for (uint e = tid; e < C * p.kDim; e += 128) {
            uint t = e / p.kDim, src = ((g0 + t) * p.kHeads + kh) * p.kDim + e % p.kDim;
            blk[L.ks + e] = t < nt ? kn[src] : 0.0f;
            blk[L.qs + e] = t < nt ? qn[src] : 0.0f;
        }
        for (uint e = tid; e < C * p.vDim; e += 128) {
            uint t = e / p.vDim, v = e % p.vDim;
            blk[L.vs + e] = t < nt ? conv[(g0 + t) * p.convDim + vOff + v] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // K K^T and Q K^T (C x C): simdgroup sg owns rows 8 sg .. 8 sg + 7.
    {
        simdgroup_float8x8 kk[C / 8], qk[C / 8];
        for (uint j = 0; j < C / 8; ++j) { kk[j] = simdgroup_float8x8(0.0f); qk[j] = simdgroup_float8x8(0.0f); }
        for (uint k = 0; k < p.kDim; k += 8) {
            simdgroup_float8x8 ak, aq;
            simdgroup_load(ak, Ks + 8 * sg * kStride + k, kStride);
            simdgroup_load(aq, Qs + 8 * sg * kStride + k, kStride);
            for (uint j = 0; j < C / 8; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ks + 8 * j * kStride + k, kStride, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(kk[j], ak, b, kk[j]);
                simdgroup_multiply_accumulate(qk[j], aq, b, qk[j]);
            }
        }
        for (uint j = 0; j < C / 8; ++j) {
            simdgroup_store(kk[j], Am, C, ulong2(8 * j, 8 * sg));
            simdgroup_store(qk[j], Tm, C, ulong2(8 * j, 8 * sg));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < C * C; e += 128) {
        uint t = e / C, s = e % C;
        float r = exp(gam[t] - gam[s]);
        Am[e] = s < t ? bet[t] * r * Am[e] : 0.0f;
        blk[L.pm + e] = s <= t ? r * Tm[e] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // T = (I + A)^-1 by forward substitution: lane c computes column c.
    if (sg == 0) {
        for (uint t = 0; t < C; ++t) {
            float v = lane == t ? 1.0f : 0.0f;
            for (uint s = 0; s < t; ++s) v = fma(-Am[t * C + s], Tm[s * C + lane], v);
            Tm[t * C + lane] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Am = -T diag(beta G), Tm = T diag(beta).
    for (uint e = tid; e < C * C; e += 128) {
        uint s = e % C;
        float tb = Tm[e] * bet[s];
        Am[e] = -(tb * exp(gam[s]));
        Tm[e] = tb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wn = -T diag(beta G) K (C x kDim), Ut = T diag(beta) V (C x vDim).
    for (uint pass = 0; pass < 2; ++pass) {
        uint width = pass == 0 ? p.kDim : p.vDim;
        threadgroup const float *Mm = pass == 0 ? Am : Tm;
        device const float *src = pass == 0 ? Ks : Vs;
        uint stride = pass == 0 ? kStride : vStride;
        device float *dst = blk + (pass == 0 ? L.wn : L.ut);
        for (uint cf = sg; cf < width / 8; cf += 4) {
            simdgroup_float8x8 acc[C / 8];
            for (uint r = 0; r < C / 8; ++r) acc[r] = simdgroup_float8x8(0.0f);
            for (uint s = 0; s < C; s += 8) {
                simdgroup_float8x8 b;
                simdgroup_load(b, src + s * stride + 8 * cf, stride);
                for (uint r = 0; r < C / 8; ++r) {
                    simdgroup_float8x8 a;
                    simdgroup_load(a, Mm, C, ulong2(s, 8 * r));
                    simdgroup_multiply_accumulate(acc[r], a, b, acc[r]);
                }
            }
            for (uint r = 0; r < C / 8; ++r) simdgroup_store(acc[r], dst + 8 * r * width + 8 * cf, width);
        }
    }
}

// a's elements times g's.
static inline void dn_scale(thread simdgroup_float8x8 &a, thread simdgroup_float8x8 &g) {
    a.thread_elements()[0] *= g.thread_elements()[0];
    a.thread_elements()[1] *= g.thread_elements()[1];
}

// Grid: (vDim / 16, vHeads) x 128. qn and kn as for deltanet_chunk_prep.
kernel void deltanet_chunk_state(device const float *scratch  [[buffer(0)]],
                                 device const float *stateIn  [[buffer(1)]],
                                 device float *stateOut       [[buffer(2)]],
                                 device float *core           [[buffer(3)]],
                                 constant DeltaParams &p      [[buffer(4)]],
                                 device const float *qn       [[buffer(5)]],
                                 device const float *kn       [[buffer(6)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint tid   [[thread_index_in_threadgroup]],
                                 uint sg    [[simdgroup_index_in_threadgroup]])
{
    constexpr uint C = kDNChunk, JB = kDNChunkCols, maxRowFrags = 128 / 8 / 4;
    threadgroup float Sb[128 * JB];   // S[i, j0 + jj] at i * JB + jj
    threadgroup float Ub[C * JB], Ob[C * JB];
    uint j0 = tg.x * JB, h = tg.y, kh = h / (p.vHeads / p.kHeads);
    DNChunkLayout L(p.kDim, p.vDim);
    uint base = h * p.kDim * p.vDim;
    for (uint e = tid; e < p.kDim * JB; e += 128) {
        uint i = e / JB, jj = e % JB;
        Sb[e] = stateIn[base + (j0 + jj) * p.kDim + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint groups = (p.tokens + C - 1) / C;
    for (uint g = 0; g < groups; ++g) {
        device const float *blk = scratch + (g * p.vHeads + h) * L.block;
        bool full = (g + 1) * C <= p.tokens;
        uint at = (g * C * p.kHeads + kh) * p.kDim, kStride = full ? p.kHeads * p.kDim : p.kDim;
        device const float *Ks = full ? kn + at : blk + L.ks, *Qs = full ? qn + at : blk + L.qs;
        // G_t of this simdgroup's rows, and G_C / G_s of every token.
        simdgroup_float8x8 gt, gd[C / 8];
        simdgroup_load(gt, blk + L.gt + 64 * sg, 8);
        for (uint s = 0; s < C / 8; ++s) simdgroup_load(gd[s], blk + L.gd + 64 * s, 8, ulong2(0, 0), true);
        // U = Ut + Wn S (rows 8 sg ..).
        simdgroup_float8x8 acc[2];
        for (uint c = 0; c < 2; ++c) simdgroup_load(acc[c], blk + L.ut + 8 * sg * p.vDim + j0 + 8 * c, p.vDim);
        for (uint k = 0; k < p.kDim; k += 8) {
            simdgroup_float8x8 a;
            simdgroup_load(a, blk + L.wn + 8 * sg * p.kDim + k, p.kDim);
            for (uint c = 0; c < 2; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Sb, JB, ulong2(8 * c, k));
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        for (uint c = 0; c < 2; ++c) simdgroup_store(acc[c], Ub, JB, ulong2(8 * c, 8 * sg));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // O = (G Q) S + P U.
        for (uint c = 0; c < 2; ++c) acc[c] = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < p.kDim; k += 8) {
            simdgroup_float8x8 a;
            simdgroup_load(a, Qs + 8 * sg * kStride + k, kStride);
            dn_scale(a, gt);
            for (uint c = 0; c < 2; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Sb, JB, ulong2(8 * c, k));
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        for (uint s = 0; s < C; s += 8) {
            simdgroup_float8x8 a;
            simdgroup_load(a, blk + L.pm + 8 * sg * C + s, C);
            for (uint c = 0; c < 2; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Ub, JB, ulong2(8 * c, s));
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        for (uint c = 0; c < 2; ++c) simdgroup_store(acc[c], Ob, JB, ulong2(8 * c, 8 * sg));
        // S = G_C S + ((G_C / G) K)^T U: simdgroup sg owns row fragments sg, sg + 4, ...
        simdgroup_float8x8 sn[maxRowFrags][2];
        simdgroup_float8x8 gC = simdgroup_float8x8(blk[L.gend]);   // diagonal
        uint rows = p.kDim / 8;
        for (uint n = 0; n < maxRowFrags; ++n) {
            uint rf = sg + 4 * n;
            if (rf >= rows) break;
            for (uint c = 0; c < 2; ++c) {
                simdgroup_float8x8 sv;
                simdgroup_load(sv, Sb, JB, ulong2(8 * c, 8 * rf));
                simdgroup_multiply(sn[n][c], sv, gC);
            }
            for (uint s = 0; s < C; s += 8) {
                simdgroup_float8x8 a;
                simdgroup_load(a, Ks + s * kStride + 8 * rf, kStride, ulong2(0, 0), true);
                dn_scale(a, gd[s / 8]);
                for (uint c = 0; c < 2; ++c) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, Ub, JB, ulong2(8 * c, s));
                    simdgroup_multiply_accumulate(sn[n][c], a, b, sn[n][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint n = 0; n < maxRowFrags; ++n) {
            uint rf = sg + 4 * n;
            if (rf >= rows) break;
            for (uint c = 0; c < 2; ++c) simdgroup_store(sn[n][c], Sb, JB, ulong2(8 * c, 8 * rf));
        }
        uint g0 = g * C, nt = min(C, p.tokens - g0);
        for (uint e = tid; e < nt * JB; e += 128) {
            uint t = e / JB, jj = e % JB;
            core[((g0 + t) * p.vHeads + h) * p.vDim + j0 + jj] = Ob[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = tid; e < p.kDim * JB; e += 128) {
        uint i = e / JB, jj = e % JB;
        stateOut[base + (j0 + jj) * p.kDim + i] = Sb[e];
    }
}
