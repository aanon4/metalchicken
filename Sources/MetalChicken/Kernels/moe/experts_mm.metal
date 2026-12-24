#include "../include/moe_fast.h"

// ---- prefill: routed experts batched by expert -----------------------------------
//
// For chunks of many tokens, each expert's weights are read once per tile of
// up to kEMMRows of its tokens instead of once per token:
//   moe_worklist   lists every expert's slots (slot = t * topK + k) in slot
//                  order, cuts them into tiles and writes the indirect
//                  dispatch sizes;
//   moe_gate_up_mm / moe_down_mm  tiled matrix products on the simdgroup
//                  matrix units over a tile's gathered rows.
// Output layout is that of moe_gate_up_fast / moe_down_fast (h and y per
// slot), so moe_combine is shared. Each output element depends only on its
// own row and a fixed k order, so results do not depend on how slots are
// tiled. Requirements as for the fast kernels (hidden, inter % 8 == 0; int4
// group a power of two >= 8).

#ifndef EMM_ROWS
#define EMM_ROWS 32u
#endif
#ifndef EMM_K
#define EMM_K 16u
#endif
#define kEMMRows EMM_ROWS
#define kEMMOuts 32u
#define kEMMK EMM_K
#define kEMMThreads (kEMMRows * 4)                             // (rows / 16) x 2 simdgroups
#define kEMMLineWords (kEMMK / 8)
#define kEMMActWords (kEMMRows * kEMMLineWords)
#define kEMMWeightWords (kEMMOuts * kEMMLineWords)
constant uint kWorklistMaxExperts = 1024;

struct WorklistParams {
    uint slots;      // tokens * topK
    uint experts;
    uint gateUpTilesX;   // ceil(inter / kEMMOuts)
    uint downTilesX;     // ceil(hidden / kEMMOuts)
};

// One threadgroup. Writes slotList[slots], tiles[] as uint4 (expert, start
// in slotList, rows, 0), and args[0..2] / args[3..5] as indirect dispatch
// sizes (tiles x, tile count, 1) for gate_up and down.
kernel void moe_worklist(device const int *indices        [[buffer(0)]],
                         device int *slotList             [[buffer(1)]],
                         device uint4 *tiles              [[buffer(2)]],
                         device uint *args                [[buffer(3)]],
                         constant WorklistParams &p       [[buffer(4)]],
                         uint tid   [[thread_index_in_threadgroup]],
                         uint nthr  [[threads_per_threadgroup]])
{
    threadgroup uint count[kWorklistMaxExperts], start[kWorklistMaxExperts], tileStart[kWorklistMaxExperts];
    for (uint e = tid; e < p.experts; e += nthr) {
        uint c = 0;
        for (uint s = 0; s < p.slots; ++s) c += uint(indices[s]) == e;
        count[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint off = 0, toff = 0;
        for (uint e = 0; e < p.experts; ++e) {
            start[e] = off;
            tileStart[e] = toff;
            off += count[e];
            toff += (count[e] + kEMMRows - 1) / kEMMRows;
        }
        args[0] = p.gateUpTilesX; args[1] = toff; args[2] = 1;
        args[3] = p.downTilesX;   args[4] = toff; args[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.experts; e += nthr) {
        uint o = start[e];
        for (uint s = 0; s < p.slots; ++s)
            if (uint(indices[s]) == e) slotList[o++] = int(s);
        for (uint r = 0, j = 0; r < count[e]; r += kEMMRows, ++j)
            tiles[tileStart[e] + j] = uint4(e, start[e] + r, min(kEMMRows, count[e] - r), 0);
    }
}

// load8(p, s, e, groupShift, out): the 8 weights at row-major element e (e % 8 == 0), as floats.
struct W8F32 {
    typedef float storage;
    static void load8(device const float *p, device const ushort *, uint e, uint, thread float *o) {
        for (uint j = 0; j < 8; ++j) o[j] = p[e + j];
    }
};
struct W8BF16 {
    typedef ushort storage;
    static void load8(device const ushort *p, device const ushort *, uint e, uint, thread float *o) {
        device const uint *u = (device const uint *)(p + e);
        for (uint j = 0; j < 4; ++j) {
            uint v = u[j];
            o[2 * j] = as_type<float>(v << 16);
            o[2 * j + 1] = as_type<float>(v & 0xffff0000u);
        }
    }
};
struct W8Int4 {
    typedef uint storage;
    static void load8(device const uint *p, device const ushort *s, uint e, uint groupShift, thread float *o) {
        uint w = p[e >> 3];
        float sc = bf16(s[e >> groupShift]);
        for (uint j = 0; j < 8; ++j) o[j] = int4_value(w, j) * sc;
    }
};

// Tile: kEMMRows slots x kEMMOuts outputs, k in slices of kEMMK, staged in
// threadgroup memory as 8-element words (each thread stages up to
// EMM_PER_THREAD words per slice, the next slice prefetched into registers
// during the products); simdgroup sg owns rows 16 * (sg / 2), outputs
// 16 * (sg % 2). Measured on M1 Pro, Moonlight 512-token chunk (2026-12-23):
// rows x k = 32 x 16 best (31.6 ms/layer); 32 x 32 34.2, 64 x 16 35.1,
// 64 x 32 40.8, 16 x 16 37.2; 5+ words per thread spill (~92). Splitting
// gate and up over 8 simdgroups: no gain. EMM_ROWS and EMM_K are set by
// KernelTuning (MetalContext compiles with them; MoEFFN reads the same value).

static inline void emm_step(threadgroup const float *As, threadgroup const float *Bs, uint sg,
                            thread simdgroup_float8x8 (&acc)[2][2]) {
    uint sr = (sg / 2) * 16, so = (sg % 2) * 16;
    for (uint kk = 0; kk < kEMMK; kk += 8) {
        simdgroup_float8x8 a[2], b[2];
        for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], As, kEMMK, ulong2(kk, sr + 8 * i));
        for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], Bs, kEMMK, ulong2(kk, so + 8 * j), true);
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}
static inline void emm_store(threadgroup float *Cs, uint sg, thread simdgroup_float8x8 (&acc)[2][2]) {
    uint sr = (sg / 2) * 16, so = (sg % 2) * 16;
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Cs, kEMMOuts, ulong2(so + 8 * j, sr + 8 * i));
}

// A tile's staging words: activations (kEMMActWords), then each weight matrix
// (kEMMWeightWords each). Word w of a slice belongs to thread w % kEMMThreads.
#define EMM_TOTAL(M) (kEMMActWords + (M) * kEMMWeightWords)
#define EMM_PER_THREAD(M) ((EMM_TOTAL(M) + kEMMThreads - 1) / kEMMThreads)
template <typename W, uint Matrices>
struct EmmStager {
    enum : uint { total = EMM_TOTAL(Matrices), perThread = EMM_PER_THREAD(Matrices) };
    // Per word: kind (0 act, 1.. weight matrix, 255 none), source row base, valid, destination.
    uchar kind[perThread];
    bool ok[perThread];
    uint base[perThread], kw[perThread];
    uint dst[perThread];                       // float offset in the staging memory
    float v[perThread][8];

    void init(uint tid, uint n, uint o0, uint outDim, uint inDim, uint topK, bool rowsAreTokens,
              device const int *slots) {
        for (uint i = 0; i < perThread; ++i) {
            uint w = tid + i * kEMMThreads;
            if (w >= total) { kind[i] = 255; ok[i] = false; continue; }
            if (w < kEMMActWords) {
                uint line = w / kEMMLineWords;
                kind[i] = 0; kw[i] = 8 * (w % kEMMLineWords);
                ok[i] = line < n;
                uint slot = ok[i] ? uint(slots[line]) : 0;
                base[i] = (rowsAreTokens ? slot / topK : slot) * inDim;
                dst[i] = line * kEMMK + kw[i];
            } else {
                uint u = w - kEMMActWords, m = u / kEMMWeightWords, r = u % kEMMWeightWords, line = r / kEMMLineWords;
                kind[i] = uchar(1 + m); kw[i] = 8 * (r % kEMMLineWords);
                ok[i] = o0 + line < outDim;
                base[i] = (o0 + line) * inDim;
                dst[i] = kEMMRows * kEMMK + m * kEMMOuts * kEMMK + line * kEMMK + kw[i];
            }
        }
    }
    void fetch(uint k0, uint inDim, device const float *act, thread const ExpertPtrs<typename W::storage> &e,
               uint groupShift, bool down) {
        for (uint i = 0; i < perThread; ++i) {
            uint k = k0 + kw[i];
            if (!ok[i] || k >= inDim) { for (uint j = 0; j < 8; ++j) v[i][j] = 0.0f; continue; }
            if (kind[i] == 0) { for (uint j = 0; j < 8; ++j) v[i][j] = act[base[i] + k + j]; }
            else if (down) W::load8(e.down, e.downScale, base[i] + k, groupShift, v[i]);
            else if (kind[i] == 1) W::load8(e.gate, e.gateScale, base[i] + k, groupShift, v[i]);
            else W::load8(e.up, e.upScale, base[i] + k, groupShift, v[i]);
        }
    }
    void store(threadgroup float *staging) {
        for (uint i = 0; i < perThread; ++i)
            if (kind[i] != 255) for (uint j = 0; j < 8; ++j) staging[dst[i] + j] = v[i][j];
    }
};

// h[slot, i] = silu(x[t] . gate_e[i]) * (x[t] . up_e[i]) for the tile's slots.
// Threadgroups (indirect): (ceil(inter / kEMMOuts), tiles) x kEMMThreads.
template <typename W>
kernel void moe_gate_up_mm(device const float *x                                  [[buffer(0)]],
                           device const ExpertPtrs<typename W::storage> *experts  [[buffer(1)]],
                           device const int *slotList                             [[buffer(2)]],
                           device const uint4 *tiles                              [[buffer(3)]],
                           device float *h                                        [[buffer(4)]],
                           constant ExpertParams &p                               [[buffer(5)]],
                           uint2 tg   [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<typename W::storage> e = experts[tile.x];
    if (e.gate == nullptr) return;              // not owned: h unused (down writes zeros)
    uint n = tile.z, o0 = tg.x * kEMMOuts;
    // Staging (A, G, U) and results (Gc, Uc) share memory: staging is dead
    // once the k loop ends.
    constexpr uint staging = kEMMRows * kEMMK + 2 * kEMMOuts * kEMMK, results = 2 * kEMMRows * kEMMOuts;
    threadgroup float shared[staging > results ? staging : results];
    threadgroup float *As = shared, *Bs = As + kEMMRows * kEMMK;
    threadgroup float *Gs = Bs, *Us = Bs + kEMMOuts * kEMMK;
    threadgroup float *Gc = shared, *Uc = shared + kEMMRows * kEMMOuts;
    simdgroup_float8x8 g[2][2], u[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) { g[i][j] = simdgroup_float8x8(0.0f); u[i][j] = g[i][j]; }

    EmmStager<W, 2> st;
    st.init(tid, n, o0, p.inter, p.hidden, p.topK, true, slotList + tile.y);
    st.fetch(0, p.hidden, x, e, ctz(p.group), false);
    for (uint k0 = 0; k0 < p.hidden; k0 += kEMMK) {
        st.store(shared);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + kEMMK < p.hidden) st.fetch(k0 + kEMMK, p.hidden, x, e, ctz(p.group), false);   // in flight
        emm_step(As, Gs, sg, g);
        emm_step(As, Us, sg, u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    emm_store(Gc, sg, g);
    emm_store(Uc, sg, u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kEMMRows * kEMMOuts; c += kEMMThreads) {
        uint rr = c / kEMMOuts, oo = c % kEMMOuts;
        if (rr < n && o0 + oo < p.inter) {
            float gv = Gc[c], uv = Uc[c];
            h[uint(slotList[tile.y + rr]) * p.inter + o0 + oo] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// y[slot, o] = h[slot, :] . down_e[o, :] for the tile's slots (zeros if not owned).
// Threadgroups (indirect): (ceil(hidden / kEMMOuts), tiles) x kEMMThreads.
template <typename W>
kernel void moe_down_mm(device const float *h                                    [[buffer(0)]],
                        device const ExpertPtrs<typename W::storage> *experts    [[buffer(1)]],
                        device const int *slotList                               [[buffer(2)]],
                        device const uint4 *tiles                                [[buffer(3)]],
                        device float *y                                          [[buffer(4)]],
                        constant ExpertParams &p                                 [[buffer(5)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint tid   [[thread_index_in_threadgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint4 tile = tiles[tg.y];
    ExpertPtrs<typename W::storage> e = experts[tile.x];
    uint n = tile.z, o0 = tg.x * kEMMOuts;
    if (e.down == nullptr) {
        for (uint c = tid; c < kEMMRows * kEMMOuts; c += kEMMThreads) {
            uint rr = c / kEMMOuts, oo = c % kEMMOuts;
            if (rr < n && o0 + oo < p.hidden) y[uint(slotList[tile.y + rr]) * p.hidden + o0 + oo] = 0.0f;
        }
        return;
    }
    constexpr uint staging = kEMMRows * kEMMK + kEMMOuts * kEMMK, results = kEMMRows * kEMMOuts;
    threadgroup float shared[staging > results ? staging : results];   // staging, then results
    threadgroup float *As = shared, *Bs = As + kEMMRows * kEMMK, *Cs = shared;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    EmmStager<W, 1> st;
    st.init(tid, n, o0, p.hidden, p.inter, p.topK, false, slotList + tile.y);
    st.fetch(0, p.inter, h, e, ctz(p.group), true);
    for (uint k0 = 0; k0 < p.inter; k0 += kEMMK) {
        st.store(shared);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + kEMMK < p.inter) st.fetch(k0 + kEMMK, p.inter, h, e, ctz(p.group), true);
        emm_step(As, Bs, sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    emm_store(Cs, sg, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kEMMRows * kEMMOuts; c += kEMMThreads) {
        uint rr = c / kEMMOuts, oo = c % kEMMOuts;
        if (rr < n && o0 + oo < p.hidden) y[uint(slotList[tile.y + rr]) * p.hidden + o0 + oo] = Cs[c];
    }
}

#define INSTANTIATE_MM(SUFFIX, W, T)                                                             \
template [[host_name("moe_gate_up_mm_" SUFFIX)]] kernel void moe_gate_up_mm<W>(                  \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);                                 \
template [[host_name("moe_down_mm_" SUFFIX)]] kernel void moe_down_mm<W>(                        \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);

INSTANTIATE_MM("f32", W8F32, float)
INSTANTIATE_MM("bf16", W8BF16, ushort)
INSTANTIATE_MM("int4", W8Int4, uint)
