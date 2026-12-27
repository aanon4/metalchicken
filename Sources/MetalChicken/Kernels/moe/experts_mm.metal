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
    uint gateUpTilesX;   // ceil(inter / outputs per tile)
    uint downTilesX;     // ceil(hidden / outputs per tile)
    uint tileRows;       // kEMMRows, or kETRows for thin tiles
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
            toff += (count[e] + p.tileRows - 1) / p.tileRows;
        }
        args[0] = p.gateUpTilesX; args[1] = toff; args[2] = 1;
        args[3] = p.downTilesX;   args[4] = toff; args[5] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.experts; e += nthr) {
        uint o = start[e];
        for (uint s = 0; s < p.slots; ++s)
            if (uint(indices[s]) == e) slotList[o++] = int(s);
        for (uint r = 0, j = 0; r < count[e]; r += p.tileRows, ++j)
            tiles[tileStart[e] + j] = uint4(e, start[e] + r, min(p.tileRows, count[e] - r), 0);
    }
}

// Tile: kEMMRows slots x kEMMOuts outputs, k in slices of kEMMK, staged in
// threadgroup memory as 8-element words (each thread stages up to
// EMM_PER_THREAD words per slice, loaded just before they are stored:
// prefetching the next slice into registers during the products was
// slower, 2026-12-24: Moonlight 30.1 -> 28.0 ms, Qwen4 20.1 -> 19.0 per
// layer without it); simdgroup sg owns rows 16 * (sg / 2), outputs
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

// Thin-tile staging (see below): as EmmStager, activations (Rows lines),
// then each weight matrix (Lines lines each), every line K floats.
// Activation word w belongs to thread w % Threads, weight word u to thread
// u % Threads; weights are fetched as raw words (W::Raw: an int4 word is 2
// registers, not 8) and decoded at store time: the same values as decoding
// at fetch. (This mattered while the next slice was prefetched during the
// products; neither tile prefetches now.) Measured on M1 Pro: MoE prefill
// (Qwen4, 512 tokens) 24.0 -> 22.2 ms per layer with thin tiles; for the
// default tile this layout was slower then (Moonlight 30.2 -> 32.7), and
// staging each kind in its own rounds unbalanced it (64 words of each kind
// for 128 threads): EmmStager keeps one round-robin over all words.
template <typename F, uint Matrices, uint Rows, uint Lines, uint Threads, uint K, typename BT>
struct EtStager {
    enum : uint {
        lineWords = K / 8, actWords = Rows * lineWords, weightWords = Lines * lineWords,
        actPer = (actWords + Threads - 1) / Threads,
        weightPer = (Matrices * weightWords + Threads - 1) / Threads
    };
    bool aok[actPer], wok[weightPer];
    uint abase[actPer], akw[actPer], adst[actPer];
    uint wbase[weightPer], wkw[weightPer], wdst[weightPer];
    uchar wm[weightPer];                       // weight matrix: 0 gate (or down), 1 up
    float av[actPer][8];
    typename F::Raw wv[weightPer];

    void init(uint tid, uint n, uint o0, uint outDim, uint inDim, uint topK, bool rowsAreTokens,
              device const int *slots) {
        for (uint i = 0; i < actPer; ++i) {
            uint w = tid + i * Threads;
            uint line = w / lineWords;
            akw[i] = 8 * (w % lineWords);
            aok[i] = w < actWords && line < n;
            uint slot = aok[i] ? uint(slots[line]) : 0;
            abase[i] = (rowsAreTokens ? slot / topK : slot) * inDim;
            adst[i] = w < actWords ? line * K + akw[i] : ~0u;
        }
        for (uint i = 0; i < weightPer; ++i) {
            uint u = tid + i * Threads;
            uint m = u / weightWords, r = u % weightWords, line = r / lineWords;
            wm[i] = uchar(m); wkw[i] = 8 * (r % lineWords);
            wok[i] = u < Matrices * weightWords && o0 + line < outDim;
            wbase[i] = (o0 + line) * inDim;
            wdst[i] = u < Matrices * weightWords ? m * Lines * K + line * K + wkw[i] : ~0u;   // in the weight region
        }
    }
    void fetch(uint k0, uint inDim, device const float *act, thread const ExpertPtrs<typename F::storage> &e,
               uint groupShift, bool down) {
        for (uint i = 0; i < actPer; ++i) {
            uint k = k0 + akw[i];
            bool ok = aok[i] && k < inDim;
            for (uint j = 0; j < 8; ++j) av[i][j] = ok ? act[abase[i] + k + j] : 0.0f;
        }
        for (uint i = 0; i < weightPer; ++i) {
            uint k = k0 + wkw[i];
            if (!wok[i] || k >= inDim) { wv[i] = typename F::Raw{}; continue; }
            // Which matrix: fixed by i when the words divide evenly among the
            // threads (then known at compile time, no runtime branch).
            uint m = weightWords % Threads == 0 ? (i * Threads) / weightWords : wm[i];
            if (down) wv[i] = F::fetch(e.down, e.downScale, wbase[i] + k, groupShift);
            else if (m == 0) wv[i] = F::fetch(e.gate, e.gateScale, wbase[i] + k, groupShift);
            else wv[i] = F::fetch(e.up, e.upScale, wbase[i] + k, groupShift);
        }
    }
    void store(threadgroup float *acts, threadgroup BT *weights) {
        for (uint i = 0; i < actPer; ++i)
            if (adst[i] != ~0u) for (uint j = 0; j < 8; ++j) acts[adst[i] + j] = av[i][j];
        for (uint i = 0; i < weightPer; ++i) {
            if (wdst[i] == ~0u) continue;
            float v[8];
            F::decode(wv[i], v);
            for (uint j = 0; j < 8; ++j) weights[wdst[i] + j] = BT(v[j]);
        }
    }
};

// h[slot, i] = silu(x[t] . gate_e[i]) * (x[t] . up_e[i]) for the tile's slots.
// Gated false (moe_up_mm_*, ungated experts): one matrix, staged from the
// gate slot (the expert table points it at the up rows), expert_glu(u, u).
// Threadgroups (indirect): (ceil(inter / kEMMOuts), tiles) x kEMMThreads.
template <typename W, bool Gated>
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
    constexpr uint M = Gated ? 2 : 1;
    constexpr uint staging = kEMMRows * kEMMK + M * kEMMOuts * kEMMK, results = M * kEMMRows * kEMMOuts;
    threadgroup float shared[staging > results ? staging : results];
    threadgroup float *As = shared, *Bs = As + kEMMRows * kEMMK;
    threadgroup float *Gs = Bs, *Us = Bs + kEMMOuts * kEMMK;
    threadgroup float *Gc = shared, *Uc = shared + kEMMRows * kEMMOuts;
    simdgroup_float8x8 g[2][2], u[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) { g[i][j] = simdgroup_float8x8(0.0f); u[i][j] = g[i][j]; }

    EmmStager<W, M> st;
    st.init(tid, n, o0, p.inter, p.hidden, p.topK, true, slotList + tile.y);
    for (uint k0 = 0; k0 < p.hidden; k0 += kEMMK) {
        st.fetch(k0, p.hidden, x, e, ctz(p.group), false);
        st.store(shared);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        emm_step(As, Gs, sg, g);
        if (Gated) emm_step(As, Us, sg, u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    emm_store(Gc, sg, g);
    if (Gated) emm_store(Uc, sg, u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kEMMRows * kEMMOuts; c += kEMMThreads) {
        uint rr = c / kEMMOuts, oo = c % kEMMOuts;
        if (rr < n && o0 + oo < p.inter) {
            float gv = Gc[c], uv = Gated ? Uc[c] : gv;
            h[uint(slotList[tile.y + rr]) * p.inter + o0 + oo] = expert_glu(e, o0 + oo, gv, uv, p);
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
    for (uint k0 = 0; k0 < p.inter; k0 += kEMMK) {
        st.fetch(k0, p.inter, h, e, ctz(p.group), true);
        st.store(shared);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        emm_step(As, Bs, sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    emm_store(Cs, sg, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kEMMRows * kEMMOuts; c += kEMMThreads) {
        uint rr = c / kEMMOuts, oo = c % kEMMOuts;
        if (rr < n && o0 + oo < p.hidden) y[uint(slotList[tile.y + rr]) * p.hidden + o0 + oo] = expert_down(e, o0 + oo, Cs[c]);
    }
}

// ---- thin tiles: few tokens per expert ---------------------------------------------
//
// kETRows (16) slots x 64 (gate_up) or 128 (down) outputs; 4 simdgroups,
// each 16 rows x 32 outputs of one matrix (gate_up: simdgroups 0-1 gate,
// 2-3 up), so each staged a / b fragment feeds 4 / 2 products (the default
// tile's 16 x 16 per simdgroup: 2 each). For experts with about 16 tokens
// a chunk (Qwen4: 512 tokens x top-8 / 256 experts) the default 32-row
// tile is half empty. Every output is the same products in the same k
// order as in the default tile, so the results are bit-identical
// (MoEFFN tests); the host picks the shape (performance.expertThinBelow).
// Weights are staged as float (k slices of 16), or for int4 experts whose
// scales make every value exact in half (MoEWeights.halfExactScales) as
// half (slices of 32 in about the same memory), multiplied as float x half
// into float: the same products. Measured on M1 Pro, Qwen4 MoE prefill per
// layer: default tiles 24.0 ms, thin 22.1, thin with half staging 20.6
// (float slices of 8: 34; of 32: 25, twice the memory per threadgroup).

#define kETRows 16u
#define kETThreads 128u
#define kETSubOuts 32u   // outputs per simdgroup
template <typename BT> struct EtSlice { enum : uint { k = sizeof(BT) == 2 ? 32 : 16 }; };

// acc (16 x 32) += A (16 x K) . B[o .. o + 32]^T over the staged slice.
template <typename BT>
static inline void et_step(threadgroup const float *As, threadgroup const BT *Bs, uint o,
                           thread simdgroup_float8x8 (&acc)[2][4]) {
    constexpr uint K = EtSlice<BT>::k;
    for (uint kk = 0; kk < K; kk += 8) {
        simdgroup_float8x8 a[2];
        simdgroup_matrix<BT, 8, 8> b[4];
        for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], As, K, ulong2(kk, 8 * i));
        for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Bs, K, ulong2(kk, o + 8 * j), true);
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}
static inline void et_store(threadgroup float *Cs, uint stride, uint o, thread simdgroup_float8x8 (&acc)[2][4]) {
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], Cs, stride, ulong2(o + 8 * j, 8 * i));
}

// As moe_gate_up_mm. Threadgroups (indirect): (ceil(inter / 64), tiles) x kETThreads.
// Gated false (moe_up_thin*): one matrix (the gate slot, pointing at the up
// rows), 4 simdgroups x 32 = 128 outputs as moe_down_thin, expert_glu(u, u).
template <typename W, typename BT, bool Gated>
kernel void moe_gate_up_thin(device const float *x                                  [[buffer(0)]],
                             device const ExpertPtrs<typename W::storage> *experts  [[buffer(1)]],
                             device const int *slotList                             [[buffer(2)]],
                             device const uint4 *tiles                              [[buffer(3)]],
                             device float *h                                        [[buffer(4)]],
                             constant ExpertParams &p                               [[buffer(5)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint tid   [[thread_index_in_threadgroup]],
                             uint sg    [[simdgroup_index_in_threadgroup]])
{
    constexpr uint M = Gated ? 2 : 1;
    constexpr uint outs = (4 / M) * kETSubOuts;
    uint4 tile = tiles[tg.y];
    ExpertPtrs<typename W::storage> e = experts[tile.x];
    if (e.gate == nullptr) return;
    uint n = tile.z, o0 = tg.x * outs;
    constexpr uint K = EtSlice<BT>::k;
    constexpr uint staging = kETRows * K + M * outs * K * sizeof(BT) / 4, results = M * kETRows * outs;   // floats
    threadgroup float shared[staging > results ? staging : results];
    threadgroup float *As = shared;
    threadgroup BT *Bs = (threadgroup BT *)(As + kETRows * K);
    threadgroup BT *Ms = Gated ? Bs + (sg / 2) * outs * K : Bs;   // this simdgroup's matrix: gate or up
    threadgroup float *Gc = shared, *Uc = shared + kETRows * outs;
    uint so = Gated ? (sg % 2) * kETSubOuts : sg * kETSubOuts;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    EtStager<W, M, kETRows, outs, kETThreads, K, BT> st;
    st.init(tid, n, o0, p.inter, p.hidden, p.topK, true, slotList + tile.y);
    for (uint k0 = 0; k0 < p.hidden; k0 += K) {
        st.fetch(k0, p.hidden, x, e, ctz(p.group), false);
        st.store(As, Bs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        et_step(As, Ms, so, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    et_store(Gated && sg >= 2 ? Uc : Gc, outs, so, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kETRows * outs; c += kETThreads) {
        uint rr = c / outs, oo = c % outs;
        if (rr < n && o0 + oo < p.inter) {
            float gv = Gc[c], uv = Gated ? Uc[c] : gv;
            h[uint(slotList[tile.y + rr]) * p.inter + o0 + oo] = expert_glu(e, o0 + oo, gv, uv, p);
        }
    }
}

// As moe_down_mm. Threadgroups (indirect): (ceil(hidden / 128), tiles) x kETThreads.
template <typename W, typename BT>
kernel void moe_down_thin(device const float *h                                    [[buffer(0)]],
                          device const ExpertPtrs<typename W::storage> *experts    [[buffer(1)]],
                          device const int *slotList                               [[buffer(2)]],
                          device const uint4 *tiles                                [[buffer(3)]],
                          device float *y                                          [[buffer(4)]],
                          constant ExpertParams &p                                 [[buffer(5)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]],
                          uint sg    [[simdgroup_index_in_threadgroup]])
{
    constexpr uint outs = 4 * kETSubOuts;
    uint4 tile = tiles[tg.y];
    ExpertPtrs<typename W::storage> e = experts[tile.x];
    uint n = tile.z, o0 = tg.x * outs;
    if (e.down == nullptr) {
        for (uint c = tid; c < kETRows * outs; c += kETThreads) {
            uint rr = c / outs, oo = c % outs;
            if (rr < n && o0 + oo < p.hidden) y[uint(slotList[tile.y + rr]) * p.hidden + o0 + oo] = 0.0f;
        }
        return;
    }
    constexpr uint K = EtSlice<BT>::k;
    constexpr uint staging = kETRows * K + outs * K * sizeof(BT) / 4, results = kETRows * outs;   // floats
    threadgroup float shared[staging > results ? staging : results];
    threadgroup float *As = shared, *Cs = shared;
    threadgroup BT *Bs = (threadgroup BT *)(As + kETRows * K);
    uint so = sg * kETSubOuts;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    EtStager<W, 1, kETRows, outs, kETThreads, K, BT> st;
    st.init(tid, n, o0, p.hidden, p.inter, p.topK, false, slotList + tile.y);
    for (uint k0 = 0; k0 < p.inter; k0 += K) {
        st.fetch(k0, p.inter, h, e, ctz(p.group), true);
        st.store(As, Bs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        et_step(As, Bs, so, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    et_store(Cs, outs, so, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < kETRows * outs; c += kETThreads) {
        uint rr = c / outs, oo = c % outs;
        if (rr < n && o0 + oo < p.hidden) y[uint(slotList[tile.y + rr]) * p.hidden + o0 + oo] = expert_down(e, o0 + oo, Cs[c]);
    }
}

#define INSTANTIATE_MM(SUFFIX, W, T)                                                             \
template [[host_name("moe_gate_up_mm_" SUFFIX)]] kernel void moe_gate_up_mm<W, true>(            \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);                                 \
template [[host_name("moe_up_mm_" SUFFIX)]] kernel void moe_gate_up_mm<W, false>(                \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);                                 \
template [[host_name("moe_down_mm_" SUFFIX)]] kernel void moe_down_mm<W>(                        \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);

#define INSTANTIATE_THIN(SUFFIX, W, T, BT)                                                        \
template [[host_name("moe_gate_up_" SUFFIX)]] kernel void moe_gate_up_thin<W, BT, true>(          \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);                                 \
template [[host_name("moe_up_" SUFFIX)]] kernel void moe_gate_up_thin<W, BT, false>(              \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);                                 \
template [[host_name("moe_down_" SUFFIX)]] kernel void moe_down_thin<W, BT>(                      \
    device const float *, device const ExpertPtrs<T> *, device const int *, device const uint4 *, \
    device float *, constant ExpertParams &, uint2, uint, uint);

INSTANTIATE_MM("f32", Load8F32, float)
INSTANTIATE_MM("bf16", Load8BF16, ushort)
INSTANTIATE_MM("int4", Load8Int4, uint)
INSTANTIATE_THIN("thin_f32", Load8F32, float, float)
INSTANTIATE_THIN("thin_bf16", Load8BF16, ushort, float)
INSTANTIATE_THIN("thin_int4", Load8Int4, uint, float)
INSTANTIATE_MM("fp4", Load8FP4, uint)
INSTANTIATE_THIN("thin_fp4", Load8FP4, uint, float)
INSTANTIATE_THIN("thinh_int4", Load8Int4, uint, half)   // half staging: exact int4 scales only
