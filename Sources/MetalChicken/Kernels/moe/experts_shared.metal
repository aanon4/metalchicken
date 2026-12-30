#include "../include/moe_fast.h"

// ---- decode: tokens that chose the same expert read its weights together ------------
//
// moe/experts_fast reads an expert's weights once for every token that chose it.
// The tokens of one text choose alike (Qwen4 on code: 32 tokens make 256
// choices per layer of 92 experts), so in longer checks of drafts half of the reading
// is repeated. Here a tile is an expert and up to 4 of its slots: a simdgroup
// loads each word of weights once and multiplies it with every slot's row. The
// arithmetic of a row is moe_gate_up_fast's and moe_down_fast's (each word's sum
// in order, times its scale, added to the lane's; then simd_sum), so its bits are too.
// Used where the tuning says so (`performance.expertSharedFrom`): for few
// tokens finding the tiles costs more than it saves.
//
// Tiles of up to 8 slots were slower (spills, presumably), as were gate / up with 1
// output per simdgroup. On the matrix units (include/decode.h) 32 rows were
// no faster and one 30% slower.

constant uint kSharedRows = 4;      // slots per tile (SharedExperts.swift has these two as well)
constant uint kSharedPass = 256;    // slots a threadgroup sorts into tiles

struct SharedTile { uint expert, rows; int slots[kSharedRows]; };
struct SharedParams { uint slots, groups; };   // slots of all passes; threadgroups of a product's launch

// tiles[pass * kSharedPass ...]: the tiles of slots pass * kSharedPass ..., by expert, slots in order;
// counts[pass] of them. Threadgroups: passes x kSharedPass.
kernel void moe_shared_tiles(device const int *indices     [[buffer(0)]],
                             device SharedTile *tiles      [[buffer(1)]],
                             device uint *counts           [[buffer(2)]],
                             constant SharedParams &p      [[buffer(3)]],
                             uint pass [[threadgroup_position_in_grid]],
                             uint s    [[thread_index_in_threadgroup]])
{
    threadgroup ushort expert[kSharedPass], rank[kSharedPass];   // rank: earlier slots of the same expert
    uint first = pass * kSharedPass, slots = min(p.slots - first, kSharedPass);
    bool mine = s < slots;
    ushort e = mine ? ushort(indices[first + s]) : 0, r = 0;
    if (mine) expert[s] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; mine && j < s; ++j) r += expert[j] == e;
    if (mine) rank[s] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!mine) return;
    // A tile's first slot leads it; tiles go by expert, then by their leaders.
    uint upTo = 0, all = 0, rows = 0;
    for (uint j = 0; j < slots; ++j) {
        bool leads = rank[j] % kSharedRows == 0;
        all += leads;
        upTo += leads && (expert[j] < e || (expert[j] == e && j <= s));
        rows += expert[j] == e && rank[j] / kSharedRows == r / kSharedRows;
    }
    if (s == 0) counts[pass] = all;
    device SharedTile &t = tiles[first + upTo - 1];
    t.slots[r % kSharedRows] = int(first + s);
    if (r % kSharedRows == 0) { t.expert = e; t.rows = rows; }
}

// acc[c][r] = row r of x (x[r], `words` words of 8) . row at[c] of matrix c, as moe_gate_up_fast's
// lanes add it up. All words are loaded before the first product.
template <uint N, uint R>
static inline void shared_products(device const uint *const thread *w, device const ushort *const thread *s, thread const uint *at,
                                   device const float *const thread *x, uint words, uint groupShift, uint lane, thread float (*acc)[R])
{
    #pragma clang loop unroll(full)
    for (uint c = 0; c < N; ++c) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) acc[c][r] = 0.0f;
    }
    for (uint k = lane; k < words; k += 32) {
        float4 q[N][2], v[R][2];
        float scale[N], a[N][R];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < N; ++c) {
            uint word = w[c][(at[c] >> 3) + k];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) q[c][j / 4][j % 4] = int4_value(word, j);
            scale[c] = bf16(s[c][(at[c] + 8 * k) >> groupShift]);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) a[c][r] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            device const packed_float4 *u = (device const packed_float4 *)(x[r] + 8 * k);
            v[r][0] = u[0]; v[r][1] = u[1];
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                #pragma clang loop unroll(full)
                for (uint c = 0; c < N; ++c) a[c][r] = fma(q[c][j / 4][j % 4], v[r][j / 4][j % 4], a[c][r]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint c = 0; c < N; ++c) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) { float t = a[c][r] * scale[c]; acc[c][r] += t; }
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0; c < N; ++c) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) acc[c][r] = simd_sum(acc[c][r]);
    }
}

// Units i ... i + OUTS - 1 of h (or outputs of y) for a tile of R slots.
template <uint OUTS, uint R>
static inline void shared_gate_up(device const float *x, ExpertPtrs<uint> e, device const int *slots, device float *h,
                                  constant ExpertParams &p, uint i, uint lane)
{
    device const float *rows[R];
    device const uint *w[2 * OUTS];
    device const ushort *s[2 * OUTS];
    uint at[2 * OUTS];
    float a[2 * OUTS][R];
    for (uint r = 0; r < R; ++r) rows[r] = x + uint(slots[r]) / p.topK * p.hidden;
    for (uint c = 0; c < OUTS; ++c) {
        w[2 * c] = e.gate; w[2 * c + 1] = e.up;
        s[2 * c] = e.gateScale; s[2 * c + 1] = e.upScale;
        at[2 * c] = at[2 * c + 1] = (i + c) * p.hidden;
    }
    shared_products<2 * OUTS, R>(w, s, at, rows, p.hidden / 8, ctz(p.group), lane, a);
    if (lane != 0) return;
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < OUTS; ++c)
            h[uint(slots[r]) * p.inter + i + c] = expert_glu(e, i + c, a[2 * c][r], a[2 * c + 1][r], p);
}

template <uint OUTS, uint R>
static inline void shared_down(device const float *h, ExpertPtrs<uint> e, device const int *slots, device float *y,
                               constant ExpertParams &p, uint o, uint lane)
{
    device const float *rows[R];
    device const uint *w[OUTS];
    device const ushort *s[OUTS];
    uint at[OUTS];
    float a[OUTS][R];
    for (uint r = 0; r < R; ++r) rows[r] = h + uint(slots[r]) * p.inter;
    for (uint c = 0; c < OUTS; ++c) { w[c] = e.down; s[c] = e.downScale; at[c] = (o + c) * p.inter; }
    shared_products<OUTS, R>(w, s, at, rows, p.inter / 8, ctz(p.group), lane, a);
    if (lane != 0) return;
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < OUTS; ++c) y[uint(slots[r]) * p.hidden + o + c] = expert_down(e, o + c, a[c][r]);
}

// The products of one pass (tiles and count: its own). A simdgroup computes OUTS outputs of a tile.
// The launch has p.groups threadgroups, however many tiles there turn out to be: each
// takes every p.groups-th piece of work (an indirect launch would not be allowed
// beside others, `Engine/Overlap.swift`). Threadgroups: p.groups x 128.
template <uint OUTS, bool Down>
kernel void moe_shared_product(device const float *x                   [[buffer(0)]],
                               device const ExpertPtrs<uint> *experts  [[buffer(1)]],
                               device const SharedTile *tiles          [[buffer(2)]],
                               device float *out                       [[buffer(3)]],
                               constant ExpertParams &p                [[buffer(4)]],
                               constant SharedParams &d                [[buffer(5)]],
                               device const uint *count                [[buffer(6)]],
                               uint tg    [[threadgroup_position_in_grid]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint sgs   [[simdgroups_per_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint dim = Down ? p.hidden : p.inter, perTile = dim / (OUTS * sgs), work = perTile * *count;
    for (uint i = tg; i < work; i += d.groups) {
        device const SharedTile &t = tiles[i / perTile];
        uint o = (i % perTile * sgs + sg) * OUTS;
        ExpertPtrs<uint> e = experts[t.expert];
        if (e.gate == nullptr) {   // not owned
            for (uint r = 0; r < t.rows; ++r) if (lane < OUTS) out[uint(t.slots[r]) * dim + o + lane] = 0.0f;
            continue;
        }
#define SHARED_ROWS(R) if (Down) shared_down<OUTS, R>(x, e, t.slots, out, p, o, lane); else shared_gate_up<OUTS, R>(x, e, t.slots, out, p, o, lane); break;
        switch (t.rows) {
            case 1: SHARED_ROWS(1)
            case 2: SHARED_ROWS(2)
            case 3: SHARED_ROWS(3)
            default: SHARED_ROWS(4)
        }
#undef SHARED_ROWS
    }
}

#define INSTANTIATE_SHARED(NAME, OUTS, DOWN)                                                            \
template [[host_name(NAME)]] kernel void moe_shared_product<OUTS, DOWN>(                                \
    device const float *, device const ExpertPtrs<uint> *, device const SharedTile *, device float *,   \
    constant ExpertParams &, constant SharedParams &, device const uint *, uint, uint, uint, uint);

INSTANTIATE_SHARED("moe_gate_up_shared_int4", 2, false)
INSTANTIATE_SHARED("moe_down_shared_int4", 4, true)
