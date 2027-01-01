#include "../include/moe_fast.h"

// ---- decode: tokens that chose the same expert read its weights together ------------
//
// moe/experts_fast reads an expert's weights once for every token that chose it.
// The tokens of one text choose alike (Qwen4 on code: 8 tokens make 64
// choices per layer of 30 to 37 experts, 32 tokens 256 of 92). Here a tile is an expert
// and up to 4 of its slots: a simdgroup loads each word of weights once and multiplies
// it with every slot's row. The arithmetic of a row is moe_gate_up_fast's and
// moe_down_fast's (each word's sum in order, times its scale, added to the
// lane's; then simd_sum), so its bits are too.
//
// Every slot has threadgroups; those of a slot that leads no tile return at once. So
// no launch sorts the slots first, and none is indirect (not allowed beside
// others, Engine/Overlap.swift). Finding out must be quick, then: 32 tokens have 180
// such slots of 256.
//
// Up to 8 rows what limits this is reading the weights, from 16 on also the arithmetic
// (M5 Max, 2026-12-31, Qwen4's shape, both products of a layer, us at 1 / 4 / 8 / 16 / 32
// rows): experts_fast 43 / 109 / 206 / 375 / 721, this 44 / 99 / 179 / 280 / 459, only
// reading each expert once 36 / 84 / 175 / 255 / 350. The matrix units (tiles of 4 to 8 rows
// x 32) take 49 / 108 / 190 / 289 / 413.

constant uint kSharedRows = 4;      // slots per tile; 8 were slower (spills, presumably)

struct SharedParams { uint runs; };   // outputs a simdgroup computes one after another, in OUTS

// The j-th 4-bit value of a word, less 8: 1024 + n put together from its bits, as a half
// (exact). The products are as with int4_value (load8.h), in fewer registers: 2-3% faster.
struct SharedInt4 {
    static half value(uint word, uint j) {
        ushort part = j < 4 ? ushort(word) : ushort(word >> 16);
        return as_type<half>(ushort(0x6400 | ((part >> ushort(4 * (j % 4))) & 15))) - 1032.0h;
    }
    static float scale(ushort s) { return bf16(s); }
};
// fp4_value2 (load8.h) as a half: twice the value, and half the scale.
struct SharedFP4 {
    static half value(uint word, uint j) {
        uint n = word >> (4 * j);
        half m = as_type<half>(ushort(0x6400 | ((0xC8643210u >> (4 * (n & 7))) & 15))) - 1024.0h;
        return as_type<half>(ushort(as_type<ushort>(m) | ((n & 8) << 12)));
    }
    static float scale(ushort s) { return 0.5f * bf16(s); }
};

// acc[c][r] = row r of x (x[r], `words` words of 8) . row at[c] of matrix c, as moe_gate_up_fast's
// lanes add it up. All words are loaded before the first product.
template <typename F, uint N, uint R>
static inline void shared_products(device const uint *const thread *w, device const ushort *const thread *s, thread const uint *at,
                                   device const float *const thread *x, uint words, uint groupShift, uint lane, thread float (*acc)[R])
{
    #pragma clang loop unroll(full)
    for (uint c = 0; c < N; ++c) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) acc[c][r] = 0.0f;
    }
    for (uint k = lane; k < words; k += 32) {
        half4 q[N][2];
        float4 v[R][2];
        float scale[N], a[N][R];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < N; ++c) {
            uint word = w[c][(at[c] >> 3) + k];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) q[c][j / 4][j % 4] = F::value(word, j);
            scale[c] = F::scale(s[c][(at[c] + 8 * k) >> groupShift]);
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
                for (uint c = 0; c < N; ++c) a[c][r] = fma(float(q[c][j / 4][j % 4]), v[r][j / 4][j % 4], a[c][r]);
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
template <typename F, uint OUTS, uint R>
static inline void shared_gate_up(device const float *x, ExpertPtrs<uint> e, thread const uint *slots, device float *h,
                                  constant ExpertParams &p, uint i, uint lane)
{
    device const float *rows[R];
    device const uint *w[2 * OUTS];
    device const ushort *s[2 * OUTS];
    uint at[2 * OUTS];
    float a[2 * OUTS][R];
    for (uint r = 0; r < R; ++r) rows[r] = x + slots[r] / p.topK * p.hidden;
    for (uint c = 0; c < OUTS; ++c) {
        w[2 * c] = e.gate; w[2 * c + 1] = e.up;
        s[2 * c] = e.gateScale; s[2 * c + 1] = e.upScale;
        at[2 * c] = at[2 * c + 1] = (i + c) * p.hidden;
    }
    shared_products<F, 2 * OUTS, R>(w, s, at, rows, p.hidden / 8, ctz(p.group), lane, a);
    if (lane != 0) return;
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < OUTS; ++c)
            h[slots[r] * p.inter + i + c] = expert_glu(e, i + c, a[2 * c][r], a[2 * c + 1][r], p);
}

template <typename F, uint OUTS, uint R>
static inline void shared_down(device const float *h, ExpertPtrs<uint> e, thread const uint *slots, device float *y,
                               constant ExpertParams &p, uint o, uint lane)
{
    device const float *rows[R];
    device const uint *w[OUTS];
    device const ushort *s[OUTS];
    uint at[OUTS];
    float a[OUTS][R];
    for (uint r = 0; r < R; ++r) rows[r] = h + slots[r] * p.inter;
    for (uint c = 0; c < OUTS; ++c) { w[c] = e.down; s[c] = e.downScale; at[c] = (o + c) * p.inter; }
    shared_products<F, OUTS, R>(w, s, at, rows, p.inter / 8, ctz(p.group), lane, a);
    if (lane != 0) return;
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < OUTS; ++c) y[slots[r] * p.hidden + o + c] = expert_down(e, o + c, a[c][r]);
}

// The tile that `slot` leads: it and the next slots of its expert, at most
// kSharedRows; 0 rows if an earlier slot's tile has it. By a whole simdgroup, a lane
// per token (a token chooses an expert once), so within 32 tokens.
static inline uint shared_tile(device const int *indices, uint slot, constant ExpertParams &p, uint lane, thread uint *at) {
    uint own = slot / p.topK, first = own / 32 * 32, t = first + lane, k = 0, i = 0, rows = 0;   // k: 1 + the token's slot
    int expert = indices[slot];
    if (t < p.tokens) {
        device const int *mine = indices + t * p.topK;
        if (p.topK >= 8) {      // at once: one by one the search takes twice as long
            int4 a = *(device const packed_int4 *)mine, b = *(device const packed_int4 *)(mine + 4);
            uint4 n = select(uint4(0), uint4(1, 2, 3, 4), a == expert) + select(uint4(0), uint4(5, 6, 7, 8), b == expert);
            k = n.x + n.y + n.z + n.w;
            i = 8;
        }
        for (; i < p.topK; ++i) if (mine[i] == expert) k = i + 1;
    }
    uint same = simd_or(k != 0 ? 1u << lane : 0u), earlier = (1u << (own - first)) - 1;
    if (popcount(same & earlier) % kSharedRows != 0) return 0;
    for (uint left = same & ~earlier; left != 0 && rows < kSharedRows; left &= left - 1) {
        ushort l = ctz(left);
        at[rows++] = (first + l) * p.topK + simd_shuffle(k, l) - 1;
    }
    return rows;
}

// Each simdgroup computes d.runs x OUTS outputs of a tile, one OUTS after another.
// Threadgroups: (slots, dim / (4 x runs x OUTS)) x 128.
template <typename F, uint OUTS, bool Down>
kernel void moe_shared_product(device const float *x                   [[buffer(0)]],
                               device const ExpertPtrs<uint> *experts  [[buffer(1)]],
                               device const int *indices               [[buffer(2)]],
                               device float *out                       [[buffer(3)]],
                               constant ExpertParams &p                [[buffer(4)]],
                               constant SharedParams &d                [[buffer(5)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint sgs   [[simdgroups_per_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    uint at[kSharedRows], rows = shared_tile(indices, tg.x, p, lane, at);
    if (rows == 0) return;
    uint dim = Down ? p.hidden : p.inter, from = (tg.y * sgs + sg) * d.runs * OUTS, to = min(from + d.runs * OUTS, dim);
    ExpertPtrs<uint> e = experts[indices[tg.x]];
    if (e.gate == nullptr) {   // not owned
        for (uint r = 0; r < rows; ++r) for (uint o = from + lane; o < to; o += 32) out[at[r] * dim + o] = 0.0f;
        return;
    }
#define SHARED_ROWS(R) for (uint o = from; o < to; o += OUTS) {                                                 \
        if (Down) shared_down<F, OUTS, R>(x, e, at, out, p, o, lane); else shared_gate_up<F, OUTS, R>(x, e, at, out, p, o, lane); } break;
    switch (rows) {
        case 1: SHARED_ROWS(1)
        case 2: SHARED_ROWS(2)
        case 3: SHARED_ROWS(3)
        default: SHARED_ROWS(4)
    }
#undef SHARED_ROWS
}

#define INSTANTIATE_SHARED(NAME, F, OUTS, DOWN)                                                         \
template [[host_name(NAME)]] kernel void moe_shared_product<F, OUTS, DOWN>(                                \
    device const float *, device const ExpertPtrs<uint> *, device const int *, device float *,          \
    constant ExpertParams &, constant SharedParams &, uint2, uint, uint, uint);

INSTANTIATE_SHARED("moe_gate_up_shared_int4", SharedInt4, 1, false)
INSTANTIATE_SHARED("moe_down_shared_int4", SharedInt4, 2, true)
INSTANTIATE_SHARED("moe_gate_up_shared_fp4", SharedFP4, 1, false)
INSTANTIATE_SHARED("moe_down_shared_fp4", SharedFP4, 2, true)
