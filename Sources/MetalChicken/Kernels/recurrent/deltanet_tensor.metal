// Sums may be regrouped by the compiler (Metal's default is more; infinities
// and NaNs still count): 5% faster on M5 Max. The same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/lanes.h"
#include "../include/recurrent.h"

// ---- Gated DeltaNet recurrence on the neural accelerators (prefill) ---------------------
//
// The recurrence of deltanet_recurrent for blocks of kDTBlock tokens at once
// (numerics.deltaNetKernels tensor). With S the state before a block (rows:
// value dims), r_t = v_t - G_t S k_t the token's value less what the old state
// answers, G_t the decay from the block's start to t and D[t, s] that from s to
// t, the values written are u_t = sum over r <= t of L[t, r] r_r, where
//   L[t, r] = beta_t ([t = r] - sum over s < t of D[t, s] (k_t . k_s) L[s, r])
// and so, with M[t, r] = sum over s <= t of D[t, s] (q_t . k_s) L[s, r],
//   o_t = G_t S q_t + sum of M[t, r] r_r,   S' = G_end S + sum of D[end, s] u_s k_s.
// deltanet_tensor_prep works out L (times D[end, s]) and M, 16 x 16 each, for
// all blocks at once; deltanet_tensor_scan walks the blocks in order, 16 state
// rows per simdgroup, in three products: S [K | Q]^T, r [L | M], S += U K.
//
// 16-bit operands as everywhere (include/tensor.h), rows and coefficients
// scaled by powers of two. The state itself stays float32 in the registers.
// XT_HALVES 1 rounds every operand to 11 bits: keys and queries once, before
// anything reads them, so the coefficients belong to the rounded keys.
// Blocks start at the chunk's first token. Requires kDim 64 or 128,
// vDim % 16 == 0, vHeads % kHeads == 0 and the registers of include/lanes.h.

constant constexpr uint kDTBlock = 16;   // tokens (Ops.deltaNetTensorBlock)

// Per (block, value head).
struct DTSolution {
    float decay[kDTBlock];                       // G_t
    float unscale[2 * kDTBlock];                 // of a coefficient column
    half w[kXTHalves][kDTBlock][2 * kDTBlock];   // [r][L of t | M of t]
};

// Per (block, key head): [halves][keys, then queries][kDim].
static inline ulong dt_keys_at(uint block, uint head, constant DeltaParams &p) {
    return (ulong(block) * p.kHeads + head) * kXTHalves * 2 * kDTBlock * p.kDim;
}

// Convolved values as causal_conv_silu computes them, from the projections'
// rows and the kDTTaps - 1 rows before them.
constant constexpr uint kDTTaps = 4;
template <typename L, uint N>
struct DTConv {
    device const float *x, *history;
    uint channels;
    vec<float, N> w[kDTTaps];
    DTConv(device const float *x_, device const float *history_, device const typename L::storage *weights,
           uint channels_, uint c) : x(x_ + c), history(history_ + c), channels(channels_) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < kDTTaps; ++j)
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) w[j][i] = L::load(weights, (c + i) * kDTTaps + j);
    }
    vec<float, N> row(int t) const thread {
        return *(device const vec<float, N> *)(t >= 0 ? x + ulong(t) * channels
                                                      : history + uint(int(kDTTaps) - 1 + t) * channels);
    }
    vec<float, N> at(uint t) const thread {
        vec<float, N> a = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < kDTTaps; ++j) a += w[j] * row(int(t + j) - int(kDTTaps - 1));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) a[i] = silu_f(a[i]);
        return a;
    }
};

// FUSED: x is the projections' q | k | v rows, before the convolution and the
// norms of q and k (deltanet_qk_norm); else those are done: x = q, x1 = k.
// Threadgroups: (blocks, kHeads) x 128.
template <uint KDIM, typename L, bool FUSED>
kernel void deltanet_tensor_prep(device const float *x          [[buffer(0)]],
                                 device const float *x1         [[buffer(1)]],   // FUSED: the rows before
                                 device const float *beta       [[buffer(2)]],
                                 device const float *decay      [[buffer(3)]],
                                 device half *keys              [[buffer(4)]],
                                 device DTSolution *solutions   [[buffer(5)]],
                                 constant DeltaParams &p        [[buffer(6)]],
                                 device const typename L::storage *weights [[buffer(7)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint sg    [[simdgroup_index_in_threadgroup]],
                                 uint lane  [[thread_index_in_simdgroup]])
{
    constexpr uint C = kDTBlock;
    threadgroup float dots[2][C][C];         // k_t . k_s, q_t . k_s
    threadgroup float decayed[4][2][C][C];   // times D[t, s]; 0 for s > t
    uint first = tg.x * C, ratio = p.vHeads / p.kHeads;
    device half *out = keys + dt_keys_at(tg.x, tg.y, p);
    constexpr uint N = KDIM / 32;
    typedef vec<float, N> Values;
    typedef vec<half, N> Halves;
    #pragma clang loop unroll(full)
    for (uint part = 0; part < 2; ++part) {              // keys, queries
        uint c = tg.y * KDIM + lane * N;
        DTConv<L, N> conv(x, x1, weights, p.convDim, FUSED && part == 0 ? p.kHeads * KDIM + c : c);
        #pragma clang loop unroll(full)
        for (uint i = sg; i < C; i += 4) {
            uint t = first + i;
            Values v = 0.0f;
            if (t < p.tokens) {
                if (FUSED) {
                    v = conv.at(t);
                    v = v * rsqrt(simd_sum(dot(v, v)) + 1e-6f);
                    if (part == 1) v *= rsqrt(float(KDIM));
                } else {
                    v = *(device const Values *)((part == 0 ? x1 : x) + ulong(t) * p.kHeads * KDIM + c);
                }
            }
            Halves hi = Halves(v);
            device Halves *to = (device Halves *)(out + (part * C + i) * KDIM) + lane;
            *to = hi;
            if (kXTHalves == 2) to[2 * C * 32] = Halves(v - Values(hi));
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (sg < 2) {
        typedef tensor<device half, extents<int, KDIM, C>, tensor_inline> Rows;
        matmul2d<matmul2d_descriptor(C, C, KDIM, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> op;
        auto rows = [&](uint half_, uint part) {
            return Rows(out + (half_ * 2 + part) * C * KDIM, extents<int, KDIM, C>());
        };
        auto a = rows(0, sg), b = rows(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<Rows, Rows, float>();
        xt_clear(acc);
        if (kXTHalves == 2) {
            auto al = rows(1, sg), bl = rows(1, 0);
            op.run(al, b, acc);
            op.run(a, bl, acc);
        }
        op.run(a, b, acc);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto at = acc.get_multidimensional_index(i);
            dots[sg][at[1]][at[0]] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint hh = sg; hh < ratio; hh += 4) {
        uint h = tg.y * ratio + hh, part = lane / C, t0 = lane % C;
        device DTSolution &sol = solutions[ulong(tg.x) * p.vHeads + h];
        // Tokens past the chunk neither decay nor write.
        bool live = lane < C && first + lane < p.tokens;
        ulong gate = ulong(first + lane) * p.vHeads + h;
        float d = live ? decay[gate] : 1.0f, b = live ? beta[gate] : 0.0f;
        float g = 1.0f, mine = 1.0f, since = 1.0f, last = 1.0f;
        float4 toEnd[C / 4];
        threadgroup float (&w)[2][C][C] = decayed[sg];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < C; ++t) {
            g *= simd_broadcast(d, ushort(t));
            if (lane == t) mine = g;
        }
        if (lane < C) sol.decay[lane] = mine;
        #pragma clang loop unroll(full)
        for (int s = C - 1; s >= 0; --s) {
            float ds = simd_broadcast(d, ushort(s));
            w[part][t0][s] = uint(s) <= t0 ? dots[part][t0][s] * since : 0.0f;
            since = uint(s) <= t0 ? since * ds : since;
            toEnd[s / 4][s % 4] = last;
            last *= ds;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Lane r < C: column r of L, then of M.
        float4 l[C / 4], c[2 * C / 4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < C / 4; ++i) l[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < C; ++t) {
            threadgroup const float4 *a = (threadgroup const float4 *)w[0][t];
            float old = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; 4 * i < t; ++i) old += dot(a[i], l[i]);
            l[t / 4][t % 4] = simd_broadcast(b, ushort(t)) * ((lane == t ? 1.0f : 0.0f) - old);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < C; ++t) {
            threadgroup const float4 *a = (threadgroup const float4 *)w[1][t];
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; 4 * i <= t; ++i) sum += dot(a[i], l[i]);
            c[C / 4 + t / 4][t % 4] = sum;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < C / 4; ++i) c[i] = l[i] * toEnd[i];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2 * C / 4; ++i) {
            float4 most = simd_max(lane < C ? abs(c[i]) : float4(0.0f)), scale;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) scale[j] = xt_scale(most[j], 14);
            if (lane == 0) ((device float4 *)sol.unscale)[i] = 1.0f / scale;
            if (lane >= C) continue;
            float4 v = c[i] * scale;
            half4 hi = half4(v);
            ((device half4 *)sol.w[0][lane])[i] = hi;
            if (kXTHalves == 2) ((device half4 *)sol.w[1][lane])[i] = half4(v - float4(hi));
        }
    }
}

// Four consecutive elements of a cooperative tensor.
template <typename T, typename V>
static inline void dt_put(thread T &c, ushort e, V v) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) c[e + i] = v[i];
}
template <typename T>
static inline float4 dt_get(thread T &c, ushort e) { return float4(c[e], c[e + 1], c[e + 2], c[e + 3]); }

static inline float dt_largest(float4 v) { v = abs(v); return max(max(v.x, v.y), max(v.z, v.w)); }
// Over the four lanes that hold a row.
static inline float2 dt_row_max(float2 m) { m = max(m, simd_shuffle_xor(m, 1)); return max(m, simd_shuffle_xor(m, 8)); }
// xt_scale(m, 14) of both; magnitudes under 2^-111 count as that.
static inline float2 dt_scale(float2 m) {
    uint2 e = clamp(as_type<uint2>(m) >> 23, uint2(16), uint2(254));
    return as_type<float2>((uint2(268) - e) << 23);
}

typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> DTOp;
typedef tensor<device half, extents<int, 16, 32>, tensor_inline> DTSteps;      // k x outputs (transposed)
typedef tensor<device half, extents<int, 32, 16>, tensor_inline> DTColumns;    // outputs x k
typedef decltype(metal::declval<thread DTOp &>().template get_left_input_cooperative_tensor<half, half, float>()) DTRows;
typedef decltype(metal::declval<thread DTOp &>().template get_destination_cooperative_tensor<DTRows, DTColumns, float>()) DTAcc;
typedef decltype(metal::declval<thread LaneOp &>().template get_destination_cooperative_tensor<LaneRows, DTSteps, float>()) DTReads;

// acc += (two rows of four values, scaled) x right(half), for each pair of halves.
template <typename Op, typename Rows, typename Right, typename Acc>
static inline void dt_products(thread Op &op, thread Rows &left, float4 v0, float4 v1, Right right, thread Acc &acc) {
    half4 h0 = half4(v0), h1 = half4(v1);
    auto hi = right(0);
    if (kXTHalves == 2) {
        dt_put(left, 0, half4(v0 - float4(h0)));
        dt_put(left, 4, half4(v1 - float4(h1)));
        op.run(left, hi, acc);
    }
    dt_put(left, 0, h0);
    dt_put(left, 4, h1);
    if (kXTHalves == 2) {
        auto lo = right(1);
        op.run(left, lo, acc);
    }
    op.run(left, hi, acc);
}

// FUSED: x as above; else its v part is convolved. Threadgroups: (vDim / 16, vHeads) x 64. Each simdgroup holds half of the key
// columns, in KDIM / 64 accumulators.
template <uint KDIM, typename L, bool FUSED>
kernel void deltanet_tensor_scan(device const float *x                [[buffer(0)]],
                                 device half *keys                    [[buffer(1)]],
                                 device DTSolution *solutions         [[buffer(2)]],
                                 device const float *stateIn          [[buffer(3)]],
                                 device float *stateOut               [[buffer(4)]],
                                 device float *core                   [[buffer(5)]],
                                 constant DeltaParams &p              [[buffer(6)]],
                                 device const typename L::storage *weights [[buffer(7)]],
                                 device const float *history          [[buffer(8)]],
                                 uint2 tg    [[threadgroup_position_in_grid]],
                                 ushort sg   [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint C = kDTBlock;
    // What a simdgroup tells the other: its columns' share of S K^T and S Q^T
    // and, for 8 of the rows, the values. By turns, as the other may still
    // read a block's while this one writes the next.
    threadgroup float4 told[2][2][32][5];
    uint column0 = sg * (KDIM / 2);
    uint h = tg.y, ratio = p.vHeads / p.kHeads;
    ushort2 at = lane_at(lane);
    uint row0 = tg.x * 16 + at.y;                           // this lane's rows: row0, row0 + 8
    DTConv<L, 1> values(x, history, weights, p.convDim, 2 * p.kHeads * KDIM + h * p.vDim + row0 + 8 * sg);
    LaneOp read;
    DTOp write;
    auto readRows = read.template get_left_input_cooperative_tensor<half, half, float>();
    auto writeRows = write.template get_left_input_cooperative_tensor<half, half, float>();
    DTAcc s0, s1;                                           // state columns column0 + 32 g ..
    auto each = [&](auto fn) __attribute__((always_inline)) {
        fn(ushort(0), s0);
        if (KDIM == 128) fn(ushort(1), s1);
    };
    auto cell = [&](ushort g, ushort c, ushort r) {
        return (ulong(h) * p.vDim + row0 + 8 * r) * KDIM + column0 + 32 * g + 16 * c + at.x;
    };
    each([&](ushort g, thread DTAcc &s) __attribute__((always_inline)) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) dt_put(s, 4 * i, *(device const float4 *)(stateIn + cell(g, i / 2, i % 2)));
    });
    float2 unit = 1.0f;                                     // the state is s * unit
    for (uint first = 0, block = 0; first < p.tokens; first += C, ++block) {
        device DTSolution &sol = solutions[ulong(block) * p.vHeads + h];
        device half *kq = keys + dt_keys_at(block, h / ratio, p);
        // S [K | Q]^T
        float2 most = 0.0f;
        each([&](ushort, thread DTAcc &s) __attribute__((always_inline)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; ++i) most[i % 2] = max(most[i % 2], dt_largest(dt_get(s, 4 * i)));
        });
        most = dt_row_max(most);
        float2 scale = dt_scale(most);
        DTReads reads;
        xt_clear(reads);
        each([&](ushort g, thread DTAcc &s) __attribute__((always_inline)) {
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < 2; ++c)
                dt_products(read, readRows, dt_get(s, 8 * c) * scale.x, dt_get(s, 8 * c + 4) * scale.y, [&](uint half_) {
                    return DTSteps(kq + half_ * 2 * C * KDIM + column0 + 32 * g + 16 * c, extents<int, 16, 32>(),
                                   array<int, 2>{1, int(KDIM)});
                }, reads);
        });
        // r [L | M]
        float4 g = *(device const float4 *)(sol.decay + at.x);
        float2 back = unit / scale;
        float4 r[2], o[2], u[2], value = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            uint t = first + at.x + j;
            if (t < p.tokens) value[j] = FUSED ? values.at(t)[0] : values.row(t)[0];
        }
        threadgroup float4 *mine = told[block % 2][sg][lane];
        threadgroup const float4 *other = told[block % 2][1 - sg][lane];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            mine[i] = r[i] = dt_get(reads, 4 * i) * back[i];
            mine[2 + i] = o[i] = dt_get(reads, 8 + 4 * i) * back[i];
        }
        mine[4] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            r[i] = (i == sg ? value : other[4]) - g * (r[i] + other[i]);
            o[i] = g * (o[i] + other[2 + i]);
        }
        scale = dt_scale(dt_row_max(float2(dt_largest(r[0]), dt_largest(r[1]))));
        DTAcc y;
        xt_clear(y);
        dt_products(write, writeRows, r[0] * scale.x, r[1] * scale.y, [&](uint half_) {
            return DTColumns(&sol.w[half_][0][0], extents<int, 32, 16>());
        }, y);
        float4 un = *(device const float4 *)(sol.unscale + at.x), om = *(device const float4 *)(sol.unscale + C + at.x);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; ++i) {
            u[i] = dt_get(y, 4 * i) * un / scale[i];
            o[i] += dt_get(y, 8 + 4 * i) * om / scale[i];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                uint t = first + at.x + j;
                if (i == sg && t < p.tokens) core[(ulong(t) * p.vHeads + h) * p.vDim + row0 + 8 * i] = o[i][j];
            }
        }
        // S = G_end S + U K, both under one scale
        float end = sol.decay[C - 1];
        most = max(most * unit * end, dt_row_max(float2(dt_largest(u[0]), dt_largest(u[1]))));
        scale = dt_scale(most);
        float2 keep = end * unit * scale;
        each([&](ushort g, thread DTAcc &s) __attribute__((always_inline)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; ++i) s[i] *= keep[(i >> 2) & 1];
            dt_products(write, writeRows, u[0] * scale.x, u[1] * scale.y, [&](uint half_) {
                return DTColumns(kq + half_ * 2 * C * KDIM + column0 + 32 * g, extents<int, 32, 16>(), array<int, 2>{1, int(KDIM)});
            }, s);
        });
        unit = 1.0f / scale;
    }
    each([&](ushort g, thread DTAcc &s) __attribute__((always_inline)) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) *(device float4 *)(stateOut + cell(g, i / 2, i % 2)) = dt_get(s, 4 * i) * unit[i % 2];
    });
}

#define INSTANTIATE_DELTA_TENSOR(SUFFIX, KDIM, L, W, FUSED)                                                 \
template [[host_name("deltanet_tensor_prep_" SUFFIX)]] kernel void deltanet_tensor_prep<KDIM, L, FUSED>(    \
    device const float *, device const float *, device const float *, device const float *, device half *,  \
    device DTSolution *, constant DeltaParams &, device const W *, uint2, uint, uint);                      \
template [[host_name("deltanet_tensor_scan_" SUFFIX)]] kernel void deltanet_tensor_scan<KDIM, L, FUSED>(    \
    device const float *, device half *, device DTSolution *, device const float *, device float *,         \
    device float *, constant DeltaParams &, device const W *, device const float *, uint2, ushort, ushort);
INSTANTIATE_DELTA_TENSOR("k64", 64, LoadF32, float, false)
INSTANTIATE_DELTA_TENSOR("k64_conv_f32", 64, LoadF32, float, true)
INSTANTIATE_DELTA_TENSOR("k64_conv_bf16", 64, LoadBF16, ushort, true)
INSTANTIATE_DELTA_TENSOR("k128", 128, LoadF32, float, false)
INSTANTIATE_DELTA_TENSOR("k128_conv_f32", 128, LoadF32, float, true)
INSTANTIATE_DELTA_TENSOR("k128_conv_bf16", 128, LoadBF16, ushort, true)
