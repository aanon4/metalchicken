// Sums may be regrouped by the compiler (Metal's default is more; infinities
// and NaNs still count): 5% faster on M5 Max. The same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/deltanet_tensor.h"

// The first of the two kernels of include/deltanet_tensor.h.

// Convolved values of N neighbouring channels as causal_conv_silu computes them, from the projections'
// rows (T: how they are stored) and the kDTTaps - 1 rows before them.
constant constexpr uint kDTTaps = 4;
template <typename T, typename L, uint N>
struct DTConv {
    device const T *x;
    device const float *history;
    uint channels, tokens;
    vec<float, N> w[kDTTaps];
    DTConv(device const T *x_, device const float *history_, device const typename L::storage *weights,
           uint channels_, uint tokens_, uint c) : x(x_ + c), history(history_ + c), channels(channels_), tokens(tokens_) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < kDTTaps; ++j)
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) w[j][i] = L::load(weights, (c + i) * kDTTaps + j);
    }
    vec<float, N> row(int t) const thread {
        if (t >= int(tokens)) return 0.0f;
        if (t >= 0) return vec<float, N>(*(device const vec<T, N> *)(x + ulong(t) * channels));
        return *(device const vec<float, N> *)(history + uint(int(kDTTaps) - 1 + t) * channels);
    }
    // Of tokens t .. t + 3; those past the chunk 0.
    void four(uint t, thread vec<float, N> (&to)[4]) const thread {
        vec<float, N> rows[kDTTaps + 3];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < kDTTaps + 3; ++j) rows[j] = row(int(t + j) - int(kDTTaps - 1));
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 4; ++n) {
            vec<float, N> a = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < kDTTaps; ++j) a += w[j] * rows[n + j];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) a[i] = silu_f(a[i]);
            to[n] = t + n < tokens ? a : 0.0f;
        }
    }
};

// FUSED: x is the projections' q | k | v rows, before the convolution and the
// norms of q and k (deltanet_qk_norm); else those are done: x = q, x1 = k, and the scan reads the values itself.
// Threadgroups: (blocks, kHeads) x 128.
template <uint KDIM, typename T, typename L, bool FUSED>
kernel void deltanet_tensor_prep(device const T *x              [[buffer(0)]],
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
    threadgroup float decayed[2][2][C][C];   // times D[t, s]; 0 for s > t (more simdgroups: fewer threadgroups fit a core)
    uint first = tg.x * C, ratio = p.vHeads / p.kHeads;
    device half *out = keys + dt_keys_at(tg.x, tg.y, p);
    constexpr uint N = KDIM / 32;
    typedef vec<float, N> Values;
    typedef vec<half, N> Halves;
    // Four tokens per simdgroup: the values, 128 at a time, each token's with a scale of their own.
    for (uint h = tg.y * ratio; FUSED && h < (tg.y + 1) * ratio; ++h) {
        device half *to = keys + dt_values_at(tg.x, h, p);
        for (uint d = lane * 4; d < (p.vDim + 127) / 128 * 128; d += 128) {
            bool live = d < p.vDim;
            float4 v[4];
            DTConv<T, L, 4>(x, x1, weights, p.convDim, p.tokens, 2 * p.kHeads * KDIM + h * p.vDim + (live ? d : 0)).four(first + 4 * sg, v);
            float4 scale;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                float4 m = abs(v[i]);
                scale[i] = xt_scale(simd_max(max(max(m.x, m.y), max(m.z, m.w))), 14);
            }
            if (d % 128 == 0) *(device float4 *)(to + kXTHalves * p.vDim * C + (d / 128 * C + 4 * sg) * 2) = 1.0f / scale;
            if (!live) continue;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                float4 a = float4(v[0][i], v[1][i], v[2][i], v[3][i]) * scale;
                half4 hi = half4(a);
                device half4 *at = (device half4 *)(to + (d + i) * C + 4 * sg);
                *at = hi;
                if (kXTHalves == 2) at[p.vDim * C / 4] = half4(a - float4(hi));
            }
        }
    }
    // Keys and queries.
    #pragma clang loop unroll(full)
    for (uint part = 0; part < 2; ++part) {
        uint c = tg.y * KDIM + lane * N, t = first + 4 * sg;
        Values v[4];
        if (FUSED) {
            DTConv<T, L, N>(x, x1, weights, p.convDim, p.tokens, part == 0 ? p.kHeads * KDIM + c : c).four(t, v);
        } else {
            device const float *from = part == 0 ? x1 : (device const float *)x;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                v[i] = t + i < p.tokens ? *(device const Values *)(from + ulong(t + i) * p.kHeads * KDIM + c) : Values(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            if (FUSED) {
                v[i] = v[i] * rsqrt(simd_sum(dot(v[i], v[i])) + 1e-6f);
                if (part == 1) v[i] *= rsqrt(float(KDIM));
            }
            Halves hi = Halves(v[i]);
            device Halves *to = (device Halves *)(out + (part * C + 4 * sg + i) * KDIM) + lane;
            *to = hi;
            if (kXTHalves == 2) to[2 * C * 32] = Halves(v[i] - Values(hi));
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
    for (uint hh = sg; sg < 2 && hh < ratio; hh += 2) {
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

#define INSTANTIATE_DELTA_PREP(SUFFIX, KDIM, T, L, W, FUSED)                                                \
template [[host_name("deltanet_tensor_prep_" SUFFIX)]] kernel void deltanet_tensor_prep<KDIM, T, L, FUSED>( \
    device const T *, device const float *, device const float *, device const float *, device half *,      \
    device DTSolution *, constant DeltaParams &, device const W *, uint2, uint, uint);
INSTANTIATE_DELTA_PREP("k64", 64, float, LoadF32, float, false)
INSTANTIATE_DELTA_PREP("k64_conv_f32", 64, float, LoadF32, float, true)
INSTANTIATE_DELTA_PREP("k64_conv_bf16", 64, float, LoadBF16, ushort, true)
INSTANTIATE_DELTA_PREP("k64_conv_f32_half", 64, half, LoadF32, float, true)
INSTANTIATE_DELTA_PREP("k64_conv_bf16_half", 64, half, LoadBF16, ushort, true)
INSTANTIATE_DELTA_PREP("k128", 128, float, LoadF32, float, false)
INSTANTIATE_DELTA_PREP("k128_conv_f32", 128, float, LoadF32, float, true)
INSTANTIATE_DELTA_PREP("k128_conv_bf16", 128, float, LoadBF16, ushort, true)
INSTANTIATE_DELTA_PREP("k128_conv_f32_half", 128, half, LoadF32, float, true)
INSTANTIATE_DELTA_PREP("k128_conv_bf16_half", 128, half, LoadBF16, ushort, true)
