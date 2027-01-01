// Sums may be regrouped by the compiler (Metal's default is more; infinities
// and NaNs still count): 5% faster on M5 Max. The same bits from run to run.
#pragma METAL fp math_mode(relaxed)
#include "../include/deltanet_tensor.h"

// The second of the two kernels of include/deltanet_tensor.h.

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

// FUSED: the values are prep's; else those of x's rows q | k | v. The outputs: T float, [tokens, vHeads, vDim]; half, by
// block, [blocks][vHeads][vDim][16 tokens], so that a lane stores four at once. Threadgroups: (vDim / 16, vHeads) x 64. Each simdgroup holds half of the key
// columns, in KDIM / 64 accumulators.
template <uint KDIM, typename T, bool FUSED>
kernel void deltanet_tensor_scan(device const float *x                [[buffer(0)]],
                                 device half *keys                    [[buffer(1)]],
                                 device DTSolution *solutions         [[buffer(2)]],
                                 device const float *stateIn          [[buffer(3)]],
                                 device float *stateOut               [[buffer(4)]],
                                 device T *core                       [[buffer(5)]],
                                 constant DeltaParams &p              [[buffer(6)]],
                                 uint2 tg    [[threadgroup_position_in_grid]],
                                 ushort sg   [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint C = kDTBlock;
    // What a simdgroup tells the other: its columns' share of S K^T and S Q^T and, for 8 of the rows, the
    // values. (Two of them by turns spare a barrier but leave room for fewer threadgroups: no faster.)
    threadgroup float4 told[2][32][5];
    uint column0 = sg * (KDIM / 2);
    uint h = tg.y, ratio = p.vHeads / p.kHeads;
    ushort2 at = lane_at(lane);
    uint row0 = tg.x * 16 + at.y;                           // this lane's rows: row0, row0 + 8
    uint own = row0 + 8 * sg;                               // the values this lane loads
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
        if (FUSED) {
            device const half *v = keys + dt_values_at(block, h, p);
            value = float4(*(device const half4 *)(v + own * C + at.x));
            if (kXTHalves == 2) value += float4(*(device const half4 *)(v + (p.vDim + own) * C + at.x));
            value *= *(device const float4 *)(v + kXTHalves * p.vDim * C + (own / 128 * C + at.x) * 2);
        } else {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                uint t = first + at.x + j;
                if (t < p.tokens) value[j] = x[ulong(t) * p.convDim + 2 * p.kHeads * KDIM + h * p.vDim + own];
            }
        }
        threadgroup float4 *mine = told[sg][lane];
        threadgroup const float4 *other = told[1 - sg][lane];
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
            if (i != sg) continue;
            if (is_same_v<T, half>) {
                *(device vec<T, 4> *)(core + ((ulong(block) * p.vHeads + h) * p.vDim + own) * C + at.x) = xt_stored<T>(o[i]);
                continue;
            }
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                uint t = first + at.x + j;
                if (t < p.tokens) core[(ulong(t) * p.vHeads + h) * p.vDim + own] = T(o[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);       // `told` has been read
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

#define INSTANTIATE_DELTA_TENSOR(SUFFIX, KDIM, T, FUSED)                                                    \
template [[host_name("deltanet_tensor_scan_" SUFFIX)]] kernel void deltanet_tensor_scan<KDIM, T, FUSED>(    \
    device const float *, device half *, device DTSolution *, device const float *, device float *,         \
    device T *, constant DeltaParams &, uint2, ushort, ushort);
INSTANTIATE_DELTA_TENSOR("k64", 64, float, false)
INSTANTIATE_DELTA_TENSOR("k64_conv", 64, float, true)
INSTANTIATE_DELTA_TENSOR("k64_conv_half", 64, half, true)
INSTANTIATE_DELTA_TENSOR("k128", 128, float, false)
INSTANTIATE_DELTA_TENSOR("k128_conv", 128, float, true)
INSTANTIATE_DELTA_TENSOR("k128_conv_half", 128, half, true)
