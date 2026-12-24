// expert_interleaved.metal
//
// Option (2): INT4 expert with a full-size K step (BK = 128) and dequantization
// overlapped with the matrix math, using ONE double buffer shared by the gate
// and up projections.
//
// Instead of staging gate and up together (which needs 4 x 16 KB for double
// buffering), the kernel alternates between them in "half-steps":
//
//   half-step:   0        1        2        3        4      ...
//   matmul:      gate k0  up k0    gate k1  up k1    gate k2 ...
//   staging:     up k0    gate k1  up k1    gate k2  up k2   ...  (the next half-step)
//
// While the simdgroups multiply one projection's tile from buffer A, threads
// unpack the next tile (the other projection, or the next K step) into buffer B.
// One barrier per half-step covers both hazards:
//   - the tile just written is complete before anyone reads it, and
//   - the tile just read is no longer in use before it is overwritten.
//
// Threadgroup memory: 2 buffers x (64 rows x 128 halves) = 32 KB. That is the
// typical per-threadgroup limit on Apple GPUs, so query the device's
// maxThreadgroupMemoryLength, and expect one threadgroup per GPU core.
//
// INT4 layout (same as expert_quant.metal):
//   data   : [N][K/2] bytes, low nibble = even k, unsigned with offset 8
//   scales : [N][K/32] bfloat
//
// Build with: -std=metal4.0     Lines marked VERIFY: confirm against Apple docs.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int HIDDEN = 7168;
constant constexpr int INTER  = 2048;

constant constexpr int TM = 64;                   // token rows per threadgroup
constant constexpr int TN = 64;                   // output columns per threadgroup
constant constexpr int BK = 128;                  // K step (Apple's suggested start)
constant constexpr int GROUP = 32;                // INT4 scale group size
constant constexpr int SIMDGROUPS = 4;
constant constexpr int THREADS = 32 * SIMDGROUPS; // 128

constant constexpr int TILE = TN * BK;            // halves per staging buffer (16 KB)
constant constexpr int GROUPS_PER_TILE = TN * (BK / GROUP);           // 256
constant constexpr int GROUPS_PER_THREAD = GROUPS_PER_TILE / THREADS; // 2

// ---------------------------------------------------------------------------
// Unpack one 64 x 128 weight tile (rows col0.., inputs k..k+127) into tg.
// Each thread unpacks 2 groups of 32 weights; neighbouring threads take
// neighbouring groups, so reads from device memory are contiguous.
// ---------------------------------------------------------------------------
template <int K>
inline void stage_int4(device const uchar*  data,     // already offset to row col0
                       device const bfloat* scales,   // already offset to row col0
                       int k, threadgroup half* tg, ushort tid)
{
    for (int j = 0; j < GROUPS_PER_THREAD; ++j) {
        const int gi = int(tid) * GROUPS_PER_THREAD + j;    // 0..255
        const int r  = gi / (BK / GROUP);                   // row in tile (0..63)
        const int g  = gi % (BK / GROUP);                   // group in step (0..3)
        const int kk = k + g * GROUP;

        const uint4 packed = *reinterpret_cast<device const uint4*>(
            data + size_t(r) * (K / 2) + kk / 2);           // 32 nibbles
        const float s = float(scales[size_t(r) * (K / GROUP) + kk / GROUP]);

        threadgroup half* dst = tg + r * BK + g * GROUP;
        const uint words[4] = { packed.x, packed.y, packed.z, packed.w };
        for (int wi = 0; wi < 4; ++wi)
            for (int b = 0; b < 8; ++b)
                dst[wi * 8 + b] = half((float((words[wi] >> (4 * b)) & 0xFu) - 8.0f) * s);
    }
}

// Two ops that differ only in mode: overwrite for a projection's first K step,
// accumulate afterwards.
constexpr auto D_MUL = matmul2d_descriptor(TM, TN, BK,
                                           false,   // left matrix transposed
                                           true,    // right matrix transposed
                                           false,   // VERIFY third flag
                                           matmul2d_descriptor::mode::multiply);   // VERIFY name
constexpr auto D_ACC = matmul2d_descriptor(TM, TN, BK, false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
using MulOp = matmul2d<D_MUL, execution_simdgroups<SIMDGROUPS>>;
using AccOp = matmul2d<D_ACC, execution_simdgroups<SIMDGROUPS>>;

// ---------------------------------------------------------------------------
// Gate + up, interleaved through one double buffer.
//
//   X [T][HIDDEN] half  ->  H [T][INTER] half
//   Grid: x = INTER / TN (32), y = T / TM.   Threads: 128.
// ---------------------------------------------------------------------------
kernel void expert_gate_up_interleaved(
    device const half*   X        [[buffer(0)]],
    device const uchar*  Wg_data  [[buffer(1)]],
    device const bfloat* Wg_scale [[buffer(2)]],
    device const uchar*  Wu_data  [[buffer(3)]],
    device const bfloat* Wu_scale [[buffer(4)]],
    device half*         H        [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup half buf[2][TILE];                       // 2 x 16 KB

    const int row0 = int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;

    device const uchar*  gd = Wg_data  + size_t(col0) * (HIDDEN / 2);
    device const bfloat* gs = Wg_scale + size_t(col0) * (HIDDEN / GROUP);
    device const uchar*  ud = Wu_data  + size_t(col0) * (HIDDEN / 2);
    device const bfloat* us = Wu_scale + size_t(col0) * (HIDDEN / GROUP);

    auto mX = tensor(X + size_t(row0) * HIDDEN,
                     dextents<int, 2>{HIDDEN, TM}, array<int, 2>{1, HIDDEN});

    MulOp op_mul;
    AccOp op_acc;
    using XT = decltype(mX.template slice<BK, TM>(0, 0));
    using WT = decltype(tensor(&buf[0][0], dextents<int, 2>{BK, TN}, array<int, 2>{1, BK}));
    auto accG = op_acc.template get_destination_cooperative_tensor<XT, WT, float>();
    auto accU = op_acc.template get_destination_cooperative_tensor<XT, WT, float>();

    constexpr int STEPS = HIDDEN / BK;   // 56
    constexpr int HALF_STEPS = 2 * STEPS;

    // Prologue: stage gate, K step 0.
    stage_int4<HIDDEN>(gd, gs, 0, buf[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = 0; h < HALF_STEPS; ++h) {
        const int  k      = (h / 2) * BK;
        const bool isGate = (h % 2) == 0;
        const int  cur    = h & 1;

        // Stage the NEXT half-step into the other buffer:
        //   after gate k -> up k;  after up k -> gate k+BK.
        if (h + 1 < HALF_STEPS) {
            if (isGate) stage_int4<HIDDEN>(ud, us, k,      buf[cur ^ 1], tid);
            else        stage_int4<HIDDEN>(gd, gs, k + BK, buf[cur ^ 1], tid);
        }

        // Multiply the CURRENT half-step from the current buffer.
        auto tX = mX.template slice<BK, TM>(k, 0);
        auto tW = tensor(&buf[cur][0], dextents<int, 2>{BK, TN}, array<int, 2>{1, BK});
        if (h < 2) {                                   // first K step of each projection
            if (isGate) op_mul.run(tX, tW, accG); else op_mul.run(tX, tW, accU);
        } else {
            if (isGate) op_acc.run(tX, tW, accG); else op_acc.run(tX, tW, accU);
        }
        // VERIFY: op_mul writing into op_acc's destination tensors (same tile/scope).

        // One barrier: next tile fully written, current tile no longer being read.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // SwiGLU epilogue in registers.
    auto out = op_acc.template get_destination_cooperative_tensor<XT, WT, half>();
    for (int i = 0; i < out.get_capacity(); ++i) {
        const float g = accG[i];
        out[i] = half((g / (1.0f + exp(-g))) * accU[i]);
    }
    auto tH = tensor(H + size_t(row0) * INTER + col0,
                     dextents<int, 2>{TN, TM}, array<int, 2>{1, INTER});
    out.store(tH);
}

// ---------------------------------------------------------------------------
// Down projection: only one weight matrix, so it is a plain ping-pong
// (stage step k+1 while multiplying step k), same 32 KB, one barrier per step.
//
//   H [T][INTER] half  ->  Y [T][HIDDEN] half
//   Grid: x = HIDDEN / TN (112), y = T / TM.   Threads: 128.
// ---------------------------------------------------------------------------
kernel void expert_down_pingpong(
    device const half*   Hin      [[buffer(0)]],
    device const uchar*  Wd_data  [[buffer(1)]],
    device const bfloat* Wd_scale [[buffer(2)]],
    device half*         Y        [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup half buf[2][TILE];

    const int row0 = int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;

    device const uchar*  dd = Wd_data  + size_t(col0) * (INTER / 2);
    device const bfloat* ds = Wd_scale + size_t(col0) * (INTER / GROUP);

    auto mH = tensor(Hin + size_t(row0) * INTER,
                     dextents<int, 2>{INTER, TM}, array<int, 2>{1, INTER});

    MulOp op_mul;
    AccOp op_acc;
    using XT = decltype(mH.template slice<BK, TM>(0, 0));
    using WT = decltype(tensor(&buf[0][0], dextents<int, 2>{BK, TN}, array<int, 2>{1, BK}));
    auto acc = op_acc.template get_destination_cooperative_tensor<XT, WT, float>();

    constexpr int STEPS = INTER / BK;   // 16

    stage_int4<INTER>(dd, ds, 0, buf[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = 0; s < STEPS; ++s) {
        const int cur = s & 1;
        if (s + 1 < STEPS) stage_int4<INTER>(dd, ds, (s + 1) * BK, buf[cur ^ 1], tid);

        auto tH = mH.template slice<BK, TM>(s * BK, 0);
        auto tW = tensor(&buf[cur][0], dextents<int, 2>{BK, TN}, array<int, 2>{1, BK});
        if (s == 0) op_mul.run(tH, tW, acc); else op_acc.run(tH, tW, acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto out = op_acc.template get_destination_cooperative_tensor<XT, WT, half>();
    for (int i = 0; i < out.get_capacity(); ++i) out[i] = half(acc[i]);
    auto tY = tensor(Y + size_t(row0) * HIDDEN + col0,
                     dextents<int, 2>{TN, TM}, array<int, 2>{1, HIDDEN});
    out.store(tY);
}
