// expert_quant.metal
//
// One Mixture-of-Experts expert (SwiGLU) for a block of tokens, written once
// and compiled per weight format:
//
//     y = W_down * ( silu(W_gate * x) .* (W_up * x) )
//
// Weight formats are "loader" policies chosen by a template parameter, so each
// compiled kernel contains only its own decoding code:
//
//   QuantFormat::FP16            plain half weights
//   QuantFormat::INT4_BF16_G32   4-bit weights, one bfloat scale per 32 weights
//                                (the layout of Kimi K2.x's native INT4 release)
//
// The INT4 loader dequantizes each K-step's weight tile into threadgroup memory
// and hands TensorOps a threadgroup tensor (Apple's "simple" custom-format path).
// A faster version would dequantize straight into a cooperative tensor; only
// the loader would change.
//
// Simplifications: one full-size expert, caller binds that expert's weights,
// tokens are a contiguous block padded to a multiple of TM.
//
// Build with: -std=metal4.0
// Lines marked VERIFY depend on API details to confirm in Apple's documentation.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// Dimensions and tiling
// ---------------------------------------------------------------------------
constant constexpr int HIDDEN = 7168;            // model width
constant constexpr int INTER  = 2048;            // expert intermediate width

constant constexpr int TM = 64;                  // token rows per threadgroup
constant constexpr int TN = 64;                  // output columns per threadgroup
constant constexpr int SIMDGROUPS = 4;           // 2x2 simdgroups
constant constexpr int THREADS = 32 * SIMDGROUPS; // 128 threads per threadgroup

enum class QuantFormat : int { FP16, INT4_BF16_G32 };

// ---------------------------------------------------------------------------
// Weight loaders
//
// All weights are stored out x in (row-major [N][K]). A loader produces, for
// each K step, a tile of TN output rows x BK inputs viewed as {BK, TN}, which
// the matmul consumes with the right operand transposed.
//
// Interface:
//   BK        K step this format uses
//   TG_ELEMS  threadgroup staging space needed (halves)
//   STAGED    true if stage() writes threadgroup memory (needs barriers)
//   stage(k, tid)  prepare the tile for K step k (no-op if not staged)
//   tile(k)        the tensor to pass to op.run
// ---------------------------------------------------------------------------
template <QuantFormat Q, int K> struct WeightLoader;

// ---- FP16: read weights directly from device memory ------------------------
template <int K>
struct WeightLoader<QuantFormat::FP16, K> {
    static constexpr int  BK       = 128;
    static constexpr int  TG_ELEMS = 1;          // nothing to stage
    static constexpr bool STAGED   = false;

    device const half* w;                         // first output row of this tile

    WeightLoader(device const uchar* data, device const bfloat* /*scales*/,
                 int col0, threadgroup half* /*tg*/)
      : w(reinterpret_cast<device const half*>(data) + size_t(col0) * K) {}

    void stage(int, ushort) {}

    auto tile(int k) const {
        auto m = tensor(w, dextents<int, 2>{K, TN}, array<int, 2>{1, K});
        return m.template slice<BK, TN>(k, 0);
    }
};

// ---- INT4 with bfloat group scales -----------------------------------------
//
// Layout (produced by the model converter at load time):
//   data   : [N][K/2] bytes. Two weights per byte along K:
//            low nibble = even k, high nibble = odd k.
//            Stored unsigned 0..15 with an implicit offset of 8:
//                weight = (q - 8) * scale
//   scales : [N][K/32] bfloat, one per 32 consecutive k in a row.
//
// Each K step covers 64 inputs = 2 groups per row, so a 64-row tile has
// exactly 128 (row, group) pairs: one per thread. Every thread loads
// 16 bytes + 1 scale and writes 32 halves to threadgroup memory.
template <int K>
struct WeightLoader<QuantFormat::INT4_BF16_G32, K> {
    static constexpr int  GROUP    = 32;
    static constexpr int  BK       = 64;                 // 8 KB staging per projection
    static constexpr int  TG_ELEMS = TN * BK;
    static constexpr bool STAGED   = true;
    static_assert(TN * (BK / GROUP) == THREADS, "one thread per (row, group)");
    static_assert((K / 2) % 16 == 0, "rows must keep 16-byte alignment");

    device const uchar*  data;     // first output row of this tile
    device const bfloat* scales;
    threadgroup half*    tg;       // [TN][BK] staging tile

    WeightLoader(device const uchar* d, device const bfloat* s,
                 int col0, threadgroup half* t)
      : data(d + size_t(col0) * (K / 2)),
        scales(s + size_t(col0) * (K / GROUP)),
        tg(t) {}

    void stage(int k, ushort tid) {
        const int r  = tid / (BK / GROUP);       // output row within the tile (0..63)
        const int g  = tid % (BK / GROUP);       // group within this K step (0..1)
        const int kk = k + g * GROUP;            // first input index of the group

        const uint4 packed = *reinterpret_cast<device const uint4*>(
            data + size_t(r) * (K / 2) + kk / 2);                    // 32 nibbles
        const float s = float(scales[size_t(r) * (K / GROUP) + kk / GROUP]);

        threadgroup half* dst = tg + r * BK + g * GROUP;
        const uint words[4] = { packed.x, packed.y, packed.z, packed.w };
        for (int wi = 0; wi < 4; ++wi) {
            for (int j = 0; j < 8; ++j) {
                const uint q = (words[wi] >> (4 * j)) & 0xFu;
                dst[wi * 8 + j] = half((float(q) - 8.0f) * s);
            }
        }
    }

    // Threadgroup tensor over the staging tile, already in {BK, TN} layout.
    auto tile(int) const {
        return tensor(tg, dextents<int, 2>{BK, TN}, array<int, 2>{1, BK});
    }
};

// ---------------------------------------------------------------------------
// Shared matmul setup: two ops that differ only in mode. The first K step uses
// plain multiply (overwrites the accumulator), so no zeroing loop is needed;
// later steps accumulate.
// ---------------------------------------------------------------------------
template <int BK>
struct ExpertOps {
    static constexpr auto d_mul = matmul2d_descriptor(
        TM, TN, BK,
        false,   // left matrix transposed
        true,    // right matrix transposed (weights stored out x in)
        false,   // VERIFY: third flag (relaxed precision?)
        matmul2d_descriptor::mode::multiply);                // VERIFY mode name
    static constexpr auto d_acc = matmul2d_descriptor(
        TM, TN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);

    using mul_op = matmul2d<d_mul, execution_simdgroups<SIMDGROUPS>>;
    using acc_op = matmul2d<d_acc, execution_simdgroups<SIMDGROUPS>>;
};

// ---------------------------------------------------------------------------
// 1. Gate + up projections, fused with SwiGLU.
//
//   X [T][HIDDEN] half    ->    H [T][INTER] half
//
// Grid:    x = INTER / TN (32),  y = T / TM
// Threads: 128
// ---------------------------------------------------------------------------
template <QuantFormat Q>
kernel void expert_gate_up(
    device const half*   X        [[buffer(0)]],
    device const uchar*  Wg_data  [[buffer(1)]],   // half or packed int4, [INTER][HIDDEN]
    device const bfloat* Wg_scale [[buffer(2)]],   // unused for FP16
    device const uchar*  Wu_data  [[buffer(3)]],
    device const bfloat* Wu_scale [[buffer(4)]],
    device half*         H        [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    using Loader = WeightLoader<Q, HIDDEN>;
    constexpr int BK = Loader::BK;
    using Ops = ExpertOps<BK>;

    threadgroup half tg_g[Loader::TG_ELEMS];
    threadgroup half tg_u[Loader::TG_ELEMS];

    const int row0 = int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;

    Loader Lg(Wg_data, Wg_scale, col0, tg_g);
    Loader Lu(Wu_data, Wu_scale, col0, tg_u);

    auto mX = tensor(X + size_t(row0) * HIDDEN,
                     dextents<int, 2>{HIDDEN, TM}, array<int, 2>{1, HIDDEN});

    typename Ops::mul_op op_mul;
    typename Ops::acc_op op_acc;
    using XT = decltype(mX.template slice<BK, TM>(0, 0));
    using WT = decltype(Lg.tile(0));
    auto accG = op_acc.template get_destination_cooperative_tensor<XT, WT, float>();
    auto accU = op_acc.template get_destination_cooperative_tensor<XT, WT, float>();
    // VERIFY: op_mul writing into op_acc's destination tensors assumes both
    // ops (same tile and scope) use the same cooperative-tensor layout.

    // K step 0: stage, then overwrite.
    Lg.stage(0, tid);
    Lu.stage(0, tid);
    if (Loader::STAGED) threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(mX.template slice<BK, TM>(0, 0), Lg.tile(0), accG);
    op_mul.run(mX.template slice<BK, TM>(0, 0), Lu.tile(0), accU);

    // Remaining K steps: stage, then accumulate.
    for (int k = BK; k < HIDDEN; k += BK) {
        // Staging buffers are reused: all simdgroups must finish the previous step.
        threadgroup_barrier(Loader::STAGED ? mem_flags::mem_threadgroup : mem_flags::mem_none);
        Lg.stage(k, tid);
        Lu.stage(k, tid);
        if (Loader::STAGED) threadgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(mX.template slice<BK, TM>(k, 0), Lg.tile(k), accG);
        op_acc.run(mX.template slice<BK, TM>(k, 0), Lu.tile(k), accU);
    }

    // SwiGLU in registers.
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
// 2. Down projection.
//
//   H [T][INTER] half    ->    Y [T][HIDDEN] half
//
// Grid:    x = HIDDEN / TN (112),  y = T / TM
// Threads: 128
// ---------------------------------------------------------------------------
template <QuantFormat Q>
kernel void expert_down(
    device const half*   H        [[buffer(0)]],
    device const uchar*  Wd_data  [[buffer(1)]],   // half or packed int4, [HIDDEN][INTER]
    device const bfloat* Wd_scale [[buffer(2)]],
    device half*         Y        [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    using Loader = WeightLoader<Q, INTER>;
    constexpr int BK = Loader::BK;
    using Ops = ExpertOps<BK>;

    threadgroup half tg_d[Loader::TG_ELEMS];

    const int row0 = int(tgid.y) * TM;
    const int col0 = int(tgid.x) * TN;

    Loader Ld(Wd_data, Wd_scale, col0, tg_d);

    auto mH = tensor(H + size_t(row0) * INTER,
                     dextents<int, 2>{INTER, TM}, array<int, 2>{1, INTER});

    typename Ops::mul_op op_mul;
    typename Ops::acc_op op_acc;
    using XT = decltype(mH.template slice<BK, TM>(0, 0));
    using WT = decltype(Ld.tile(0));
    auto acc = op_acc.template get_destination_cooperative_tensor<XT, WT, float>();

    Ld.stage(0, tid);
    if (Loader::STAGED) threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(mH.template slice<BK, TM>(0, 0), Ld.tile(0), acc);

    for (int k = BK; k < INTER; k += BK) {
        threadgroup_barrier(Loader::STAGED ? mem_flags::mem_threadgroup : mem_flags::mem_none);
        Ld.stage(k, tid);
        if (Loader::STAGED) threadgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(mH.template slice<BK, TM>(k, 0), Ld.tile(k), acc);
    }

    auto out = op_acc.template get_destination_cooperative_tensor<XT, WT, half>();
    for (int i = 0; i < out.get_capacity(); ++i) out[i] = half(acc[i]);

    auto tY = tensor(Y + size_t(row0) * HIDDEN + col0,
                     dextents<int, 2>{TN, TM}, array<int, 2>{1, HIDDEN});
    out.store(tY);
}

// ---------------------------------------------------------------------------
// Instantiations: one pipeline per (kernel, format).
// ---------------------------------------------------------------------------
#define INSTANTIATE_GATE_UP(NAME, Q)                                           \
  template [[host_name(NAME)]] [[kernel]] void expert_gate_up<Q>(              \
      device const half*   X        [[buffer(0)]],                             \
      device const uchar*  Wg_data  [[buffer(1)]],                             \
      device const bfloat* Wg_scale [[buffer(2)]],                             \
      device const uchar*  Wu_data  [[buffer(3)]],                             \
      device const bfloat* Wu_scale [[buffer(4)]],                             \
      device half*         H        [[buffer(5)]],                             \
      uint2  tgid [[threadgroup_position_in_grid]],                            \
      ushort tid  [[thread_index_in_threadgroup]]);

#define INSTANTIATE_DOWN(NAME, Q)                                              \
  template [[host_name(NAME)]] [[kernel]] void expert_down<Q>(                 \
      device const half*   H        [[buffer(0)]],                             \
      device const uchar*  Wd_data  [[buffer(1)]],                             \
      device const bfloat* Wd_scale [[buffer(2)]],                             \
      device half*         Y        [[buffer(3)]],                             \
      uint2  tgid [[threadgroup_position_in_grid]],                            \
      ushort tid  [[thread_index_in_threadgroup]]);

INSTANTIATE_GATE_UP("expert_gate_up_fp16", QuantFormat::FP16)
INSTANTIATE_GATE_UP("expert_gate_up_int4", QuantFormat::INT4_BF16_G32)
INSTANTIATE_DOWN   ("expert_down_fp16",    QuantFormat::FP16)
INSTANTIATE_DOWN   ("expert_down_int4",    QuantFormat::INT4_BF16_G32)
