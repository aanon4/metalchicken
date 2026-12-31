// int4_coop_loader.metal
//
// Option (4): dequantize INT4 weights (one bfloat scale per 32 weights)
// straight into the matmul's RIGHT-INPUT cooperative tensor, i.e. into the
// registers of the threads that run the matmul. No threadgroup staging tile,
// so no staging barriers and no threadgroup-memory limit on the K step.
//
// The difficulty: a cooperative tensor's element -> (k, n) assignment is chosen
// by the matmul op for the hardware and is not documented. Each thread must
// know WHICH weights it holds before it can unpack them.
//
// This file shows the prototype approach:
//
//   1. discover()  - once per threadgroup, learn the assignment with a probe:
//                    load the cooperative tensor from a threadgroup tile whose
//                    values are their own coordinates, then read back what
//                    each thread received. (Uses only the documented
//                    load-from-threadgroup-tensor path.)
//   2. tile(k)     - every K step, each thread unpacks exactly the weights it
//                    holds, straight from device memory, into registers.
//
// Production version: run the probe once offline and have the model converter
// repack the weights into "fragment order", so each thread's weights for a step
// are contiguous in memory and arrive with one vector load (the same idea as
// fragment-order INT4 layouts used for tensor cores on other GPUs). The
// coordinate table below then disappears.
//
// Plugs into the WeightLoader interface of expert_quant.metal:
//   kernel calls  L.discover(op, tid)  once, then  op.run(x_tile, L.tile(op, k), acc)
//
// VERIFY items:
//   - get_right_input_cooperative_tensor<...>() by analogy with Apple's
//     get_left_input_cooperative_tensor<float, half, float>()
//   - template argument order <left elem, right elem, accumulator>
//   - every element up to get_capacity() is a real element for a full tile
//
// Build with: -std=metal4.0

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>   // VERIFY header path

using namespace metal;
using namespace mpp::tensor_ops;

template <typename Op, int K, int BK, int TN, int THREADS>
struct Int4CoopLoader {
    static constexpr int GROUP = 32;

    // Per-thread capacity for a BK x TN right-operand tile spread over THREADS.
    // e.g. BK=128, TN=64, 128 threads -> 64 elements per thread.
    static constexpr int CAP = (BK * TN) / THREADS;
    static_assert(BK <= 2048 && TN <= 2048, "probe values must be exact in half");

    device const uchar*  data;     // [N][K/2], low nibble = even k, offset-8 unsigned
    device const bfloat* scales;   // [N][K/32]

    // Coordinate of each held element, packed as n * BK + k_in_step.
    // CAP ushorts = CAP/2 registers. The fragment-order repack removes this.
    ushort coord[CAP];

    Int4CoopLoader(device const uchar* d, device const bfloat* s, int col0)
      : data(d + size_t(col0) * (K / 2)),
        scales(s + size_t(col0) * (K / GROUP)) {}

    // ---- 1. Probe the element assignment (once per threadgroup) -----------
    //
    // probe_tg: BK * TN halves of threadgroup scratch (reusable afterwards).
    void discover(thread Op& op, threadgroup half* probe_tg, ushort tid) {
        auto view = tensor(probe_tg, dextents<int, 2>{BK, TN}, array<int, 2>{1, BK});
        auto ct   = op.template get_right_input_cooperative_tensor<half, half, float>();  // VERIFY

        // Pass 1: each cell holds its k coordinate (0..BK-1, exact in half).
        for (int i = tid; i < BK * TN; i += THREADS) probe_tg[i] = half(i % BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ct.load(view);
        ushort kpart[CAP];
        for (int i = 0; i < CAP; ++i) kpart[i] = ushort(float(ct[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: each cell holds its n coordinate (0..TN-1).
        for (int i = tid; i < BK * TN; i += THREADS) probe_tg[i] = half(i / BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ct.load(view);
        for (int i = 0; i < CAP; ++i) coord[i] = ushort(float(ct[i])) * BK + kpart[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- 2. Unpack this thread's weights for K step k into registers -------
    auto tile(thread Op& op, int k) const {
        auto ct = op.template get_right_input_cooperative_tensor<half, half, float>();  // VERIFY
        for (int i = 0; i < CAP; ++i) {
            const int n    = coord[i] / BK;
            const int kabs = k + (coord[i] % BK);

            const uchar byte = data[size_t(n) * (K / 2) + (kabs >> 1)];
            const uint  q    = (kabs & 1) ? uint(byte >> 4) : uint(byte & 0xF);
            const float s    = float(scales[size_t(n) * (K / GROUP) + kabs / GROUP]);

            ct[i] = half((float(q) - 8.0f) * s);
        }
        return ct;   // pass directly as the right operand of op.run
    }
};

// ---------------------------------------------------------------------------
// Use inside the gate/up kernel (sketch):
//
//   using Op = typename ExpertOps<128>::acc_op;   // BK = 128, as Apple suggests
//   Op op_acc;
//   threadgroup half probe[128 * TN];
//
//   Int4CoopLoader<Op, HIDDEN, 128, TN, THREADS> Lg(Wg_data, Wg_scale, col0);
//   Lg.discover(op_acc, probe, tid);       // Lu can copy Lg.coord: same layout
//
//   for (int k = 0; k < HIDDEN; k += 128) {
//       auto tX = mX.template slice<128, TM>(k, 0);   // tokens straight from device memory
//       op_acc.run(tX, Lg.tile(op_acc, k), accG);     // no staging, no barrier
//       op_acc.run(tX, Lu.tile(op_acc, k), accU);
//   }
//
// (First-step overwrite vs accumulate as in expert_quant.metal; omitted here.)
// ---------------------------------------------------------------------------
