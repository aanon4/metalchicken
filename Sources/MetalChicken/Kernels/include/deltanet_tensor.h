#include "lanes.h"
#include "recurrent.h"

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
// rows per simdgroup, in three products: S [K | Q]^T, r [L | M], S += U K. Prep also
// convolves the values and leaves them in the order the scan loads them: convolving in
// the scan, column by column, took 5 of its 12 ms (Qwen4, 2048 tokens).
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

// Per (block, value head), after all the keys: convolved values [halves][vDim][tokens], and for
// every 128 of them the powers of two to multiply each token's with.
static inline ulong dt_values_size(constant DeltaParams &p) {
    return (kXTHalves * p.vDim + (p.vDim + 127) / 128 * 2) * kDTBlock;
}
static inline ulong dt_values_at(uint block, uint head, constant DeltaParams &p) {
    return dt_keys_at((p.tokens + kDTBlock - 1) / kDTBlock, 0, p) + (ulong(block) * p.vHeads + head) * dt_values_size(p);
}
