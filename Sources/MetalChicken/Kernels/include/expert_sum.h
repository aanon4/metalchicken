#include "moe.h"

// The routed experts' outputs in 8 bits (moe_down_codes_int4): a row per slot, in
// slotList's order, a scale (BF16) per 32 values, and their sums by token. A sum is half
// of what the block reads and writes, and runs at the speed of memory: hence 8 bits, and
// hence no launch of its own where the next hyper-connection read can do it (hc_norm_experts).

// Where a row's scale of values o .. o + 31 is: by segment first, as 16 threadgroups would
// write one cache line otherwise.
static inline ulong expert_segment(ulong row, uint o, uint rows) { return ulong(o / 32) * rows + row; }

struct ExpertSum {
    device const char *y;
    device const ushort *scales;
    device const int *slotRow;       // where a slot's row is
    device const float *weights;     // [tokens, routed]
    device const float *gate;        // [tokens]: of the shared expert, where it has one
    uint tokens, hidden, routed;
    uint shared;                     // 1: each token's last slot is the shared expert
    uint gated;
};

// Values o .. o + 3 of token t's sum.
static inline float4 expert_sum(ExpertSum e, uint t, uint o) {
    constexpr uint kAhead = 3;                                // loads side by side
    uint slots = e.routed + e.shared, rows = e.tokens * slots;
    float4 sum = 0.0f;
    for (uint k = 0; k < slots; k += kAhead) {
        float4 v[kAhead];
        float w[kAhead];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < kAhead; ++j) {
            uint at = min(k + j, slots - 1);
            ulong row = e.slotRow[t * slots + at];
            v[j] = float4(*(device const char4 *)(e.y + row * e.hidden + o));
            w[j] = float(as_type<bfloat>(e.scales[expert_segment(row, o, rows)]));
            w[j] *= k + j >= slots ? 0.0f : at < e.routed ? e.weights[t * e.routed + at] : e.gated ? sigmoid_f(e.gate[t]) : 1.0f;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < kAhead; ++j) sum += w[j] * v[j];
    }
    return sum;
}
