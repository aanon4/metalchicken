#include "attention.h"

// Attention of generation steps on the matrix units (attention/attend_step,
// attention/merge_step; Ops.StepAttendParams).
//
// A query's keys come as groups of 4 positions, in order: with an indexer the
// ones it picked and the unfinished one (a list per row, written by
// qsa_select_step), else all from the window's start. They are cut into slices
// that threadgroups work through side by side, each keeping an online
// softmax; the merge adds the slices up in order. A row's slices depend on how
// many groups it has and nothing else, so its bits do not depend on the step.

constant uint kStepSlices = 40;     // per row and head at most (Ops.stepSlices)
constant uint kStepGroups = 16;     // groups taken at once: 64 keys

struct StepAttendParams {
    uint rows;          // of this launch, from `firstRow` of q, the sequences, lists and output
    uint firstRow;
    uint heads, kvHeads;
    uint slots;         // slices a row and head has room for in the partials
    uint listStride;    // uints per row of the lists
    uint window;        // sliding window; 0: none
    uint sinks;         // 1: a logit per head joins each softmax
    uint gateStride;    // floats between heads of the gate; 0: no gate
    float scale;
};

// Groups per slice for a row with n of them.
static inline uint step_slice_groups(uint n) {
    uint c = (n + kStepGroups - 1) / kStepGroups, few = c <= 8 ? 1 : c <= 20 ? 2 : 4;
    return max(few, (c + kStepSlices - 1) / kStepSlices) * kStepGroups;
}

// The groups of a query at `pos`: number(), and at(i) in order.
template <bool LISTED>
struct StepGroups {
    device const uint *list;
    uint first, n, start;       // start: the first position seen
    StepGroups(device const uint *lists, constant StepAttendParams &p, uint row, uint pos) {
        start = p.window != 0 && pos + 1 > p.window ? pos + 1 - p.window : 0;
        first = start / 4;
        list = lists + ulong(row) * p.listStride;
        n = LISTED ? list[0] : pos / 4 + 1 - first;
    }
    uint number() const thread { return n; }
    uint at(uint i) const thread { return LISTED ? list[1 + i] : first + i; }
};
