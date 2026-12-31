#include "../include/common.h"
#include "../include/attend_step.h"

// out [rows, heads, headDim]: the slices of attend_step added up in order, the
// sink first in the largest score and last in the sum (as merge.metal's
// merge), times the sigmoid of the gate where there is one (the bits of
// mul_sigmoid after it). Grid: (heads, rows) x headDim / 4.
template <bool LISTED>
kernel void qsa_merge_step(device const float *partO    [[buffer(0)]],
                           constant QSASequence *seqs   [[buffer(1)]],
                           constant uint &count         [[buffer(2)]],
                           device const uint *lists     [[buffer(3)]],
                           device float *out            [[buffer(4)]],
                           device const float *partML   [[buffer(5)]],
                           constant StepAttendParams &p [[buffer(6)]],
                           device const float *gate     [[buffer(7)]],
                           device const float *sinks    [[buffer(8)]],
                           uint2 tg  [[threadgroup_position_in_grid]],
                           uint tid  [[thread_index_in_threadgroup]],
                           uint2 wide [[threads_per_threadgroup]])
{
    uint h = tg.x, r = p.firstRow + tg.y, hd = 4 * wide.x;
    uint si = qsa_find_sequence(seqs, count, r);
    if (tg.y >= p.rows || si >= count) return;
    StepGroups<LISTED> groups(lists, p, r, seqs[si].startPos + r - seqs[si].row0);
    uint step = step_slice_groups(groups.number()), n = (groups.number() + step - 1) / step;
    ulong slot = ulong(tg.y * p.heads + h) * p.slots;
    device const float *ml = partML + 2 * slot;
    device const float *o = partO + slot * hd + 4 * tid;
    float top = p.sinks ? sinks[h] : -INFINITY, sum = 0.0f;
    for (uint i = 0; i < n; ++i) top = max(top, ml[2 * i]);
    float4 a = 0.0f;
    for (uint i = 0; i < n; ++i) {
        float w = exp(ml[2 * i] - top);
        sum = fma(ml[2 * i + 1], w, sum);
        a = fma(*(device const float4 *)(o + i * hd), w, a);
    }
    if (p.sinks) sum += exp(sinks[h] - top);
    float4 y = a / sum;
    ulong head = ulong(r) * p.heads + h;
    if (p.gateStride) {
        device const float *g = gate + head * p.gateStride + 4 * tid;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) y[i] *= sigmoid_f(g[i]);
    }
    *(device float4 *)(out + head * hd + 4 * tid) = y;
}

#define INSTANTIATE_MERGE_STEP(NAME, LISTED)                                                                         \
template [[host_name(NAME)]] kernel void qsa_merge_step<LISTED>(                                                  \
    device const float *, constant QSASequence *, constant uint &, device const uint *, device float *,           \
    device const float *, constant StepAttendParams &, device const float *, device const float *, uint2, uint, uint2);

INSTANTIATE_MERGE_STEP("qsa_merge_step_all", false)
INSTANTIATE_MERGE_STEP("qsa_merge_step_listed", true)
