#include "../include/block_draft.h"

// ---- block drafts: what no other model needs ---------------------------------

// Rows of the main model a draft reads: the mean of `streams` rows side by
// side, into columns of [rows, outStride]. Grid: (hidden / 4, rows).
kernel void draft_capture(device const float4 *x        [[buffer(0)]],
                          device float4 *out            [[buffer(1)]],
                          constant DraftCaptureParams &p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]])
{
    uint w = p.hidden / 4;
    float4 sum = 0;
    for (uint s = 0; s < p.streams; ++s) sum += x[(gid.y * p.streams + s) * w + gid.x];
    out[gid.y * (p.outStride / 4) + gid.x] = p.streams == 1 ? sum : sum / float(p.streams);
}

// Each value from this row and the taps - 1 before it in its block (none
// before the first): kernel [stage][tap][column] + dyn[row][stage][tap][column / group].
// add: onto out. Grid: (hidden / 4, rows).
kernel void draft_conv(device const float4 *x          [[buffer(0)]],
                       device const ushort4 *base      [[buffer(1)]],
                       device const float *dyn         [[buffer(2)]],
                       device float4 *out              [[buffer(3)]],
                       constant DraftConvParams &p     [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint w = p.hidden / 4, groups = p.hidden / p.group, i = gid.x, r = gid.y, at = r % p.block;
    float4 sum = 0;
    for (uint t = 0; t < p.taps && t <= at; ++t) {
        uint k = p.stage * p.taps + t;
        float d = dyn[(r * 2 * p.taps + k) * groups + i * 4 / p.group];
        sum += (as_type<float4>(uint4(base[k * w + i]) << 16) + d) * x[(r - t) * w + i];
    }
    out[r * w + i] = p.add != 0 ? out[r * w + i] + sum : sum;
}

// The largest logit of every kDraftMaximaBlock ids: the CPU finds a row's best
// few by reading only the blocks that can hold one. NaNs are left out.
// Grid: (blocks, rows).
kernel void draft_maxima(device const float *logits         [[buffer(0)]],
                         device float *out                  [[buffer(1)]],
                         constant DraftMaximaParams &p      [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint blocks = (p.vocab + kDraftMaximaBlock - 1) / kDraftMaximaBlock;
    uint from = gid.x * kDraftMaximaBlock, to = min(from + kDraftMaximaBlock, p.vocab);
    device const float *row = logits + gid.y * p.vocab;
    float m = -INFINITY;
    for (uint i = from; i < to; ++i) m = fmax(m, row[i]);
    out[gid.y * blocks + gid.x] = m;
}
