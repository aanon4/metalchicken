#include "../include/sample.h"

// ---- sample_tokens over many GPU cores -------------------------------------------
//
// sample_tokens (core/sample.metal) runs a row in one threadgroup, so on one
// GPU core, however many there are. Here each of the row's 32 lane groups
// is a threadgroup of its own and each scan over the logits a launch:
// largest logit, 8 passes per cut-off, draw, pick. The sums run over the
// same 1024 lanes in the same order, so a row's token is exactly
// sample_tokens'. Used where the tuning says so
// (`performance.sampleSplitFrom`).

// What a stage did or does; every row takes part in every stage of its
// dispatch (a row without that cut-off passes its state on).
constant uint kSplitMax = 0, kSplitTopK = 1, kSplitTopP = 2, kSplitDraw = 3;

struct SplitStage {
    uint kind, shift;           // this stage (shift: cut-off passes)
    uint prevKind, prevShift;   // the one before, whose sums it reads
    uint vocab, stride;
};

// A row's scratch: the state its last stage worked from and each lane
// group's results (max: [g * 16]; cut-offs: 16 bucket sums; draw: score and
// id bits). Stages alternate between two slots, reading one and writing the
// other, so no lane group reads what another writes.
struct SplitState {
    float m;        // largest logit
    uint t;         // threshold so far
    uint floor;     // the finished cut-offs' threshold
    float target;
    float sums[kSampleLaneGroups * 16];
};

// The state after the previous stage. Every lane group computes it from the
// same values with the same operations.
static void split_advance(device const SplitState &s, constant SampleRow &r, constant SplitStage &p,
                          thread float &m, thread uint &t, thread uint &floor, thread float &target) {
    m = s.m; t = s.t; floor = s.floor; target = s.target;
    if (p.prevKind == kSplitMax) {
        m = s.sums[0];
        for (uint g = 1; g < kSampleLaneGroups; ++g) m = max(m, s.sums[g * 16]);
        t = 0; floor = 0; target = 0.0f;
    } else if (p.prevKind == kSplitTopK ? (r.topK > 0 && r.topK < p.vocab) : r.topP < 1.0f) {
        sample_advance(s.sums, p.prevShift, p.prevKind == kSplitTopP, t, target);
        if (p.prevShift == 0) { floor = max(floor, t); t = 0; }
    }
}

// sample_buckets' sums (core/sample.metal), bit for bit: kSplitAhead logits
// are loaded together, so a lane waits for memory once per kSplitAhead
// instead of once per logit (one simdgroup has a core to itself here), then
// added in the same order. An id left out goes to no bucket.
constant uint kSplitAhead = 4;
template <bool Mass>
static void split_buckets(device const float *logits, device const uint *mask, uint vocab, float m, float invT,
                          uint floor, uint t, uint shift, uint vlane, uint lane, thread float *acc) {
    for (uint c = 0; c < 16; ++c) acc[c] = 0.0f;
    for (uint i0 = vlane; i0 < vocab; i0 += kSplitAhead * kSampleLanes) {
        float v[kSplitAhead], w[kSplitAhead];
        int b[kSplitAhead];
        for (uint a = 0; a < kSplitAhead; ++a) {
            uint i = i0 + a * kSampleLanes;
            v[a] = i < vocab ? masked_logit(logits, mask, i) : NAN;
        }
        for (uint a = 0; a < kSplitAhead; ++a) {
            uint key = sample_key(v[a]);
            b[a] = isnan(v[a]) || key < floor ? -1 : sample_bucket(key, t, shift);
            w[a] = Mass ? exp((v[a] - m) * invT) : 1.0f;
        }
        for (int c = 0; c < 16; ++c) {
            float x = acc[c];
            for (uint a = 0; a < kSplitAhead; ++a) x = b[a] == c ? x + w[a] : x;
            acc[c] = x;
        }
    }
    sample_bucket_tree(acc, lane);
}

// Threadgroups: (kSampleLaneGroups, rows) x 32.
kernel void sample_split_stage(device const float *logits      [[buffer(0)]],
                               constant SampleRow *rows        [[buffer(1)]],
                               constant SplitStage &p          [[buffer(2)]],
                               device const SplitState *from   [[buffer(3)]],
                               device SplitState *to           [[buffer(4)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint lane  [[thread_index_in_simdgroup]])
{
    constant SampleRow &r = rows[tg.y];
    device const float *l = logits + ulong(r.logitsRow) * p.stride;
    device const uint *mask = (device const uint *)r.mask;
    device SplitState &out = to[tg.y];
    uint g = tg.x, vlane = g * 32 + lane;
    if (p.kind == kSplitMax) {
        float m = -INFINITY;
        for (uint i = vlane; i < p.vocab; i += kSampleLanes) {
            float v = masked_logit(l, mask, i);
            if (!isnan(v)) m = max(m, v);
        }
        m = simd_max(m);
        if (lane == 0) out.sums[g * 16] = m;
        return;
    }
    float m, target;
    uint t, floor;
    split_advance(from[tg.y], r, p, m, t, floor, target);
    if (p.shift == 28 && p.kind != kSplitDraw) target = p.kind == kSplitTopK ? float(r.topK) : r.topP;
    if (g == 0 && lane == 0) { out.m = m; out.t = t; out.floor = floor; out.target = target; }
    if (p.kind == kSplitDraw) {
        ulong rowKey = sample_row_key(r.seedLo, r.seedHi, r.position);
        float bv = NAN;
        uint bi = 0xffffffffu;
        for (uint i = vlane; i < p.vocab; i += kSampleLanes) {
            float v = masked_logit(l, mask, i);
            if (isnan(v) || sample_key(v) < floor) continue;
            float score = sample_score(v, m, r.invTemperature, rowKey, i);
            if (better_skip_nan(score, i, bv, bi)) { bv = score; bi = i; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (lane + off < 32 && better_skip_nan(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out.sums[g * 16] = bv; out.sums[g * 16 + 1] = as_type<float>(bi); }
        return;
    }
    float acc[16];
    if (p.kind == kSplitTopK) {
        if (r.topK == 0 || r.topK >= p.vocab) return;
        split_buckets<false>(l, mask, p.vocab, m, r.invTemperature, floor, t, p.shift, vlane, lane, acc);
    } else {
        if (!(r.topP < 1.0f)) return;
        split_buckets<true>(l, mask, p.vocab, m, r.invTemperature, floor, t, p.shift, vlane, lane, acc);
    }
    if (lane == 0) for (uint c = 0; c < 16; ++c) out.sums[g * 16 + c] = acc[c];
}

// The best of the lane groups' draws. Grid: rows.
kernel void sample_split_pick(constant SampleRow *rows        [[buffer(0)]],
                              device const SplitState *from   [[buffer(1)]],
                              uint row [[thread_position_in_grid]])
{
    constant SampleRow &r = rows[row];
    device const float *s = from[row].sums;
    float v = NAN;
    uint idx = 0xffffffffu;
    for (uint g = 0; g < kSampleLaneGroups; ++g) {
        float ov = s[g * 16];
        uint oi = as_type<uint>(s[g * 16 + 1]);
        if (better_skip_nan(ov, oi, v, idx)) { v = ov; idx = oi; }
    }
    int tok = (idx == 0xffffffffu) ? 0 : int(idx);
    ((device int *)r.nextId)[0] = tok;
    ((device int *)r.generated)[r.outIndex] = tok;
}
