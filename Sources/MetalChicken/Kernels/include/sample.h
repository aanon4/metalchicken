#include "core.h"
#include "select.h"

// Shared by the samplers (core/sample.metal) and token_logprobs
// (core/logprobs.metal).

constant uint kMaxSimdgroups = 32;

// The float sums run over 1024 fixed lanes (lane j: indices j, j + 1024,
// ... in order; then a shuffle tree per 32 lanes, then those 32 sums in
// order), covered by however many threads the threadgroup has (a power of
// two from 32), so a row's token never depends on the threadgroup size.
constant uint kSampleLanes = 1024;
constant uint kSampleLaneGroups = kSampleLanes / 32;
