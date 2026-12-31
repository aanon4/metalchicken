#include "../include/core.h"
#include "../include/attend_codes.h"

// Rows of heads as codes, to where a sequence keeps them.
struct CodesTarget {
    ulong codes, scales;    // char *, float *: row 0 of the destination
    uint srcRow, rows;
};
struct CodesParams {
    uint heads, rows, targets;
    uint scaleStride;       // floats between a row's scales of one head and the next
};

// scatter_rows for heads of HD values: rows [srcRow, srcRow + rows) of x [rows, heads, HD]
// go to a target's codes [rows, heads, HD] and scales. Threadgroups: (heads, rows) x 32.
template <uint HD>
kernel void scatter_codes(device const float4 *x          [[buffer(0)]],
                          constant CodesTarget *targets   [[buffer(1)]],
                          constant CodesParams &p         [[buffer(2)]],
                          uint2 tg   [[threadgroup_position_in_grid]],
                          uint lane  [[thread_index_in_simdgroup]])
{
    constexpr uint F = HD / 4, N = (F + 31) / 32;
    uint r = tg.y, t = 0;
    while (t < p.targets && !(r >= targets[t].srcRow && r < targets[t].srcRow + targets[t].rows)) ++t;
    if (t == p.targets) return;
    device const float4 *row = x + (ulong(r) * p.heads + tg.x) * F;
    ulong to = ulong(r - targets[t].srcRow) * p.heads + tg.x;
    float4 v[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) v[i] = 32 * i + lane < F ? row[32 * i + lane] : 0.0f;
    float scale = store_codes<N>(v, (device char4 *)targets[t].codes + to * F, F, lane);
    if (lane == 0) ((device float *)targets[t].scales)[to * p.scaleStride] = scale;
}

#define INSTANTIATE_SCATTER_CODES(SUFFIX, HD)                                                                 \
template [[host_name("scatter_codes_" SUFFIX)]] kernel void scatter_codes<HD>(                                \
    device const float4 *, constant CodesTarget *, constant CodesParams &, uint2, uint);
INSTANTIATE_SCATTER_CODES("d64", 64)
INSTANTIATE_SCATTER_CODES("d128", 128)
INSTANTIATE_SCATTER_CODES("d256", 256)
