#include "../include/core.h"

// ---- embedding --------------------------------------------------------------

struct EmbeddingParams {
    uint tokens;
    uint hidden;
    uint vocab;
};

// out[t, :] = table[ids[t], :]. Grid: (hidden, tokens).
template <typename L>
kernel void embedding(device const typename L::storage *table [[buffer(0)]],
                      device const int *ids                   [[buffer(1)]],
                      device float *out                       [[buffer(2)]],
                      constant EmbeddingParams &p             [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, t = gid.y;
    if (h >= p.hidden || t >= p.tokens) return;
    int id = ids[t];
    out[t * p.hidden + h] = (id >= 0 && uint(id) < p.vocab) ? L::load(table, uint(id) * p.hidden + h) : 0.0f;
}

template [[host_name("embedding_f32")]] kernel void embedding<LoadF32>(
    device const float *, device const int *, device float *, constant EmbeddingParams &, uint2);
template [[host_name("embedding_bf16")]] kernel void embedding<LoadBF16>(
    device const ushort *, device const int *, device float *, constant EmbeddingParams &, uint2);
