#include "load.h"

// Shared by the indexed-attention kernels (attention/attention_ref.metal,
// split.metal, matrix.metal, decode.metal): block size, parameters, the
// window's first position and the KV cache's element formats. The matrix
// and decode kernels write the partials the split kernel's merge reads.

constant uint kQSASplitKeys = 64;          // keys per block (Ops.qsaSplitKeys)

struct QSASplitParams {
    uint tokens;
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;       // position of token 0
    uint ratio;          // indexer group size (positions)
    uint hasIndexer;     // 0: every earlier position
    uint groups;         // row width of `selected`
    uint maxBlocks;      // partial stride: blocks per (token, head)
    float scale;
    uint window;         // sliding window (positions a query sees, its own included); 0: none
    uint sinks;          // 1: a logit per head joins each softmax (merged as a block with o = 0)
    uint headGroups;     // split kernels: threadgroups per KV head, each a range of its query heads
};

// One sequence of a batched step's multi-sequence attention: row r of q
// (and of the partials and the output) belongs to the sequence whose rows
// [row0, row0 + tokens) hold it.
struct QSASequence {
    ulong keys, values, selected;   // cache rows (KV elements), uchar flags (row 0 of this sequence)
    uint row0, tokens, startPos;
    uint groups;                    // row width of its `selected`
    uint hasIndexer;
    uint pad;
};

static inline uint qsa_find_sequence(constant QSASequence *seqs, uint count, uint r) {
    for (uint i = 0; i < count; ++i) if (r >= seqs[i].row0 && r < seqs[i].row0 + seqs[i].tokens) return i;
    return count;
}

// The first position a query at `pos` sees (0 without a window).
static inline uint qsa_window_start(uint pos, constant QSASplitParams &p) {
    return p.window != 0 && pos + 1 > p.window ? pos + 1 - p.window : 0;
}

// KV cache elements (numerics.kvCacheBF16): the template parameter KV of
// the attention kernels is LoadF32 or LoadBF16 (load.h); four consecutive
// elements (index a multiple of 4) as a float4.
static inline float4 kv_load4(device const float *p, uint i) { return *(device const float4 *)(p + i); }
static inline float4 kv_load4(device const ushort *p, uint i) {
    ushort4 u = *(device const ushort4 *)(p + i);
    return float4(bf16(u.x), bf16(u.y), bf16(u.z), bf16(u.w));
}
