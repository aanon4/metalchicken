#include "load.h"

// Shared by the indexed-attention kernels (attention/attention_ref.metal,
// merge.metal, matrix.metal, decode.metal): block size, parameters and the
// window's first position. The matrix and decode kernels write the
// partials the merge reads.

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
    uint headGroups;     // decode kernels: threadgroups per KV head, each a range of its query heads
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

// The template parameter KV of the attention kernels is the cache's element
// format: LoadF32 (load.h; the BF16 one is archived). Four consecutive elements
// (index a multiple of 4) as a float4.
static inline float4 kv_load4(device const float *p, uint i) { return *(device const float4 *)(p + i); }

// Split rows of a cache of keys or values: a position's values rounded to
// halves, then what that left, in the bytes of float32 rows. The kernels on the
// matrix units take their operands so: prompt chunks read only the first half,
// generation steps both (Ops.splitsCache).
struct SplitKV { typedef half storage; };
static inline half4 kv_load4(device const half *p, uint i) { return *(device const half4 *)(p + i); }
