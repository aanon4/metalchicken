#include "load.h"

// Shared by the split-key and matrix indexed-attention kernels
// (attention/split.metal, attention/matrix.metal): block size, parameters
// and the window's first position. The matrix kernel writes the partials
// the split kernel's merge reads.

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

// The first position a query at `pos` sees (0 without a window).
static inline uint qsa_window_start(uint pos, constant QSASplitParams &p) {
    return p.window != 0 && pos + 1 > p.window ? pos + 1 - p.window : 0;
}
