// Shared by attention/whole and attention/whole_picked (Ops.QSAWholeParams).

constant uint kQSAWholeKeyAlign = 128;   // 32 lanes x 4 keys (Ops.wholeKeyAlign)

struct QSAWholeParams {
    uint tokens;       // tokens in this pass
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;     // position of token 0
    uint ratio;        // indexer group size (positions)
    uint hasIndexer;
    uint groups;       // row width of `selected`
    uint keyBase;      // position of S's first key
    uint keys;         // S's row stride
    uint window;       // 0: none
    uint sinks;        // 1: a logit per head joins each softmax
    float scale;
};

// The first position a query at `pos` sees.
static inline uint qsa_whole_start(uint pos, constant QSAWholeParams &p) {
    return p.window != 0 && pos + 1 > p.window ? pos + 1 - p.window : 0;
}
