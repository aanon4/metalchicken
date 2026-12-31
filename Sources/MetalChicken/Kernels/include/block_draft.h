#include "core.h"

// Shared by the kernels of block drafts (blockdraft/, Engine/BlockDraftOps.swift).

struct DraftCaptureParams { uint rows, hidden, streams, outStride; };
struct DraftConvParams { uint rows, hidden, taps, group, block, stage, add; };
// Ids per block of draft_maxima (= Ops.draftMaximaBlock).
constant uint kDraftMaximaBlock = 128;
struct DraftMaximaParams { uint rows, vocab; };
