#include "core.h"
#include "attention.h"

// Shared by the kernels of block drafts (blockdraft/, Engine/BlockDraftOps.swift).

struct DraftCaptureParams { uint rows, hidden, streams, outStride; };
struct DraftConvParams { uint rows, hidden, taps, group, block, stage, add; };
// Ids per block of draft_maxima (= Ops.draftMaximaBlock).
constant uint kDraftMaximaBlock = 128;
struct DraftMaximaParams { uint rows, vocab; };

// A block that goes on from a step still running (draft_follow): the step's rows of its
// session, checked guesses if `verify`, else the last of them sampled.
struct DraftFollow {
    ulong generated;            // device const int *, the first token the step samples for it
    uint row, tokens, start;    // of the step; the position of its first token
    uint base;                  // the position of the draft cache's first row
    uint verify, pad;
};
struct DraftFollowParams { uint block, mask, layers, blocks, sequences, rowBytes; };
