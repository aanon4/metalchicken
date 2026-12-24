#include "load.h"
#include "moe.h"

// Reference MoE: router selection and routed-expert SwiGLU, all on the GPU
// (no CPU round trip between routing and experts).
//
// Determinism rules (CLAUDE.md): top-k breaks ties toward the lowest index;
// selected experts are emitted sorted by expert index; the routed sum runs
// in that order. Replicated routers on every node therefore agree exactly.

constant uint kMaxTopK = 16;
constant uint kMaxGroups = 64;
