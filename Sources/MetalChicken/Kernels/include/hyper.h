#include "load.h"

// Hyper-connections (multi-stream residual: hyper/hyper.metal) and the
// n-gram embedding gate that writes into the streams (hyper/ngram.metal).

struct HyperParams { uint tokens, hidden, streams; };
