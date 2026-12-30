// Parameters shared by the reference and fast MoE kernels (MoEFFN mirrors
// them on the host).

struct RouterParams {
    uint tokens;
    uint experts;
    uint topK;
    uint groups;
    uint topKGroups;
    uint hasBias;
    uint normalize;
    float scaling;
    uint softmax;    // 1: softmax over all experts (Qwen), 0: sigmoid (DeepSeek)
    uint groupMax;   // 1: groups ranked by their best score (DeepSeek-V2), 0: by their top-2 sum
};

// Per expert: GPU addresses of its gate [inter, hidden], up [inter, hidden]
// and down [hidden, inter] weights, and of its float biases (gpt-oss; null
// when the experts have none: then nothing is added).
template <typename T>
struct ExpertPtrs {
    device const T *gate;
    device const ushort *gateScale;   // null unless the format has scales
    device const T *up;
    device const ushort *upScale;
    device const T *down;
    device const ushort *downScale;
    device const float *gateBias;     // [inter]; null: no biases (all three)
    device const float *upBias;       // [inter]
    device const float *downBias;     // [hidden]
};

struct ExpertParams {
    uint tokens;
    uint topK;
    uint hidden;
    uint inter;
    uint group;   // int4 scale group size (0 for float formats)
    uint act;     // 0: silu(g) * u; 1: gpt-oss clamped GLU (alpha, limit); 2: relu(g) * u
    float alpha;
    float limit;
    uint xLength;    // moe/experts_lanes: x's powers of two bound the rows' lengths, not only their values
};

// The routed experts' activation of unit i from its gate and up products
// (biases added first, as transformers adds them to the products): SiLU
// GLU, or gpt-oss's g = min(g, limit), u = clamp(u, -limit, limit),
// g * sigmoid(alpha g) * (u + 1).
template <typename T>
static inline float expert_glu(thread const ExpertPtrs<T> &e, uint i, float g, float u, constant ExpertParams &p) {
    if (e.gateBias != nullptr) { g += e.gateBias[i]; u += e.upBias[i]; }
    if (p.act == 0) return (g / (1.0f + exp(-g))) * u;
    // Ungated relu2 experts (Nemotron-H) run with gate = up: relu(u) * u = relu(u)^2.
    if (p.act == 2) return max(g, 0.0f) * u;
    g = min(g, p.limit);
    u = clamp(u, -p.limit, p.limit);
    return (g / (1.0f + exp(-p.alpha * g))) * (u + 1.0f);
}

// A down product of output o, plus its bias.
template <typename T>
static inline float expert_down(thread const ExpertPtrs<T> &e, uint o, float a) {
    return e.downBias != nullptr ? a + e.downBias[o] : a;
}
