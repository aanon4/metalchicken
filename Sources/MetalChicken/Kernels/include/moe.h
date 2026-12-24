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
};

// Per expert: GPU addresses of its gate [inter, hidden], up [inter, hidden]
// and down [hidden, inter] weights.
template <typename T>
struct ExpertPtrs {
    device const T *gate;
    device const ushort *gateScale;   // null unless the format has scales
    device const T *up;
    device const ushort *upScale;
    device const T *down;
    device const ushort *downScale;
};

struct ExpertParams {
    uint tokens;
    uint topK;
    uint hidden;
    uint inter;
    uint group;   // int4 scale group size (0 for float formats)
};
