// Parameters shared by the reference and fast MLA kernels (MLAAttention
// mirrors them on the host).

struct AbsorbQParams {
    uint tokens;
    uint heads;
    uint nope;
    uint vDim;
    uint qkHead;
    uint kvLora;
};
