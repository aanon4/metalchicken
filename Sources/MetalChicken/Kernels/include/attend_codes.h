// Queries, keys and values in 8 bits (`numerics.attentionBits`): a head's values as
// int8 codes, its largest as 127, and the scale to multiply them by.

// What brings a head whose largest value is m to codes. Next to nothing is nothing.
static inline float code_factor(float m) { return m > 0x1p-60f ? 127.0f / m : 0.0f; }

// A lane's N x 4 values v of a head (four at 32 i + lane; past the end 0) to `codes`; the head's scale.
template <uint N>
static inline float store_codes(thread const float4 *v, device char4 *codes, uint fours, uint lane) {
    float m = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float4 a = abs(v[i]);
        m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
    }
    m = simd_max(m);
    float f = code_factor(m);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) if (32 * i + lane < fours) codes[32 * i + lane] = char4(rint(v[i] * f));
    return m / 127.0f;
}
