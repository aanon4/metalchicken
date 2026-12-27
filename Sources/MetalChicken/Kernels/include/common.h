#include <metal_stdlib>
using namespace metal;

// Included by every engine kernel file.

// bfloat16 is the top half of a float32: conversion by shifting is exact.
static inline float bf16(ushort v) { return as_type<float>(uint(v) << 16); }
// float32 to bfloat16, rounded to nearest even (as torch); NaN stays a quiet NaN.
static inline ushort bf16_round(float x) {
    uint u = as_type<uint>(x);
    if (isnan(x)) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu_f(float x) { return x * sigmoid_f(x); }
// The gated MLP's activation of the gate value (an ungated MLP's of its
// up value): 0 SiLU (written as the swiglu kernels always have), 1 GELU
// with the tanh approximation (torch's gelu(approximate="tanh"), Gemma),
// 3 squared ReLU (Nemotron-H's relu2).
static inline float glu_act(float g, uint act) {
    if (act == 3u) {
        float r = max(g, 0.0f);
        return r * r;
    }
    if (act == 1u) {
        float u = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + precise::tanh(u));
    }
    return g / (1.0f + exp(-g));
}
// torch.nn.functional.softplus (beta 1, threshold 20).
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }
