#include <metal_stdlib>
using namespace metal;

// Included by every engine kernel file.

// bfloat16 is the top half of a float32: conversion by shifting is exact.
static inline float bf16(ushort v) { return as_type<float>(uint(v) << 16); }

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu_f(float x) { return x * sigmoid_f(x); }
// torch.nn.functional.softplus (beta 1, threshold 20).
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }
