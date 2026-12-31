// An 8 x 8 fragment of the KV cache.
static inline void kv_fragment(thread simdgroup_float8x8 &f, device const float *p, uint stride, ulong2 origin,
                               bool transpose) {
    simdgroup_load(f, p, stride, origin, transpose);
}
