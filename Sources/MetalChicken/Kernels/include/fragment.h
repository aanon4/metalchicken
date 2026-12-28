// An 8 x 8 fragment of the KV cache as float (BF16 fragments converted
// element by element: the same shape keeps each thread's elements).
static inline void kv_fragment(thread simdgroup_float8x8 &f, device const float *p, uint stride, ulong2 origin,
                               bool transpose) {
    simdgroup_load(f, p, stride, origin, transpose);
}
static inline void kv_fragment(thread simdgroup_float8x8 &f, device const ushort *p, uint stride, ulong2 origin,
                               bool transpose) {
    simdgroup_bfloat8x8 b;
    simdgroup_load(b, (device const bfloat *)p, stride, origin, transpose);
    f.thread_elements()[0] = float(b.thread_elements()[0]);
    f.thread_elements()[1] = float(b.thread_elements()[1]);
}
