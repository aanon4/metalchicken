// Archived 2026-12-31, not compiled or tested: see Archive/README.md.
//
// Hyper-connection reads with 4-bit down and up projections. They were right (the bits of the
// dequantised weights) but 4 bits there broke Qwen4's answers, so the converter never writes
// them. Not a file of its own: each line belongs at the end of the file named above it.

// ---- hyper/hyper_decode.metal
INSTANTIATE_HC_PRODUCTS("bf16", ushort, "int4", DecodeInt4)
INSTANTIATE_HC_PRODUCTS("f32", float, "int4", DecodeInt4)

// ---- hyper/hyper_tensor.metal
INSTANTIATE_HC_UP_MIX_TENSOR("int4", XLInt4, uint)

// ---- hyper/hyper.metal
// int4 down projection beside the float inject projection.
INSTANTIATE_HC_DOWN("hc_down_inject_int4_f32", Load8Int4, uint, Load8F32, float)
INSTANTIATE_HC_DOWN("hc_down_inject_int4_bf16", Load8Int4, uint, Load8BF16, ushort)
INSTANTIATE_HC_UP("int4", "1", Load8Int4, uint, 1)
INSTANTIATE_HC_UP("int4", "2", Load8Int4, uint, 2)
INSTANTIATE_HC_UP("int4", "4", Load8Int4, uint, 4)
INSTANTIATE_HC_UP("int4", "8", Load8Int4, uint, 8)
