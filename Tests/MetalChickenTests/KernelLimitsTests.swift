import Metal
import Testing
@testable import MetalChicken

/// Every engine kernel compiles, and its threadgroup memory fits twice over:
/// Metal shader validation shadows threadgroup memory (it reported
/// (16384 + 32) * 2 bytes for a kernel declaring 16416), so a kernel above half
/// the limit runs normally but can no longer be checked under validation.
@Suite struct KernelLimitsTests {
    @Test(arguments: MetalContext.engineKernelFiles)
    func threadgroupMemoryFits(file: String) throws {
        let ctx = try MetalContext.accurate()
        guard MetalContext.kernelFiles(for: ctx.info).contains(file) else { return }
        let lib = try ctx.library(file)
        #expect(!lib.functionNames.isEmpty)
        for name in lib.functionNames.sorted() {
            let p = try ctx.pipeline(file: file, function: name)
            #expect(2 * p.staticThreadgroupMemoryLength <= ctx.device.maxThreadgroupMemoryLength,
                    "\(file)/\(name): \(p.staticThreadgroupMemoryLength) bytes of threadgroup memory")
        }
    }
}

extension KernelLimitsTests {
    /// The decode kernels with compile-time row blocks hold more registers
    /// as the block grows (linear_swiglu_fast with 8 rows allows only 384
    /// threads per threadgroup): each allows the threads its dispatch uses.
    @Test func rowBlockKernelsAllowTheirThreadgroups() throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        for r in [1, 2, 4, 8] {
            for d in ["f32", "bf16", "int4"] {
                for base in ["linear_fast", "linear_swiglu_fast", "hc_up_mix"] where !(base == "hc_up_mix" && d == "int4") {
                    let p = try ops.pipeline("\(base)_r\(r)_\(d)")
                    #expect(p.maxTotalThreadsPerThreadgroup >= 128, "\(base)_r\(r)_\(d)")
                }
            }
        }
    }

    @Test func sharedExpertKernelsAllowTheirThreadgroups() throws {
        let ctx = try MetalContext.accurate()
        for (name, threads) in [("moe_worklist_bits", 128), ("moe_worklist_tiles", 1024), ("moe_gate_up_shared_int4", 128), ("moe_gate_up_shared_fp4", 128), ("moe_down_shared_fp4", 128), ("moe_down_shared_int4", 128)] {
            let p = try ctx.pipeline(function: name)
            #expect(p.maxTotalThreadsPerThreadgroup >= threads && p.threadExecutionWidth == 32, "\(name)")
        }
    }

    /// TensorOps tiles allow the threads they are dispatched with (experts: 4 per row).
    @Test func tensorTilesAllowTheirThreadgroups() throws {
        let ctx = try MetalContext.accurate()
        guard ctx.info.supports("apple10") else { return }
        for d in ["bf16", "int4"] {
            let p = try ctx.pipeline(file: "core/linear_tensor", function: "linear_tensor_\(d)")
            #expect(p.maxTotalThreadsPerThreadgroup >= 128 && p.threadExecutionWidth == 32)
        }
        for r in [16, 32] {
            let p = try ctx.pipeline(file: "core/linear_lanes", function: "linear_lanes_r\(r)_int4")
            #expect(p.maxTotalThreadsPerThreadgroup >= 128 && p.threadExecutionWidth == 32)
        }
        for (base, threads) in [("hc_norm_split_n1", 512), ("hc_norm_split_n4", 512), ("hc_norm_split_n8", 512),
                                ("hc_up_mix_tensor", 128)] {
            for d in base == "hc_up_mix_tensor" ? ["bf16"] : ["bf16", "f32"] {
                let p = try ctx.pipeline(file: "hyper/hyper_tensor", function: "\(base)_\(d)")
                #expect(p.maxTotalThreadsPerThreadgroup >= threads && p.threadExecutionWidth == 32, "\(base)_\(d)")
            }
        }
        for d in ["bf16", "int4"] {
            for (name, threads) in [("linear_decode", 32 * Ops.decodeRuns), ("linear_decode_swiglu", 32 * Ops.decodeRuns), ("linear_decode_two", 32 * Ops.decodeRuns), ("linear_decode_ready", 16 * Ops.decodeRuns),
                                    ("linear_decode_swiglu_two", 32 * Ops.decodeRuns), ("linear_decode_swiglu_ready", 16 * Ops.decodeRuns),
                                    ("hc_down_decode_bf16", 32 * Ops.hyperDownRuns), ("hc_down_decode_f32", 32 * Ops.hyperDownRuns),
                                    ("hc_up_mix_decode_bf16", 256), ("hc_up_mix_decode_f32", 256)] where d == "bf16" || !name.hasPrefix("hc_") {
                let p = try ctx.pipeline(function: "\(name)_\(d)")
                #expect(p.maxTotalThreadsPerThreadgroup >= threads && p.threadExecutionWidth == 32, "\(name)_\(d)")
            }
        }
        let prepare = try ctx.pipeline(function: "linear_decode_rows")
        #expect(prepare.maxTotalThreadsPerThreadgroup >= 32 * Ops.decodeRuns && prepare.threadExecutionWidth == 32)
        for n in ["n1_f32", "n8_f32", "n1_bf16", "n2_bf16", "n4_bf16", "n8_bf16"] {
            let p = try ctx.pipeline(function: "hc_norm_decode_\(n)")
            #expect(p.maxTotalThreadsPerThreadgroup >= Ops.hyperNormThreads && p.threadExecutionWidth == 32, "\(n)")
        }
        for k in ["k64", "k128"] {
            for (base, threads, kinds) in [("deltanet_tensor_prep", 128, ["", "_conv_f32", "_conv_bf16", "_conv_f32_half", "_conv_bf16_half"]),
                                           ("deltanet_tensor_scan", 64, ["", "_conv", "_conv_half"])] {
                for kind in kinds {
                    let p = try ctx.pipeline(function: "\(base)_\(k)\(kind)")
                    #expect(p.maxTotalThreadsPerThreadgroup >= threads && p.threadExecutionWidth == 32, "\(base)_\(k)\(kind)")
                }
            }
        }
        for k in ["f32", "bf16"] {
            let p = try ctx.pipeline(function: "deltanet_gate_blocks_\(k)")
            #expect(p.maxTotalThreadsPerThreadgroup >= 128 && p.threadExecutionWidth == 32, "\(k)")
        }
        for k in ["n1_f32", "n2_f32", "n4_f32", "n1_bf16", "n2_bf16", "n4_bf16"] {
            for base in ["split", "codes"] {
                let p = try ctx.pipeline(file: "recurrent/deltanet_gate_tensor", function: "deltanet_gate_\(base)_\(k)")
                #expect(p.maxTotalThreadsPerThreadgroup >= 512 && p.threadExecutionWidth == 32, "\(base) \(k)")
            }
        }
        for k in ["split_n1", "split_n2", "split_n4", "codes_n1", "codes_n2", "codes_n4"] {
            #expect(try ctx.pipeline(function: "qsa_gate_\(k)").maxTotalThreadsPerThreadgroup >= 512, "\(k)")
        }
        for name in ["linear_int8_int4", "linear_int8_short_int4", "linear_codes", "linear_codes_short", "linear_int8_int4_half", "linear_codes_half"] {
            #expect(try ctx.pipeline(function: name).maxTotalThreadsPerThreadgroup >= 128, "\(name)")
        }
        for rows in MoEFFN.tensorRowChoices {
            for base in ["moe_gate_up", "moe_up", "moe_down"] {
                let p = try ctx.pipeline(file: "moe/experts_tensor", function: "\(base)_tensor_r\(rows)_int4")
                #expect(p.maxTotalThreadsPerThreadgroup >= 4 * rows, "\(base) r\(rows)")
                #expect(p.threadExecutionWidth == 32)
            }
        }
        for name in ["linear_split_rows", "moe_split_rows", "moe_gate_up_direct_fp4", "moe_down_direct_fp4"] {
            #expect(try ctx.pipeline(function: name).threadExecutionWidth == 32, "\(name)")
        }
    }

    /// Every expert tile shape `KernelTuning.validate` accepts compiles and
    /// fits the same half-limit (moe/experts_mm.metal is compiled with its macros).
    @Test func everyAllowedExpertTileFits() throws {
        for rows in [16, 32, 64] {
            for k in [8, 16, 32] {
                var t = KernelTuning.defaults
                t.performance.expertTileRows = rows
                t.performance.expertTileK = k
                let ctx = try MetalContext(tuning: t)
                for name in try ctx.library("moe/experts_mm").functionNames.sorted() {
                    let p = try ctx.pipeline(file: "moe/experts_mm", function: name)
                    #expect(2 * p.staticThreadgroupMemoryLength <= ctx.device.maxThreadgroupMemoryLength,
                            "tile \(rows)x\(k) moe/experts_mm/\(name): \(p.staticThreadgroupMemoryLength) bytes")
                }
            }
        }
    }
}
