import Metal
import Testing
@testable import MetalChicken

/// Every engine kernel compiles, and its threadgroup memory fits twice over:
/// Metal shader validation shadows threadgroup memory (it reported
/// (16384 + 32) * 2 bytes for a kernel declaring 16416), so a kernel above half
/// the limit runs normally but can no longer be checked under validation.
@Suite struct KernelLimitsTests {
    @Test(arguments: ["ops", "attention_ref", "attention_fast", "moe_ref", "moe_fast"])
    func threadgroupMemoryFits(file: String) throws {
        let ctx = try MetalContext()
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
    /// Every expert tile shape `KernelTuning.validate` accepts compiles and
    /// fits the same half-limit (moe_fast.metal is compiled with its macros).
    @Test func everyAllowedExpertTileFits() throws {
        for rows in [16, 32, 64] {
            for k in [8, 16, 32] {
                var t = KernelTuning.defaults
                t.performance.expertTileRows = rows
                t.performance.expertTileK = k
                let ctx = try MetalContext(tuning: t)
                for name in try ctx.library("moe_fast").functionNames.sorted() {
                    let p = try ctx.pipeline(file: "moe_fast", function: name)
                    #expect(2 * p.staticThreadgroupMemoryLength <= ctx.device.maxThreadgroupMemoryLength,
                            "tile \(rows)x\(k) moe_fast/\(name): \(p.staticThreadgroupMemoryLength) bytes")
                }
            }
        }
    }
}
