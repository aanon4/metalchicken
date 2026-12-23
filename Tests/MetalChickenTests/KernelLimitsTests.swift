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
