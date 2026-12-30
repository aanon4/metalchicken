import Testing
@testable import MetalChicken

@Suite struct BasicKernelTests {
    @Test func kernelSourceIsBundled() throws {
        let src = try MetalContext.kernelSource("basic")
        #expect(src.contains("vector_add"))
    }

    @Test func libraryCompilesAndPipelineBuilds() throws {
        let ctx = try MetalContext.accurate()
        let pipeline = try ctx.pipeline(file: "basic", function: "vector_add")
        #expect(pipeline.maxTotalThreadsPerThreadgroup > 0)
    }

    @Test(arguments: [1, 7, 256, 1000, 65_537])
    func vectorAddMatchesCPU(n: Int) throws {
        let ctx = try MetalContext.accurate()
        let a = (0..<n).map { Float($0) * 0.5 }
        let b = (0..<n).map { Float(n - $0) * 0.25 }
        let out = try gpuVectorAdd(a, b, context: ctx)
        #expect(out.count == n)
        for i in 0..<n {
            #expect(out[i] == a[i] + b[i], "mismatch at \(i)")
        }
    }
}
