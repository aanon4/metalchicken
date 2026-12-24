import Metal
import Testing
@testable import MetalChicken

/// Engine kernels are found by name: the index built from the sources must
/// list exactly the functions each compiled library has, each in one file.
@Suite struct KernelIndexTests {
    @Test func engineFilesAreFound() {
        let files = MetalContext.engineKernelFiles
        #expect(files.count >= 20, "\(files)")
        #expect(files.allSatisfy { f in MetalContext.engineKernelDirectories.contains { f.hasPrefix($0 + "/") } })
        #expect(!files.contains { $0.hasPrefix("drafts/") || $0.hasPrefix("include/") })
    }

    @Test(arguments: MetalContext.engineKernelFiles)
    func indexMatchesCompiledLibrary(file: String) throws {
        let lib = try MetalContext().library(file)
        let indexed = Set(MetalContext.kernelIndex.filter { $0.value.contains(file) }.keys)
        #expect(indexed == Set(lib.functionNames), "\(file): index \(indexed.sorted()) vs compiled \(lib.functionNames.sorted())")
        #expect(!(try MetalContext.kernelSource(file)).contains("#include \""), "\(file): unexpanded include")
    }

    @Test func everyKernelNameIsInOneFile() {
        let dup = MetalContext.kernelIndex.filter { $0.value.count > 1 }
        #expect(dup.isEmpty, "\(dup)")
    }

    /// A header included twice (directly and through another header) is
    /// pasted once; a missing include is an error naming it.
    @Test func includesExpandOnce() throws {
        let src = try MetalContext.kernelSource("core/linear")
        #expect(src.components(separatedBy: "struct LinearParams {").count == 2)
        #expect(throws: MetalChickenError.self) { try MetalContext.kernelSource("core/no_such_file") }
    }
}
