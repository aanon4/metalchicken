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

    /// Kernel files stay small: one kind of kernel per file, shared pieces in
    /// include/ headers. A file past the limit is split (a new file for the
    /// new kernel family, its shared parameters in a header), not grown.
    @Test func kernelFilesStaySmall() throws {
        let limit = 400
        let root = MetalContext.kernelsRoot
        var files = MetalContext.engineKernelFiles.map { $0 + ".metal" }
        files += try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("include").path)
            .filter { $0.hasSuffix(".h") }.map { "include/" + $0 }
        #expect(files.count >= 30)
        for f in files {
            let lines = try String(contentsOf: root.appendingPathComponent(f), encoding: .utf8)
                .split(separator: "\n", omittingEmptySubsequences: false).count
            #expect(lines <= limit, "\(f): \(lines) lines (limit \(limit)): split it by kernel kind")
        }
    }

    @Test(arguments: MetalContext.engineKernelFiles)
    func indexMatchesCompiledLibrary(file: String) throws {
        let ctx = try MetalContext.accurate()
        guard MetalContext.kernelFiles(for: ctx.info).contains(file) else { return }
        let lib = try ctx.library(file)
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

    /// Each helper (struct, static inline function, constant, macro) is
    /// defined in one file only, engine files and shared headers together:
    /// shared definitions belong in Kernels/include/, and two helpers
    /// that differ must not share a name.
    @Test func everyHelperIsDefinedOnce() throws {
        let root = MetalContext.kernelsRoot
        let headers = try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("include").path)
            .filter { $0.hasSuffix(".h") }.map { "include/" + $0 }
        let files = MetalContext.engineKernelFiles.map { $0 + ".metal" } + headers
        let pattern = try NSRegularExpression(pattern:
            #"^(?:template <[^>]*>\s*)?(?:struct\s+(\w+)\s*\{|static inline [^(=]*?\b(\w+)\s*\(|constant\s+\w+\s+(\w+)\s*[=\[]|#define\s+(\w+))"#,
            options: [.anchorsMatchLines])
        var definedIn: [String: Set<String>] = [:]
        for f in files {
            let text = try String(contentsOf: root.appendingPathComponent(f), encoding: .utf8)
            for m in pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
                for g in 1...4 {
                    if let r = Range(m.range(at: g), in: text) { definedIn[String(text[r]), default: []].insert(f) }
                }
            }
        }
        #expect(definedIn.count > 80, "scanner found only \(definedIn.count) helpers")
        let dup = definedIn.filter { $0.value.count > 1 }.mapValues { $0.sorted() }
        #expect(dup.isEmpty, "defined in several files: \(dup)")
    }
}
