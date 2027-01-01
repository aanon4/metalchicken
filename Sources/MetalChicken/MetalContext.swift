import CryptoKit
import Foundation
import Metal

public enum MetalChickenError: Error, CustomStringConvertible {
    case noDevice
    case noCommandQueue
    case kernelSourceNotFound(String)
    case functionNotFound(String)
    case duplicateKernel(String, [String])
    case bufferAllocationFailed(Int)
    case commandBufferFailed(String)
    /// The Mac has too little free memory for a model (see `SystemMemory`).
    case outOfMemory(String)

    public var description: String {
        switch self {
        case .noDevice: "No Metal device available"
        case .noCommandQueue: "Failed to create a Metal command queue"
        case .kernelSourceNotFound(let name): "Kernel source '\(name).metal' not found in bundle"
        case .functionNotFound(let name): "Kernel function '\(name)' not found in library"
        case .duplicateKernel(let name, let files): "Kernel function '\(name)' is defined in several files: \(files)"
        case .bufferAllocationFailed(let bytes): "Failed to allocate Metal buffer of \(bytes) bytes"
        case .commandBufferFailed(let msg): "Command buffer failed: \(msg)"
        case .outOfMemory(let msg): msg
        }
    }
}

/// Owns the Metal device and command queue, the device description and the
/// kernel tuning, and compiles kernel libraries from the `.metal` sources
/// bundled with the package (with the tuning's macros).
public final class MetalContext: @unchecked Sendable {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let info: DeviceInfo
    /// Kernel choices and tuning for everything built on this context.
    public let tuning: KernelTuning
    /// Where `tuning` came from (built-in, file).
    public let tuningSource: String

    private var libraries: [String: MTLLibrary] = [:]
    private var libraryLocks: [String: NSLock] = [:]
    private let lock = NSLock()
    private var laneLayouts: [String: Bool] = [:]
    private let laneLock = NSLock()

    /// `tuning` nil: `KernelTuning.resolve` (built-in values for this device,
    /// overlaid with a tuning file if one applies).
    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice(), tuning: KernelTuning? = nil) throws {
        guard let device else { throw MetalChickenError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw MetalChickenError.noCommandQueue }
        self.device = device
        self.queue = queue
        info = DeviceInfo(device: device)
        if let tuning {
            try tuning.validate(for: info)
            self.tuning = tuning
            tuningSource = "explicit"
        } else {
            (self.tuning, tuningSource) = try KernelTuning.resolve(for: info)
        }
    }

    /// The bundled kernel sources: `Kernels/` in the package resources.
    static var kernelsRoot: URL { Bundle.module.resourceURL!.appendingPathComponent("Kernels", isDirectory: true) }

    /// Source text of a bundled kernel file, named by its path under
    /// `Kernels/` without the extension (e.g. "basic", "moe/router_fast").
    /// `#include "relative/path.h"` lines are replaced by that file's text
    /// (each file once), because the runtime compiler sees one source string.
    public static func kernelSource(_ name: String) throws -> String {
        var seen = Set<String>()
        func expand(_ url: URL, _ display: String) throws -> String {
            guard let text = try? String(contentsOf: url, encoding: .utf8) else {
                throw MetalChickenError.kernelSourceNotFound(display)
            }
            var out: [Substring] = []
            for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
                let t = line.trimmingCharacters(in: .whitespaces)
                if t.hasPrefix("#include \""), t.hasSuffix("\""), t.count > 11 {
                    let rel = String(t.dropFirst(10).dropLast())
                    let target = url.deletingLastPathComponent().appendingPathComponent(rel).standardizedFileURL
                    if seen.insert(target.path).inserted {
                        out.append(Substring(try expand(target, rel)))
                    }
                } else {
                    out.append(line)
                }
            }
            return out.joined(separator: "\n")
        }
        return try expand(kernelsRoot.appendingPathComponent(name + ".metal"), name)
    }

    /// Compiles (once, then caches) the library for a bundled kernel file.
    public func library(_ name: String) throws -> MTLLibrary {
        // One lock per file: compiling one (in the background,
        // `Model.prepareKernels`) does not hold up the others.
        lock.lock()
        let fileLock = libraryLocks[name] ?? NSLock()
        libraryLocks[name] = fileLock
        lock.unlock()
        fileLock.lock(); defer { fileLock.unlock() }
        if let lib = lock.withLock({ libraries[name] }) { return lib }
        let options = MTLCompileOptions()
        options.mathMode = .safe
        options.preprocessorMacros = tuning.kernelMacros
        options.languageVersion = .version4_1
        let lib = try device.makeLibrary(source: try Self.kernelSource(name), options: options)
        lock.withLock { libraries[name] = lib }
        return lib
    }

    /// Builds a compute pipeline for `function` in the bundled kernel file `file`.
    public func pipeline(file: String, function: String) throws -> MTLComputePipelineState {
        let lib = try library(file)
        guard let fn = lib.makeFunction(name: function) else {
            throw MetalChickenError.functionNotFound(function)
        }
        return try device.makeComputePipelineState(function: fn)
    }

    /// Whether this GPU's matrix registers are laid out as include/lanes.h
    /// assumes (Apple does not document it): asked of the GPU once; without
    /// it `.tensor` stages int4 experts instead.
    var hasLaneLayout: Bool { hasLayout("moe_lane_layout") }
    /// ... and with BF16 weights in them (core/linear_decode.metal).
    var hasDecodeLayout: Bool { hasLaneLayout && hasLayout("linear_decode_layout") }
    /// The same for products of int8 values (include/int8.h).
    var hasInt8Layout: Bool { hasLaneLayout && hasLayout("int8_layout") }
    /// ... of halves by int8 weights, beside those (hyper/hyper_decode.metal).
    var hasHyperLayout: Bool { hasDecodeLayout && hasInt8Layout && hasLayout("hc_int8_layout") }
    /// The same for general attention's (attention/attend_tensor.metal).
    var hasAttendLayout: Bool { hasLayout("qsa_attend_layout") }
    /// ... in 8 bits (attention/attend_int8.metal).
    var hasInt8AttendLayout: Bool { hasAttendLayout && hasInt8Layout && hasLayout("qsa_attend_int8_layout") }

    private func hasLayout(_ kernel: String) -> Bool {
        laneLock.withLock {
            if let known = laneLayouts[kernel] { return known }
            let ok = (try? checkLayout(kernel)) ?? false
            laneLayouts[kernel] = ok
            return ok
        }
    }
    private func checkLayout(_ kernel: String) throws -> Bool {
        guard info.supports("apple10") else { return false }
        let p = try pipeline(function: kernel)
        guard p.threadExecutionWidth == 32, let out = device.makeBuffer(length: 128, options: .storageModeShared),
              let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return false }
        enc.setComputePipelineState(p)
        enc.setBuffer(out, offset: 0, index: 0)
        // Whoever asks first may be encoding a lane, which this launch is no part of.
        Overlap.$stage.withValue(nil) {
            enc.launchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return false }
        return UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: UInt32.self), count: 32).allSatisfy { $0 == 1 }
    }

    /// Builds a compute pipeline for an engine kernel, found by name in
    /// `kernelIndex`.
    public func pipeline(function: String) throws -> MTLComputePipelineState {
        try pipeline(file: try Self.kernelFile(for: function), function: function)
    }

    /// Directories of engine kernels under `Kernels/`. `include/` holds shared
    /// headers.
    public static let engineKernelDirectories = ["core", "attention", "mla", "moe", "recurrent", "hyper", "blockdraft"]

    /// Engine kernel files ("core/linear", ...), sorted.
    public static let engineKernelFiles: [String] = {
        let fm = FileManager.default
        return engineKernelDirectories.flatMap { dir -> [String] in
            let names = (try? fm.contentsOfDirectory(atPath: kernelsRoot.appendingPathComponent(dir).path)) ?? []
            return names.filter { $0.hasSuffix(".metal") }.map { "\(dir)/\($0.dropLast(6))" }
        }.sorted()
    }()

    /// Files using Metal 4 TensorOps: compiled only for `KernelFamily.tensor`,
    /// which `KernelTuning.validate(for:)` allows on GPUs with neural accelerators.
    static let tensorKernelFiles: Set<String> = ["attention/attend_int8", "attention/attend_step", "attention/attend_tensor", "attention/indexer_chunk", "attention/indexer_step", "attention/prep_tensor",
                                                  "core/linear_codes", "core/linear_decode", "core/linear_int8", "core/linear_lanes", "core/linear_tall", "core/linear_tensor", "hyper/hyper_decode", "hyper/hyper_int8", "hyper/hyper_tensor", "hyper/ngram_int8",
                                                  "moe/experts_tensor", "moe/experts_direct", "moe/experts_int8", "moe/experts_lanes",
                                                  "recurrent/deltanet_gate_tensor", "recurrent/deltanet_tensor", "recurrent/deltanet_tensor_prep"]

    /// The engine kernel files this device can use.
    static func kernelFiles(for device: DeviceInfo) -> [String] {
        engineKernelFiles.filter { device.supports("apple10") || !tensorKernelFiles.contains($0) }
    }

    /// Kernel function name -> the engine files defining it. Names come from
    /// non-template `kernel void NAME(`, `host_name("NAME")`, and
    /// instantiation macros whose body names kernels from their arguments
    /// (`#define M(SUFFIX, ...) ... host_name("prefix_" SUFFIX) ...` invoked
    /// as `M("f32", ...)`). KernelIndexTests checks this against the compiled
    /// libraries' function names.
    public static let kernelIndex: [String: [String]] = {
        var index: [String: [String]] = [:]
        for file in engineKernelFiles {
            guard let text = try? String(contentsOf: kernelsRoot.appendingPathComponent(file + ".metal"), encoding: .utf8)
            else { continue }
            for n in kernelNames(inSource: text) { index[n, default: []].append(file) }
        }
        return index
    }()

    /// Kernel function names a source file defines (see `kernelIndex`).
    static func kernelNames(inSource text: String) -> Set<String> {
        // Join macro continuation lines.
        let lines = text.replacingOccurrences(of: "\\\n", with: " ").split(separator: "\n").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        func identifier(_ s: Substring) -> String { String(s.prefix { $0.isLetter || $0.isNumber || $0 == "_" }) }
        /// Parenthesised, comma-separated arguments starting at `s` (just after "(").
        func arguments(_ s: Substring) -> [String] {
            var depth = 0, cur = "", out: [String] = []
            for c in s {
                if c == "(" { depth += 1 } else if c == ")" { if depth == 0 { break }; depth -= 1 }
                if c == "," && depth == 0 { out.append(cur.trimmingCharacters(in: .whitespaces)); cur = "" } else { cur.append(c) }
            }
            out.append(cur.trimmingCharacters(in: .whitespaces))
            return out
        }
        /// A host_name argument: string literals and macro parameters, concatenated.
        func evaluate(_ expr: String, _ bindings: [String: String]) -> String? {
            var out = "", rest = Substring(expr)
            while let c = rest.first {
                if c == " " { rest = rest.dropFirst(); continue }
                if c == "\"" {
                    let body = rest.dropFirst().prefix { $0 != "\"" }
                    out += body
                    rest = rest.dropFirst(body.count + 2)
                } else {
                    let id = identifier(rest)
                    guard !id.isEmpty, let v = bindings[id] else { return nil }
                    out += v
                    rest = rest.dropFirst(id.count)
                }
            }
            return out
        }
        var names = Set<String>()
        var macros: [String: (params: [String], hostNames: [String])] = [:]
        var previous = ""
        for line in lines {
            if line.hasPrefix("#define ") {
                let rest = line.dropFirst(8)
                let name = identifier(rest)
                let afterName = rest.dropFirst(name.count)
                if afterName.hasPrefix("(") {
                    let params = arguments(afterName.dropFirst())
                    var hostNames: [String] = []
                    var body = afterName
                    while let r = body.range(of: "host_name(") {
                        hostNames.append(arguments(body[r.upperBound...])[0])
                        body = body[r.upperBound...]
                    }
                    if !hostNames.isEmpty { macros[name] = (params, hostNames) }
                }
                continue
            }
            if line.hasPrefix("kernel void "), !previous.hasPrefix("template <") {
                names.insert(identifier(line.dropFirst(12)))
            }
            var rest = Substring(line)
            while let r = rest.range(of: "host_name(") {
                if let n = evaluate(arguments(rest[r.upperBound...])[0], [:]) { names.insert(n) }
                rest = rest[r.upperBound...]
            }
            let id = identifier(Substring(line))
            if let m = macros[id], line.dropFirst(id.count).hasPrefix("(") {
                let args = arguments(line.dropFirst(id.count + 1))
                var bindings: [String: String] = [:]
                for (p, a) in zip(m.params, args) where a.hasPrefix("\"") && a.hasSuffix("\"") && a.count >= 2 {
                    bindings[p] = String(a.dropFirst().dropLast())
                }
                for h in m.hostNames { if let n = evaluate(h, bindings) { names.insert(n) } }
            }
            if !line.isEmpty { previous = line }
        }
        return names
    }

    /// The engine file defining `function`; throws if none or several do.
    static func kernelFile(for function: String) throws -> String {
        guard let files = kernelIndex[function] else { throw MetalChickenError.functionNotFound(function) }
        guard files.count == 1 else { throw MetalChickenError.duplicateKernel(function, files) }
        return files[0]
    }

    /// SHA-256 (hex) of everything that decides this context's arithmetic:
    /// the `numerics` settings, the engine's kernel sources, the GPU
    /// architecture and the OS version. Cluster nodes compare it before
    /// sharing a replicated router; `performance` settings are left out
    /// (they never change results). Architecture and OS are in it because
    /// bit-equality across GPUs and Metal compilers has not been checked.
    public var numericsFingerprint: String {
        get throws {
            var h = SHA256()
            func add(_ label: String, _ data: Data) {
                h.update(data: Data("\(label):\(data.count):".utf8))
                h.update(data: data)
            }
            let e = JSONEncoder()
            e.outputFormatting = .sortedKeys
            add("numerics", try e.encode(tuning.numerics))
            for file in Self.engineKernelFiles { add(file, Data(try Self.kernelSource(file).utf8)) }
            add("architecture", Data(info.architecture.utf8))
            add("os", Data(ProcessInfo.processInfo.operatingSystemVersionString.utf8))
            return h.finalize().map { String(format: "%02x", $0) }.joined()
        }
    }

    /// Short human-readable description of the device.
    public var deviceSummary: String { info.summary }
}
