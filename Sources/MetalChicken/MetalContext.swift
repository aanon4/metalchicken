import Foundation
import Metal

public enum MetalChickenError: Error, CustomStringConvertible {
    case noDevice
    case noCommandQueue
    case kernelSourceNotFound(String)
    case functionNotFound(String)
    case bufferAllocationFailed(Int)
    case commandBufferFailed(String)

    public var description: String {
        switch self {
        case .noDevice: "No Metal device available"
        case .noCommandQueue: "Failed to create a Metal command queue"
        case .kernelSourceNotFound(let name): "Kernel source '\(name).metal' not found in bundle"
        case .functionNotFound(let name): "Kernel function '\(name)' not found in library"
        case .bufferAllocationFailed(let bytes): "Failed to allocate Metal buffer of \(bytes) bytes"
        case .commandBufferFailed(let msg): "Command buffer failed: \(msg)"
        }
    }
}

/// Owns the Metal device and command queue, and compiles kernel libraries
/// from the `.metal` sources bundled with the package.
public final class MetalContext: @unchecked Sendable {
    public let device: MTLDevice
    public let queue: MTLCommandQueue

    private var libraries: [String: MTLLibrary] = [:]
    private let lock = NSLock()

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let device else { throw MetalChickenError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw MetalChickenError.noCommandQueue }
        self.device = device
        self.queue = queue
    }

    /// Source text of a bundled kernel file, e.g. `kernelSource("basic")`.
    public static func kernelSource(_ name: String) throws -> String {
        guard let url = Bundle.module.url(forResource: name, withExtension: "metal", subdirectory: "Kernels") else {
            throw MetalChickenError.kernelSourceNotFound(name)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// Compiles (once, then caches) the library for a bundled kernel file.
    public func library(_ name: String) throws -> MTLLibrary {
        lock.lock(); defer { lock.unlock() }
        if let lib = libraries[name] { return lib }
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let lib = try device.makeLibrary(source: try Self.kernelSource(name), options: options)
        libraries[name] = lib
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

    /// Short human-readable description of the device.
    public var deviceSummary: String {
        let gb = Double(device.recommendedMaxWorkingSetSize) / 1_073_741_824
        var families: [String] = []
        for (fam, name) in [(MTLGPUFamily.apple7, "apple7"), (.apple8, "apple8"), (.apple9, "apple9"), (.apple10, "apple10"), (.metal4, "metal4")]
        where device.supportsFamily(fam) {
            families.append(name)
        }
        return "\(device.name), max working set \(String(format: "%.1f", gb)) GB, families: \(families.joined(separator: " "))"
    }
}
