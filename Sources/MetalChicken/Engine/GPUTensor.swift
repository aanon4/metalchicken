import Foundation
import Metal

/// A region of an MTLBuffer.
public struct BufferSlice: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let offset: Int

    public init(_ buffer: MTLBuffer, offset: Int = 0) {
        self.buffer = buffer
        self.offset = offset
    }

    public func advanced(byBytes n: Int) -> BufferSlice { BufferSlice(buffer, offset: offset + n) }
}

/// A weight tensor resident on the GPU, usually aliasing the memory-mapped file.
/// A 2-D tensor may be a view of a larger one: `rowStride` (elements between
/// rows) can exceed `shape[1]` when the view selects a column range.
public struct GPUTensor: @unchecked Sendable {
    public let name: String
    public let dtype: DType
    public let shape: [Int]
    public let slice: BufferSlice
    public let rowStride: Int

    public init(name: String, dtype: DType, shape: [Int], slice: BufferSlice, rowStride: Int? = nil) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.slice = slice
        self.rowStride = rowStride ?? (shape.last ?? 1)
    }

    public var elementCount: Int { shape.reduce(1, *) }
    public var byteCount: Int { elementCount * dtype.byteSize }
    public var buffer: MTLBuffer { slice.buffer }
    public var offset: Int { slice.offset }
    /// true when rows are contiguous (not a column view).
    public var isContiguous: Bool { rowStride == (shape.last ?? 1) }

    /// View of rows `r` of a 2-D tensor (no copy).
    public func rows(_ r: Range<Int>) -> GPUTensor {
        precondition(shape.count == 2 && r.lowerBound >= 0 && r.upperBound <= shape[0], "row range out of bounds")
        return GPUTensor(name: "\(name)[\(r.lowerBound)..<\(r.upperBound), :]", dtype: dtype, shape: [r.count, shape[1]],
                         slice: slice.advanced(byBytes: r.lowerBound * rowStride * dtype.byteSize), rowStride: rowStride)
    }

    /// View of columns `c` of a 2-D tensor (no copy; rows become strided).
    public func columns(_ c: Range<Int>) -> GPUTensor {
        precondition(shape.count == 2 && c.lowerBound >= 0 && c.upperBound <= shape[1], "column range out of bounds")
        return GPUTensor(name: "\(name)[:, \(c.lowerBound)..<\(c.upperBound)]", dtype: dtype, shape: [shape[0], c.count],
                         slice: slice.advanced(byBytes: c.lowerBound * dtype.byteSize), rowStride: rowStride)
    }
}

public enum EngineError: Error, CustomStringConvertible {
    case unsupportedDType(String, DType)
    case shapeMismatch(String, expected: [Int], actual: [Int])
    case bufferCreationFailed(String)
    case contextFull(Int, Int)

    public var description: String {
        switch self {
        case .unsupportedDType(let n, let d): "tensor '\(n)': dtype \(d.rawValue) not supported by this op"
        case .shapeMismatch(let n, let e, let a): "tensor '\(n)': expected shape \(e), found \(a)"
        case .bufferCreationFailed(let what): "could not create Metal buffer for \(what)"
        case .contextFull(let need, let max): "context of \(need) tokens exceeds session maximum \(max)"
        }
    }
}

/// Model weights exposed as GPU tensors. Each safetensors file is wrapped in
/// one no-copy MTLBuffer and tensors are views into it. Metal requires a
/// device-buffer offset to be aligned to the type the shader reads (4 bytes
/// minimum); a tensor that is not aligned as requested is copied into its own
/// buffer instead. Vectorised kernels can ask for a larger alignment.
public final class ModelWeights: @unchecked Sendable {
    public let store: WeightStore
    public let device: MTLDevice
    private var fileBuffers: [ObjectIdentifier: MTLBuffer] = [:]
    private var copies: [String: MTLBuffer] = [:]
    private let lock = NSLock()
    /// Files locked by `lockGPUFiles` (Darwin counts mlock calls per page,
    /// so each file is locked at most once and unlocked once).
    private var lockedFiles: Set<ObjectIdentifier> = []

    /// Default required offset alignment: Metal's minimum for device buffers.
    public static let defaultAlignment = 4

    /// Number of tensors that had to be copied (for diagnostics/tests).
    public var copiedTensorCount: Int { lock.lock(); defer { lock.unlock() }; return copies.count }

    public init(store: WeightStore, device: MTLDevice) {
        self.store = store
        self.device = device
    }

    public func contains(_ name: String) -> Bool { store.contains(name) }

    /// Files wrapped as GPU buffers so far (only those holding a GPU tensor).
    var gpuFileNames: Set<String> {
        lock.lock(); defer { lock.unlock() }
        return Set(store.files.filter { fileBuffers[ObjectIdentifier($0)] != nil }.map { $0.url.lastPathComponent })
    }

    /// Wires the files wrapped as GPU buffers into memory, so their weights
    /// are never re-read from disk: on a model whose weights barely fit,
    /// macOS otherwise drops routed-expert pages between tokens (Qwen4 on
    /// 32 GB: 2.2 -> 11 tok/s). Token-embedding files (`embed-*`, written by
    /// the converter) stay unlocked: one row per token is read, so their
    /// pages are worth little next to the system's wire limit. Locks file
    /// by file; returns the bytes locked (including files already locked)
    /// and those the limit refused. Calling it again retries refused files.
    @discardableResult
    public func lockGPUFiles() -> (locked: Int, refused: Int) {
        lock.lock(); defer { lock.unlock() }
        var locked = 0, refused = 0
        for f in store.files where fileBuffers[ObjectIdentifier(f)] != nil && !f.url.lastPathComponent.hasPrefix("embed-") {
            let key = ObjectIdentifier(f)
            if lockedFiles.contains(key) { locked += f.mappedByteCount; continue }
            if (try? f.lockInMemory()) != nil {
                lockedFiles.insert(key)
                locked += f.mappedByteCount
            } else {
                refused += f.mappedByteCount
            }
        }
        return (locked, refused)
    }

    /// Undoes `lockGPUFiles`: the mappings stay, but macOS may reclaim
    /// their pages (re-read from the files when next touched).
    public func unlockGPUFiles() {
        lock.lock(); defer { lock.unlock() }
        for f in store.files where lockedFiles.contains(ObjectIdentifier(f)) { f.unlockFromMemory() }
        lockedFiles = []
    }

    /// Bytes currently locked by `lockGPUFiles`.
    public var lockedBytes: Int {
        lock.lock(); defer { lock.unlock() }
        return store.files.filter { lockedFiles.contains(ObjectIdentifier($0)) }.reduce(0) { $0 + $1.mappedByteCount }
    }

    /// Looks up a tensor, optionally checking its shape.
    public func tensor(_ name: String, shape: [Int]? = nil,
                       alignment: Int = ModelWeights.defaultAlignment) throws -> GPUTensor {
        let file = try store.file(for: name)
        let info = try file.info(name)
        if let shape, shape != info.shape {
            throw EngineError.shapeMismatch(name, expected: shape, actual: info.shape)
        }
        lock.lock(); defer { lock.unlock() }
        if info.fileOffset % alignment == 0 {
            let key = ObjectIdentifier(file)
            if fileBuffers[key] == nil {
                guard let b = file.makeBuffer(device: device) else {
                    throw EngineError.bufferCreationFailed(file.url.lastPathComponent)
                }
                fileBuffers[key] = b
            }
            return GPUTensor(name: name, dtype: info.dtype, shape: info.shape,
                             slice: BufferSlice(fileBuffers[key]!, offset: info.fileOffset))
        }
        // Copies are page-aligned, so they satisfy any alignment.
        if copies[name] == nil {
            let bytes = try file.bytes(name)
            guard let b = device.makeBuffer(bytes: bytes.baseAddress!, length: max(bytes.count, 4),
                                            options: .storageModeShared)
            else { throw EngineError.bufferCreationFailed(name) }
            copies[name] = b
        }
        return GPUTensor(name: name, dtype: info.dtype, shape: info.shape, slice: BufferSlice(copies[name]!))
    }
}
