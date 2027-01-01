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
///
/// An int4 tensor (`int4 != nil`, a Linear stored pack-quantized as
/// `WeightQuantization.int4Grouped`) has the logical shape [out, in]; its
/// slice holds the packed I32 words (8 values each, `dtype` .i32) and
/// `int4.scales` one BF16 scale per `groupSize` inputs. Element e (row-major
/// with `rowStride`) is word e / 8 and scale e / groupSize.
public struct GPUTensor: @unchecked Sendable {
    public struct Int4Scales: @unchecked Sendable {
        public let scales: BufferSlice
        public let groupSize: Int
        public var groupShift: Int { groupSize.trailingZeroBitCount }
        /// Of the whole matrix, also in its views (set by the tensor).
        fileprivate(set) var largestScale: LargestScale?
        var largest: LargestScale { largestScale! }
        /// The matrix in 8 bits, for prompt chunks (`numerics.linearCodesMB`).
        let narrow = LinearCodes.Holder()
        var codes: LinearCodes? { narrow.codes }
        public init(scales: BufferSlice, groupSize: Int) { (self.scales, self.groupSize) = (scales, groupSize) }
    }
    public let name: String
    public let dtype: DType
    public let shape: [Int]
    public let slice: BufferSlice
    public let rowStride: Int
    public let int4: Int4Scales?

    public init(name: String, dtype: DType, shape: [Int], slice: BufferSlice, rowStride: Int? = nil,
                int4: Int4Scales? = nil) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.slice = slice
        self.rowStride = rowStride ?? (shape.last ?? 1)
        var int4 = int4
        if let q = int4, q.largestScale == nil {
            int4!.largestScale = LargestScale(q.scales, count: (shape.first ?? 0) * self.rowStride / q.groupSize)
        }
        self.int4 = int4
    }

    /// The largest magnitude of a contiguous float tensor's values, read by the
    /// CPU; nil if one is not finite or the format is another.
    func largestMagnitude() -> Float? {
        guard int4 == nil, isContiguous, dtype == .bf16 || dtype == .f32 else { return nil }
        let p = buffer.contents() + offset
        var largest: Float = 0
        for i in 0..<elementCount {
            let v = dtype == .f32 ? p.load(fromByteOffset: i * 4, as: Float.self)
                : Float(bitPattern: UInt32(p.load(fromByteOffset: i * 2, as: UInt16.self)) << 16)
            guard v.isFinite else { return nil }
            largest = max(largest, abs(v))
        }
        return largest
    }

    public var elementCount: Int { shape.reduce(1, *) }
    /// Bytes of the weights (int4: packed values plus scales).
    public var byteCount: Int {
        guard let q = int4 else { return elementCount * dtype.byteSize }
        return elementCount / 2 + elementCount / q.groupSize * 2
    }
    public var buffer: MTLBuffer { slice.buffer }
    public var offset: Int { slice.offset }
    /// true when rows are contiguous (not a column view).
    public var isContiguous: Bool { rowStride == (shape.last ?? 1) }

    /// Byte offset of element `e` (row-major with rowStride) in the values
    /// and in the scales (int4; e on a group boundary).
    private func offsets(_ e: Int) -> (values: Int, scales: Int) {
        guard let q = int4 else { return (e * dtype.byteSize, 0) }
        precondition(e % q.groupSize == 0, "int4 view not on a group boundary")
        return (e / 2, e / q.groupSize * 2)
    }

    private func view(_ name: String, shape: [Int], at e: Int) -> GPUTensor {
        let o = offsets(e)
        var int4 = int4
        if let q = int4 {
            int4 = Int4Scales(scales: q.scales.advanced(byBytes: o.scales), groupSize: q.groupSize)
            int4!.largestScale = q.largestScale
        }
        return GPUTensor(name: name, dtype: dtype, shape: shape, slice: slice.advanced(byBytes: o.values),
                         rowStride: rowStride, int4: int4)
    }

    /// The same contiguous float elements under another shape (no copy).
    public func reshaped(_ newShape: [Int]) -> GPUTensor {
        precondition(isContiguous && int4 == nil && newShape.reduce(1, *) == elementCount, "bad reshape of \(name)")
        return GPUTensor(name: name, dtype: dtype, shape: newShape, slice: slice)
    }

    /// View of rows `r` of a 2-D tensor (no copy).
    public func rows(_ r: Range<Int>) -> GPUTensor {
        precondition(shape.count == 2 && r.lowerBound >= 0 && r.upperBound <= shape[0], "row range out of bounds")
        return view("\(name)[\(r.lowerBound)..<\(r.upperBound), :]", shape: [r.count, shape[1]], at: r.lowerBound * rowStride)
    }

    /// View of columns `c` of a 2-D tensor (no copy; rows become strided;
    /// int4: whole groups only). All columns: the tensor itself.
    public func columns(_ c: Range<Int>) -> GPUTensor {
        precondition(shape.count == 2 && c.lowerBound >= 0 && c.upperBound <= shape[1], "column range out of bounds")
        if c == 0..<shape[1] { return self }
        if let q = int4 { precondition(c.count % q.groupSize == 0, "int4 column view not of whole groups") }
        return view("\(name)[:, \(c.lowerBound)..<\(c.upperBound)]", shape: [shape[0], c.count], at: c.lowerBound)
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
    /// Asked before each file is locked. Set before the weights are used.
    var memory = SystemMemory.current
    /// Where hyper-connections make their projections in 8 bits, if they do (`numerics.hyperBits`). Set before they are read.
    var narrowsHyper: MetalContext?
    /// Linears in 8 bits (`narrow`), in memory of their own.
    var narrowed: MTLBuffer?
    private var narrowedLocked = false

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

    public struct LockResult: Sendable, Equatable {
        public var locked = 0
        public var refused = 0
        /// Why locking stopped, when the Mac is short of memory.
        public var shortage: String?
    }

    /// Files `lockGPUFiles` locks (if they hold GPU tensors): not the token
    /// embedding, nor tables read on the CPU.
    static func staysInMemory(_ f: SafeTensorsFile) -> Bool {
        let n = f.url.lastPathComponent
        return !n.hasPrefix("embed-") && !n.hasPrefix("ngram-")
    }

    /// Wires the files wrapped as GPU buffers into memory, so their weights
    /// are never re-read from disk: on a model whose weights barely fit,
    /// macOS otherwise drops routed-expert pages between tokens (Qwen4 on
    /// 32 GB: 2.2 -> 11 tok/s). Token-embedding files (`embed-*`, written by
    /// the converter) stay unlocked: one row per token is read, so their
    /// pages are worth little next to the system's wire limit. Locks file
    /// by file; returns the bytes locked (including files already locked)
    /// and those the limit refused. Calling it again retries refused files.
    /// Stops where the whole Mac runs short of memory (`shortage`: the model
    /// must not run then, as the GPU would wire the rest).
    @discardableResult
    public func lockGPUFiles() -> LockResult {
        lock.lock(); defer { lock.unlock() }
        var r = LockResult()
        for f in store.files where fileBuffers[ObjectIdentifier(f)] != nil && Self.staysInMemory(f) {
            let key = ObjectIdentifier(f)
            if lockedFiles.contains(key) { r.locked += f.mappedByteCount; continue }
            if r.shortage == nil { r.shortage = memory.shortage(adding: f.mappedByteCount, waiting: 2) }
            if r.shortage == nil, (try? f.lockInMemory()) != nil {
                lockedFiles.insert(key)
                r.locked += f.mappedByteCount
            } else {
                r.refused += f.mappedByteCount
            }
        }
        if let b = narrowed {
            if !narrowedLocked, r.shortage == nil {
                r.shortage = memory.shortage(adding: b.length, waiting: 2)
                narrowedLocked = r.shortage == nil && mlock(b.contents(), b.length) == 0
            }
            if narrowedLocked { r.locked += b.length } else { r.refused += b.length }
        }
        return r
    }

    /// Undoes `lockGPUFiles`: the mappings stay, but macOS may reclaim
    /// their pages (re-read from the files when next touched).
    public func unlockGPUFiles() {
        lock.lock(); defer { lock.unlock() }
        for f in store.files where lockedFiles.contains(ObjectIdentifier(f)) { f.unlockFromMemory() }
        lockedFiles = []
        if narrowedLocked, let b = narrowed { munlock(b.contents(), b.length) }
        narrowedLocked = false
    }

    /// Bytes currently locked by `lockGPUFiles`.
    public var lockedBytes: Int {
        lock.lock(); defer { lock.unlock() }
        return store.files.filter { lockedFiles.contains(ObjectIdentifier($0)) }.reduce(narrowedLocked ? narrowed!.length : 0) { $0 + $1.mappedByteCount }
    }

    /// Looks up a tensor, optionally checking its shape.
    /// A Linear's weight [out, in]: `<prefix>.weight` (float), or its int4
    /// form (`<prefix>.weight_packed` / `weight_scale`, checked against
    /// `weight_shape` when present) under an int4 quantization_config.
    public func linear(_ prefix: String, out: Int, in inn: Int, quantization: WeightQuantization?) throws -> GPUTensor {
        let m = try ExpertMatrix.load(self, prefix: prefix, out: out, in: inn, quantization: quantization)
        if case .fp4 = m.format { throw ConfigError.unsupported("fp4 '\(prefix)': only routed experts may be fp4") }
        guard let scales = m.scales, case .int4(let group) = m.format else { return m.values }
        guard group > 0, group & (group - 1) == 0 else {
            throw ConfigError.unsupported("int4 '\(prefix)': group size \(group) is not a power of two")
        }
        return GPUTensor(name: prefix + ".weight", dtype: .i32, shape: [out, inn], slice: m.values.slice,
                         int4: .init(scales: scales.slice, groupSize: group))
    }

    /// A small tensor copied as F32 into a buffer of its own (whatever its
    /// stored float type), for kernels that take one type for several
    /// tensors stored in different ones.
    /// An F32 tensor of `count` copies of `value`, not from the checkpoint:
    /// the weight of a norm stored without one (value 1 - the norm's offset,
    /// so offset + w is exactly 1).
    public func constant(_ name: String, value: Float, count: Int) throws -> GPUTensor {
        let v = [Float](repeating: value, count: count)
        guard let b = device.makeBuffer(bytes: v, length: count * 4, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed(name)
        }
        return GPUTensor(name: name, dtype: .f32, shape: [count], slice: BufferSlice(b))
    }

    public func floatCopy(_ name: String, shape: [Int]) throws -> GPUTensor {
        let v = try store.floats(name)
        guard v.count == shape.reduce(1, *) else { throw EngineError.shapeMismatch(name, expected: shape, actual: [v.count]) }
        guard let b = device.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed(name)
        }
        return GPUTensor(name: name, dtype: .f32, shape: shape, slice: BufferSlice(b))
    }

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
