import Foundation
import Metal

/// Encodes the reference kernels in `Kernels/ops.metal`. All activations are
/// float32 row-major [rows, features]; strides are in elements.
public final class Ops: @unchecked Sendable {
    public let context: MetalContext
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()

    /// Use `linear_fast` where the shapes allow (default); `false` forces the
    /// reference `linear` kernel (tests compare the two).
    public var fastLinear = true
    /// Row count from which `linear` uses the tiled matrix kernel
    /// (`linear_mm`); below it, `linear_fast`. `Int.max` disables it.
    public var matmulMinRows = 16

    public init(context: MetalContext) { self.context = context }

    /// Whether `linear_fast` can read this weight: whole 8-element words per
    /// row and, for BF16, 4-byte aligned rows.
    func fastLinearSupported(_ w: GPUTensor) -> Bool {
        guard w.shape[1] % 8 == 0 else { return false }
        switch w.dtype {
        case .f32: return true
        case .bf16: return w.rowStride % 2 == 0 && w.offset % 4 == 0
        default: return false
        }
    }

    func pipeline(_ function: String, file: String = "ops") throws -> MTLComputePipelineState {
        lock.lock(); defer { lock.unlock() }
        let key = file + "/" + function
        if let p = pipelines[key] { return p }
        let p = try context.pipeline(file: file, function: function)
        pipelines[key] = p
        return p
    }

    func weightPipeline(_ base: String, _ w: GPUTensor, file: String = "ops") throws -> MTLComputePipelineState {
        switch w.dtype {
        case .f32: try pipeline(base + "_f32", file: file)
        case .bf16: try pipeline(base + "_bf16", file: file)
        default: throw EngineError.unsupportedDType(w.name, w.dtype)
        }
    }

    // Parameter structs mirror ops.metal exactly.
    struct EmbeddingParams { var tokens, hidden, vocab: UInt32 }
    struct RMSNormParams { var rows, dim, inStride, outStride: UInt32; var eps: Float }
    struct LinearParams { var rows, inDim, outDim, inStride, outStride, wStride: UInt32 }

    static let normThreads = 256

    func set<T: BitwiseCopyable>(_ enc: MTLComputeCommandEncoder, _ value: T, index: Int) {
        var v = value
        enc.setBytes(&v, length: MemoryLayout<T>.stride, index: index)
    }

    func bind(_ enc: MTLComputeCommandEncoder, _ s: BufferSlice, _ index: Int) {
        enc.setBuffer(s.buffer, offset: s.offset, index: index)
    }

    private func dispatch2D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, width: Int, height: Int) {
        let w = min(p.threadExecutionWidth, max(width, 1))
        let h = max(1, min(p.maxTotalThreadsPerThreadgroup / w, height))
        enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }

    private func dispatch1D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, count: Int) {
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(256, p.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    /// out[t, :] = table[ids[t], :]; ids are Int32. Out-of-range ids give zeros.
    public func embedding(_ enc: MTLComputeCommandEncoder, table: GPUTensor, ids: BufferSlice,
                          out: BufferSlice, tokens: Int) throws {
        let p = try weightPipeline("embedding", table)
        enc.setComputePipelineState(p)
        enc.setBuffer(table.buffer, offset: table.offset, index: 0)
        bind(enc, ids, 1); bind(enc, out, 2)
        set(enc, EmbeddingParams(tokens: UInt32(tokens), hidden: UInt32(table.shape[1]),
                                 vocab: UInt32(table.shape[0])), index: 3)
        dispatch2D(enc, p, width: table.shape[1], height: tokens)
    }

    /// Row-wise RMSNorm with weight `w` of length `dim`.
    public func rmsNorm(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                        rows: Int, eps: Float, inStride: Int? = nil, outStride: Int? = nil) throws {
        let dim = w.elementCount
        let p = try weightPipeline("rms_norm", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, RMSNormParams(rows: UInt32(rows), dim: UInt32(dim), inStride: UInt32(inStride ?? dim),
                               outStride: UInt32(outStride ?? dim), eps: eps), index: 3)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: Self.normThreads, height: 1, depth: 1))
    }

    /// y = x @ w^T with w of shape [outDim, inDim].
    public func linear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                       rows: Int, inStride: Int? = nil, outStride: Int? = nil) throws {
        let outDim = w.shape[0], inDim = w.shape[1]
        let mm = fastLinear && rows >= matmulMinRows && fastLinearSupported(w)
        let fast = !mm && fastLinear && fastLinearSupported(w)
        let p = try weightPipeline(mm ? "linear_mm" : fast ? "linear_fast" : "linear", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, LinearParams(rows: UInt32(rows), inDim: UInt32(inDim), outDim: UInt32(outDim),
                              inStride: UInt32(inStride ?? inDim), outStride: UInt32(outStride ?? outDim),
                              wStride: UInt32(w.rowStride)), index: 3)
        if mm {
            let tile = 32   // kMMRows = kMMOuts in ops.metal
            enc.dispatchThreadgroups(MTLSize(width: (outDim + tile - 1) / tile, height: (rows + tile - 1) / tile, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if fast {
            let outs = 4, rowsPer = 8   // kLinOutsPerGroup, kLinRows in ops.metal
            enc.dispatchThreadgroups(MTLSize(width: (outDim + outs - 1) / outs, height: (rows + rowsPer - 1) / rowsPer, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32 * outs, height: 1, depth: 1))
        } else {
            dispatch2D(enc, p, width: outDim, height: rows)
        }
    }

    /// out = silu(gate) * up, element-wise over `count` floats.
    public func swiglu(_ enc: MTLComputeCommandEncoder, gate: BufferSlice, up: BufferSlice,
                       out: BufferSlice, count: Int) throws {
        let p = try pipeline("swiglu")
        enc.setComputePipelineState(p)
        bind(enc, gate, 0); bind(enc, up, 1); bind(enc, out, 2)
        set(enc, UInt32(count), index: 3)
        dispatch1D(enc, p, count: count)
    }

    /// Greedy sampling on the GPU: argmax of `logits` (lowest index wins ties,
    /// NaN never wins) written as Int32 to `nextID` and to
    /// `generated[outIndex]`.
    public func argmaxSample(_ enc: MTLComputeCommandEncoder, logits: BufferSlice, vocab: Int,
                             nextID: BufferSlice, generated: BufferSlice, outIndex: Int) throws {
        struct ArgmaxParams { var vocab, outIndex: UInt32 }
        let p = try pipeline("argmax_sample")
        enc.setComputePipelineState(p)
        bind(enc, logits, 0); bind(enc, nextID, 1); bind(enc, generated, 2)
        set(enc, ArgmaxParams(vocab: UInt32(vocab), outIndex: UInt32(outIndex)), index: 3)
        // The pipeline limit can be below 1024 (e.g. under shader validation).
        let threads = max(32, min(1024, p.maxTotalThreadsPerThreadgroup) / 32 * 32)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// out = 0 over `count` floats.
    public func zero(_ enc: MTLComputeCommandEncoder, out: BufferSlice, count: Int) throws {
        guard count > 0 else { return }
        let p = try pipeline("zero")
        enc.setComputePipelineState(p)
        bind(enc, out, 0)
        set(enc, UInt32(count), index: 1)
        dispatch1D(enc, p, count: count)
    }

    /// out = a + b, element-wise over `count` floats.
    public func add(_ enc: MTLComputeCommandEncoder, _ a: BufferSlice, _ b: BufferSlice,
                    out: BufferSlice, count: Int) throws {
        let p = try pipeline("add")
        enc.setComputePipelineState(p)
        bind(enc, a, 0); bind(enc, b, 1); bind(enc, out, 2)
        set(enc, UInt32(count), index: 3)
        dispatch1D(enc, p, count: count)
    }
}

extension MetalContext {
    /// A shared buffer of `count` floats (zeroed), or filled from `values`.
    public func floatBuffer(count: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(count, 1) * 4, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed("\(count) floats")
        }
        memset(b.contents(), 0, b.length)
        return b
    }

    public func floatBuffer(_ values: [Float]) throws -> MTLBuffer {
        let b = try floatBuffer(count: values.count)
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return b
    }

    public func int32Buffer(_ values: [Int32]) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(values.count, 1) * 4, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed("\(values.count) ints")
        }
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return b
    }

    /// Runs `body` in one compute encoder, commits, and waits. Throws on GPU error.
    public func run(_ body: (MTLComputeCommandEncoder) throws -> Void) throws {
        guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            throw MetalChickenError.commandBufferFailed("could not create command buffer/encoder")
        }
        do { try body(enc) } catch { enc.endEncoding(); throw error }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let e = cmd.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
    }
}

extension MTLBuffer {
    /// Copies `count` floats starting at byte `offset`.
    public func floats(count: Int, offset: Int = 0) -> [Float] {
        let p = (contents() + offset).bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }
}
