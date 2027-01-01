import Foundation
import Metal

/// Encodes the reference kernels in `Kernels/core/`. All activations are
/// float32 row-major [rows, features]; strides are in elements.
public final class Ops: @unchecked Sendable {
    public let context: MetalContext
    /// Shared with `view(linears:batchedExperts:)`s of this object.
    private final class PipelineCache: @unchecked Sendable {
        var pipelines: [String: MTLComputePipelineState] = [:]
        /// `tensorScratch`.
        var tensorScratch: MTLBuffer?
        let lock = NSLock()
    }
    private let cache: PipelineCache

    // Defaults come from `context.tuning`; tests override them per object.
    /// Linear kernels: `.fast` uses `linear_fast` / `linear_mm` where the
    /// shapes allow; `.tensor` runs `linear_tensor` for large enough calls on
    /// BF16 and int4 weights, and per-row kernels for the smaller ones;
    /// `.reference` forces the reference `linear` kernel.
    public var linearKernels: KernelFamily
    /// Rows, and outputs of all products that read them, from which decode linears with one product per activation have
    /// their rows prepared by a launch of its own (`decodeRows`). The same bits for any value (tests set it).
    var decodeRowsFrom = (rows: 9, outputs: 2048)
    /// Linears below the tensor kernels' sizes: `.tensor` runs `linear_decode`
    /// where it can (`takesDecodeLinear`), else per-row kernels.
    public var decodeKernels: KernelFamily
    /// Row count from which `linear` uses the tiled matrix kernel
    /// (`linear_mm`); below it, `linear_fast`. `Int.max` disables it.
    public var matmulMinRows: Int
    /// General attention over all keys at once (`usesWholeAttention`).
    var attentionWholeFrom: Int
    /// Tokens from which general attention runs on the neural accelerators (tests set it).
    var attentionTensorFrom: Int
    /// New sessions' caches hold 16- or 8-bit rows where `cacheFormat` allows (false in tests only).
    var narrowCaches = true
    /// ... over only the keys someone picked, from this context on (0: never; same bits).
    var attentionPickedFrom: Int
    /// `linearKernels` `.tensor`: when `linear_tensor` runs (`usesTensorLinear`).
    public var tensorLinearMinRows: Int
    public var tensorLinearMinWork: Int
    public var tensorLinearMinWorkWide: Int
    /// ... when int4 ones take tiles of 64 rows, and BF16 ones a simdgroup per tile (0: never).
    var tensorLinearTallFrom: Int
    var tensorLinearOneRunFrom: Int
    /// Use fused decode kernels (`linear_swiglu_fast`, ...) where they
    /// apply; `false` runs the separate dispatches they replace (tests
    /// compare the two: results are bit-identical).
    public var fusedDecode: Bool
    /// Decode linears with outputs x ratio <= inputs use `linear_wide` (one
    /// threadgroup per output) instead of `linear_fast`; 0 disables it.
    public var linearWideRatio: Int
    /// Matrix-sized chunks whose wide linear has at most this many outputs
    /// use `linear_wide` instead of `linear_mm`; 0 disables it.
    public var matmulWideMaxOutputs: Int
    /// Gated DeltaNet recurrence: `.fast` keeps the state in registers
    /// (`deltanet_recurrent_fast`) where the shapes allow; `.reference`
    /// runs `deltanet_recurrent`.
    public var deltaNetKernels: KernelFamily
    /// Hyper-connection reads: `hyperRead` (tensor: `TensorHyper.swift`).
    public var hyperKernels: KernelFamily
    /// Chunks of at least this many tokens use the chunked DeltaNet
    /// recurrence (`deltanet_chunk_*`) where shapes allow; 0: never.
    public var deltaNetChunkFrom: Int
    public var mamba2Kernels: KernelFamily
    public var mamba2ChunkFrom: Int
    /// Matrix linears whose 64 x 64 tiles number at least this many use
    /// `linear_mm64` (bit-identical to `linear_mm`); fewer underfill the
    /// GPU. `Int.max`: never.
    public var linearLargeTileFrom: Int
    /// What a call's row count decides about its linears: whether matrix
    /// kernels may run, and the row count the TensorOps rule goes by
    /// (`usesTensorLinear`): rounded down to a power of two, so that sessions
    /// of about the same size share a class; 0 where it never applies.
    public struct LinearClass: Equatable, Sendable {
        public var matrix: Bool, tensorRows: Int
        public static let perRow = LinearClass(matrix: false, tensorRows: 0)
        public static let matrix = LinearClass(matrix: true, tensorRows: 0)
    }
    /// Set in `view(linears:batchedExperts:)`: the class of linears (and
    /// fused decode kernels), whatever their row count.
    public private(set) var fixedLinearClass: LinearClass? = nil
    /// Set in `view`: whether MoE batches tokens by expert, whatever their
    /// count (nil: `MoEFFN.batchMinTokens` decides).
    public private(set) var expertBatching: Bool? = nil
    /// Set in `decodeView`: every block runs the kernels of one token at a time.
    private(set) var decodesRows = false

    /// Whether linears over `rows` rows run the matrix (prefill) kernels.
    func matrixRows(_ rows: Int) -> Bool { linearClass(rows: rows).matrix }

    /// The class linears over `rows` rows take.
    func linearClass(rows: Int) -> LinearClass {
        if let c = fixedLinearClass { return c }
        let tensor = linearKernels == .tensor && rows >= tensorLinearMinRows
        return LinearClass(matrix: rows >= matmulMinRows,
                           tensorRows: tensor ? max(tensorLinearMinRows, 1 << (Int.bitWidth - 1 - rows.leadingZeroBitCount)) : 0)
    }

    /// A copy of these settings (sharing the pipeline cache) whose linears
    /// take the class `linears` for any row count and whose MoE batches
    /// tokens by expert or not (`batchedExperts`; nil: as these do): a
    /// batched step encodes the rows of small sequences with it, so each
    /// gets the kernels (and bits) it would get alone, however many rows the
    /// sequences add up to.
    public func view(linears: LinearClass, batchedExperts: Bool? = nil) -> Ops {
        let v = Ops(context: context, cache: cache)
        v.linearKernels = linearKernels
        v.decodeKernels = decodeKernels
        v.decodeRowsFrom = decodeRowsFrom
        v.matmulMinRows = matmulMinRows
        v.attentionWholeFrom = attentionWholeFrom
        v.attentionTensorFrom = attentionTensorFrom
        v.attentionPickedFrom = attentionPickedFrom
        v.tensorLinearMinRows = tensorLinearMinRows
        v.tensorLinearMinWork = tensorLinearMinWork
        v.tensorLinearMinWorkWide = tensorLinearMinWorkWide
        v.tensorLinearTallFrom = tensorLinearTallFrom
        v.tensorLinearOneRunFrom = tensorLinearOneRunFrom
        v.fusedDecode = fusedDecode
        v.linearWideRatio = linearWideRatio
        v.matmulWideMaxOutputs = matmulWideMaxOutputs
        v.hyperKernels = hyperKernels
        v.deltaNetKernels = deltaNetKernels
        v.deltaNetChunkFrom = deltaNetChunkFrom
        v.mamba2Kernels = mamba2Kernels
        v.mamba2ChunkFrom = mamba2ChunkFrom
        v.linearLargeTileFrom = linearLargeTileFrom
        v.fixedLinearClass = linears
        v.expertBatching = batchedExperts ?? expertBatching
        return v
    }

    /// Whether `tokens` rows of one sequence run the kernels of one token at
    /// a time in every block (experts and MLA's attention aside) by these settings.
    func decodesAlone(_ tokens: Int) -> Bool {
        func below(_ from: Int) -> Bool { from <= 0 || tokens < from }
        return decodesRows || linearClass(rows: tokens) == .perRow && tokens < matmulMinRows && below(attentionWholeFrom)
            && below(attentionTensorFrom) && below(deltaNetChunkFrom) && below(mamba2ChunkFrom)
    }

    /// These settings with the kernels of one token at a time for any number
    /// of rows: steps that check many drafts give the bits of single tokens.
    func decodeView() -> Ops {
        let v = view(linears: .perRow, batchedExperts: false)
        v.decodesRows = true
        v.matmulMinRows = .max
        v.attentionWholeFrom = 0
        v.attentionTensorFrom = 0
        v.deltaNetChunkFrom = 0
        v.mamba2ChunkFrom = 0
        return v
    }

    public convenience init(context: MetalContext) {
        self.init(context: context, cache: PipelineCache())
    }

    private init(context: MetalContext, cache: PipelineCache) {
        self.context = context
        self.cache = cache
        let t = context.tuning
        linearKernels = t.numerics.linearKernels
        decodeKernels = t.numerics.decodeKernels
        matmulMinRows = t.numerics.matmulMinRows
        attentionWholeFrom = t.numerics.attentionWholeFrom
        attentionTensorFrom = t.numerics.attentionTensorFrom
        attentionPickedFrom = t.performance.attentionPickedFrom
        tensorLinearMinRows = t.numerics.tensorLinearMinRows
        tensorLinearMinWork = t.numerics.tensorLinearMinWork
        tensorLinearMinWorkWide = t.numerics.tensorLinearMinWorkWide
        tensorLinearTallFrom = t.numerics.tensorLinearTallFrom
        tensorLinearOneRunFrom = t.numerics.tensorLinearOneRunFrom
        fusedDecode = t.performance.fusedDecode
        linearWideRatio = t.numerics.linearWideRatio
        matmulWideMaxOutputs = t.numerics.matmulWideMaxOutputs
        hyperKernels = t.numerics.hyperKernels
        deltaNetKernels = t.numerics.deltaNetKernels
        deltaNetChunkFrom = t.numerics.deltaNetChunkFrom
        mamba2Kernels = t.numerics.mamba2Kernels
        mamba2ChunkFrom = t.numerics.mamba2ChunkFrom
        linearLargeTileFrom = t.performance.linearLargeTileFrom
    }

    /// Whether `linear` runs the fast kernel family (and which shapes it takes
    /// is up to `fastLinearSupported`).
    var fastLinear: Bool {
        switch linearKernels {
        case .reference: false
        case .fast, .tensor: true
        }
    }

    /// Whether `linear_fast` can read this weight: whole 8-element words per
    /// row and, for BF16, 4-byte aligned rows.
    func fastLinearSupported(_ w: GPUTensor) -> Bool {
        guard w.shape[1] % 8 == 0 else { return false }
        if let q = w.int4 { return w.shape[1] % q.groupSize == 0 && w.rowStride % q.groupSize == 0 }
        switch w.dtype {
        case .f32: return true
        case .bf16: return w.rowStride % 2 == 0 && w.offset % 4 == 0
        default: return false
        }
    }

    /// The pipeline for an engine kernel, by function name (the kernel
    /// index finds its file under Kernels/).
    func pipeline(_ function: String) throws -> MTLComputePipelineState {
        cache.lock.lock(); defer { cache.lock.unlock() }
        if let p = cache.pipelines[function] { return p }
        let p = try context.pipeline(function: function)
        cache.pipelines[function] = p
        return p
    }

    /// At least `bytes` for the split rows of one TensorOps linear. Every
    /// call shares it: each writes it and reads it back within one encoder,
    /// and Metal keeps encoders of one queue that touch a buffer in order. A
    /// larger one replaces it; steps already encoded hold on to theirs.
    func tensorScratch(bytes: Int) throws -> MTLBuffer {
        cache.lock.lock(); defer { cache.lock.unlock() }
        if let b = cache.tensorScratch, b.length >= bytes { return b }
        guard let b = context.device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw EngineError.bufferCreationFailed("\(bytes) bytes of split rows")
        }
        cache.tensorScratch = b
        return b
    }

    /// Names of the pipelines made so far (for tests).
    var pipelineNames: Set<String> {
        cache.lock.lock(); defer { cache.lock.unlock() }
        return Set(cache.pipelines.keys)
    }

    func weightPipeline(_ base: String, _ w: GPUTensor) throws -> MTLComputePipelineState {
        if w.int4 != nil { return try pipeline(base + "_int4") }
        return switch w.dtype {
        case .f32: try pipeline(base + "_f32")
        case .bf16: try pipeline(base + "_bf16")
        default: throw EngineError.unsupportedDType(w.name, w.dtype)
        }
    }

    // Parameter structs mirror the kernels' structs exactly.
    struct EmbeddingParams { var tokens, hidden, vocab: UInt32 }
    struct RMSNormParams { var rows, dim, inStride, outStride: UInt32; var eps: Float; var offset: Float = 0 }
    struct LinearParams {
        var rows, inDim, outDim, inStride, outStride, wStride: UInt32
        /// log2 of the int4 group size (0 for float weights).
        var groupShift: UInt32 = 0
        /// linear_swiglu_fast: the gate's activation (`Activation.kernelCode`).
        var activation: UInt32 = 0
    }

    /// Binds a weight's int4 scales at `index` (float weights: the weight
    /// itself, never read), and returns its group shift.
    func bindScales(_ enc: MTLComputeCommandEncoder, _ w: GPUTensor, index: Int) -> UInt32 {
        if let q = w.int4 {
            bind(enc, q.scales, index)
            return UInt32(q.groupShift)
        }
        enc.setBuffer(w.buffer, offset: w.offset, index: index)
        return 0
    }

    var normThreads: Int { context.tuning.numerics.normThreads }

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
        enc.launchThreads(MTLSize(width: width, height: height, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }

    func dispatch1D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, count: Int) {
        enc.launchThreads(MTLSize(width: count, height: 1, depth: 1),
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

    /// Row-wise RMSNorm with weight `offset + w` (`w` of length `dim`).
    public func rmsNorm(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                        rows: Int, eps: Float, inStride: Int? = nil, outStride: Int? = nil, offset: Float = 0) throws {
        let dim = w.elementCount
        let p = try weightPipeline("rms_norm", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, RMSNormParams(rows: UInt32(rows), dim: UInt32(dim), inStride: UInt32(inStride ?? dim),
                               outStride: UInt32(outStride ?? dim), eps: eps, offset: offset), index: 3)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
    }

    /// Residual add then RMSNorm in one dispatch: x += d (in place), then
    /// out = rmsNorm(x). Bit-identical to `add` followed by `rmsNorm`. Rows
    /// are dense in all three buffers.
    public func addRMSNorm(_ enc: MTLComputeCommandEncoder, x: BufferSlice, delta: BufferSlice, weight w: GPUTensor,
                           out: BufferSlice, rows: Int, eps: Float, offset: Float = 0) throws {
        let dim = w.elementCount
        let p = try weightPipeline("add_rms_norm", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, delta, 1)
        enc.setBuffer(w.buffer, offset: w.offset, index: 2)
        bind(enc, out, 3)
        set(enc, RMSNormParams(rows: UInt32(rows), dim: UInt32(dim), inStride: UInt32(dim),
                               outStride: UInt32(dim), eps: eps, offset: offset), index: 4)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
    }

    /// x += delta (if any), then out = rmsNorm(x): `addRMSNorm` when
    /// `fusedDecode`, else `add` and `rmsNorm` (bit-identical). Rows are dense.
    /// LayerNorm (torch.nn.LayerNorm, biased variance) per row of
    /// `weight.elementCount`, with an optional bias of the weight's dtype.
    public func layerNorm(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, bias: GPUTensor?,
                          out: BufferSlice, rows: Int, eps: Float) throws {
        precondition(bias == nil || (bias!.dtype == w.dtype && bias!.elementCount == w.elementCount), "LayerNorm bias")
        let dim = w.elementCount
        let p = try weightPipeline("layer_norm", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, RMSNormParams(rows: UInt32(rows), dim: UInt32(dim), inStride: UInt32(dim), outStride: UInt32(dim),
                               eps: eps, offset: 0), index: 3)
        let b = bias ?? w
        enc.setBuffer(b.buffer, offset: b.offset, index: 4)
        set(enc, UInt32(bias == nil ? 0 : 1), index: 5)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
    }

    /// x += delta (if any), then out = norm(x): RMSNorm, or LayerNorm when
    /// `layerNorm` (with `bias`; StarCoder2, Cohere).
    public func residualNorm(_ enc: MTLComputeCommandEncoder, x: BufferSlice, delta: BufferSlice?, weight w: GPUTensor,
                             out: BufferSlice, rows: Int, eps: Float, offset: Float = 0, layerNorm: Bool,
                             bias: GPUTensor? = nil) throws {
        guard layerNorm else {
            return try residualNorm(enc, x: x, delta: delta, weight: w, out: out, rows: rows, eps: eps, offset: offset)
        }
        if let delta { try add(enc, x, delta, out: x, count: rows * w.elementCount) }
        try self.layerNorm(enc, x: x, weight: w, bias: bias, out: out, rows: rows, eps: eps)
    }

    public func residualNorm(_ enc: MTLComputeCommandEncoder, x: BufferSlice, delta: BufferSlice?, weight w: GPUTensor,
                             out: BufferSlice, rows: Int, eps: Float, offset: Float = 0) throws {
        guard let delta else {
            try rmsNorm(enc, x: x, weight: w, out: out, rows: rows, eps: eps, offset: offset)
            return
        }
        if fusedDecode {
            try addRMSNorm(enc, x: x, delta: delta, weight: w, out: out, rows: rows, eps: eps, offset: offset)
        } else {
            try add(enc, x, delta, out: x, count: rows * w.elementCount)
            try rmsNorm(enc, x: x, weight: w, out: out, rows: rows, eps: eps, offset: offset)
        }
    }

    /// x[r, c] *= v[c] over `count` floats in rows of `cols`.
    public func scaleColumns(_ enc: MTLComputeCommandEncoder, x: BufferSlice, by v: BufferSlice, cols: Int,
                             count: Int) throws {
        let p = try pipeline("scale_columns")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, v, 1); set(enc, UInt32(cols), index: 2); set(enc, UInt32(count), index: 3)
        dispatch1D(enc, p, count: count)
    }

    /// x[i] = cap * tanh(x[i] / cap) over `count` floats.
    public func softcap(_ enc: MTLComputeCommandEncoder, x: BufferSlice, cap: Float, count: Int) throws {
        let p = try pipeline("softcap_floats")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); set(enc, cap, index: 1); set(enc, UInt32(count), index: 2)
        dispatch1D(enc, p, count: count)
    }

    /// x[i] *= s over `count` floats.
    public func scale(_ enc: MTLComputeCommandEncoder, x: BufferSlice, by s: Float, count: Int) throws {
        let p = try pipeline("scale_floats")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); set(enc, s, index: 1); set(enc, UInt32(count), index: 2)
        dispatch1D(enc, p, count: count)
    }

    /// Strides of one batched matrix product (see linear_mm_batched in core/linear_mm.metal),
    /// in elements: Y_b[r, o] = sum_k X_b[r, k] W_b(o, k).
    public struct BatchedLinear: Sendable {
        public var batches, rows, outDim, inDim: Int
        public var xRow, xBatch, yRow, yBatch: Int
        public var wBatch, wOut, wK: Int
        public init(batches: Int, rows: Int, outDim: Int, inDim: Int, xRow: Int, xBatch: Int, yRow: Int, yBatch: Int,
                    wBatch: Int, wOut: Int, wK: Int) {
            self.batches = batches; self.rows = rows; self.outDim = outDim; self.inDim = inDim
            self.xRow = xRow; self.xBatch = xBatch; self.yRow = yRow; self.yBatch = yBatch
            self.wBatch = wBatch; self.wOut = wOut; self.wK = wK
        }
        var kMajor: Bool { wOut == 1 && wK != 1 }
    }

    /// Whether `batchedLinear` can run these strides on a weight of this
    /// dtype starting at byte `offset` (8-element runs, 4-byte aligned BF16).
    public func batchedLinearSupported(_ b: BatchedLinear, dtype: DType, offset: Int) -> Bool {
        guard b.inDim % 8 == 0, b.wOut == 1 || b.wK == 1 else { return false }
        if b.kMajor && b.outDim % 8 != 0 { return false }
        switch dtype {
        case .f32: return true
        case .bf16:
            let strides = b.kMajor ? [b.wBatch, b.wK] : [b.wBatch, b.wOut]
            return offset % 4 == 0 && strides.allSatisfy { $0 % 2 == 0 }
        default: return false
        }
    }

    /// Batched tiled matrix product (one per batch), weights `w` at `offset`
    /// bytes in `buffer`. Check `batchedLinearSupported` first.
    public func batchedLinear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weights buffer: MTLBuffer, offset: Int,
                              dtype: DType, out: BufferSlice, _ b: BatchedLinear) throws {
        precondition(batchedLinearSupported(b, dtype: dtype, offset: offset), "unsupported batched linear")
        let suffix = dtype == .bf16 ? "bf16" : "f32"
        let p = try pipeline((b.kMajor ? "linear_mm_batched_kmajor_" : "linear_mm_batched_") + suffix)
        struct Params { var rows, outDim, inDim, xRow, xBatch, yRow, yBatch, wBatch, wOut, wK: UInt32 }
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(buffer, offset: offset, index: 1)
        bind(enc, out, 2)
        set(enc, Params(rows: UInt32(b.rows), outDim: UInt32(b.outDim), inDim: UInt32(b.inDim), xRow: UInt32(b.xRow),
                        xBatch: UInt32(b.xBatch), yRow: UInt32(b.yRow), yBatch: UInt32(b.yBatch),
                        wBatch: UInt32(b.wBatch), wOut: UInt32(b.wOut), wK: UInt32(b.wK)), index: 3)
        let tile = 32   // kMMRows = kMMOuts
        enc.launchThreadgroups(MTLSize(width: (b.outDim + tile - 1) / tile, height: (b.rows + tile - 1) / tile,
                                       depth: b.batches),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// y = x @ w^T with w of shape [outDim, inDim].
    public func linear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                       rows: Int, inStride: Int? = nil, outStride: Int? = nil) throws {
        try linear(enc, x: x, weight: w, out: out, rows: rows, inStride: inStride, outStride: outStride, split: nil)
    }

    /// `split`: x's rows, already split for `linear_tensor` (used if that is the kernel).
    /// `power`: a power of two known to suit x's rows (`decodeLinear`; 0: none). `ready`: x's rows, prepared for `linear_decode`.
    func linear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                rows: Int, inStride: Int? = nil, outStride: Int? = nil, split: SplitRows?, power: Float = 0, ready: DecodeRows? = nil) throws {
        let outDim = w.shape[0], inDim = w.shape[1]
        let kernel = linearKernel(w, rows: rows)
        let mm = kernel == .matrix, wide = kernel == .wide, fast = kernel == .perRow
        let large = mm && ((outDim + 63) / 64) * ((rows + 63) / 64) >= linearLargeTileFrom
        let shift = w.int4.map { UInt32($0.groupShift) } ?? 0
        let params = LinearParams(rows: UInt32(rows), inDim: UInt32(inDim), outDim: UInt32(outDim),
                                  inStride: UInt32(inStride ?? inDim), outStride: UInt32(outStride ?? outDim),
                                  wStride: UInt32(w.rowStride), groupShift: shift)
        if kernel == .tensor { return try tensorLinear(enc, x: x, weight: w, out: out, params: params, ready: split) }
        if kernel == .decode { return try decodeLinear(enc, x: x, weight: w, out: out, params: params, power: power, ready: ready) }
        let fastRows = Ops.linearFastBlockRows(rows)
        let p = try weightPipeline(large ? "linear_mm64" : mm ? "linear_mm" : wide ? "linear_wide"
                                   : fast ? "linear_fast_r\(fastRows)" : "linear", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        _ = bindScales(enc, w, index: 4)
        set(enc, params, index: 3)
        if large {
            let tile = 64   // kMM64 in core/linear_mm.metal
            enc.launchThreadgroups(MTLSize(width: (outDim + tile - 1) / tile, height: (rows + tile - 1) / tile, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if mm {
            let tile = 32   // kMMRows = kMMOuts in core/linear_mm.metal
            enc.launchThreadgroups(MTLSize(width: (outDim + tile - 1) / tile, height: (rows + tile - 1) / tile, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if wide {
            let rowsPer = 8   // kLinRows in include/linear.h
            enc.launchThreadgroups(MTLSize(width: outDim, height: (rows + rowsPer - 1) / rowsPer, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else if fast {
            let simdgroups = 4, outs = simdgroups * context.tuning.performance.linearFastOuts   // kLinOutsPerGroup, x kLinFastOuts
            enc.launchThreadgroups(MTLSize(width: (outDim + outs - 1) / outs,
                                           height: (rows + fastRows - 1) / fastRows, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * simdgroups, height: 1, depth: 1))
        } else {
            dispatch2D(enc, p, width: outDim, height: rows)
        }
    }

    /// Rows per block of `linear_fast` for a call of `rows` rows: the next
    /// power of two up to 8 (blocks of fixed size keep its sums in registers;
    /// every block size gives each row the same bits).
    static func linearFastBlockRows(_ rows: Int) -> Int { rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : 8 }

    /// Whether a decode `linear` (fast family, below `matmulMinRows`) on this
    /// weight runs `linear_wide`: few outputs for the row length (measured on
    /// M1 Pro: 4 x 8192 43 -> 7 us, 256 x 8192 30 -> 25 us; from 512 x 2048
    /// linear_fast is faster).
    func usesWideLinear(_ w: GPUTensor) -> Bool {
        linearWideRatio > 0 && w.shape[0] * linearWideRatio <= w.shape[1]
    }

    enum LinearKernel { case reference, perRow, wide, matrix, tensor, decode }

    /// The kernel `linear` runs on this weight for `rows` rows: `linear`,
    /// `linear_fast`, `linear_wide`, `linear_mm` / `linear_mm64`, `linear_tensor` or `linear_decode`.
    func linearKernel(_ w: GPUTensor, rows: Int) -> LinearKernel {
        guard fastLinear && fastLinearSupported(w) else { return .reference }
        let wide = usesWideLinear(w)
        if takesTensorLinear(w) {   // the matrix kernels win at no size (M5 Max)
            return usesTensorLinear(w, rows: rows) ? .tensor : takesDecodeLinear(w) ? .decode : wide ? .wide : .perRow
        }
        let narrow = w.shape[0] <= matmulWideMaxOutputs && wide
        return matrixRows(rows) && !narrow ? .matrix : wide ? .wide : .perRow
    }

    /// Whether `linear` on this weight for `rows` rows runs `linear_fast`.
    func usesFastLinear(_ w: GPUTensor, rows: Int) -> Bool { linearKernel(w, rows: rows) == .perRow }

    /// Several `linear`s over the same x (up to three, e.g. attention q, k
    /// and v): one `linear_fast_multi` dispatch when each would run
    /// `linear_fast` with the same weight format and fused decode kernels
    /// are on (bit-identical), else one `linear` each.
    public func linears(_ enc: MTLComputeCommandEncoder, x: BufferSlice, _ parts: [(weight: GPUTensor, out: BufferSlice)],
                        rows: Int) throws { try linears(enc, x: x, parts, rows: rows, split: nil) }

    func linears(_ enc: MTLComputeCommandEncoder, x: BufferSlice, _ parts: [(weight: GPUTensor, out: BufferSlice)],
                 rows: Int, split: SplitRows?, power: Float = 0) throws {
        let w0 = parts[0].weight
        if parts.allSatisfy({ linearKernel($0.weight, rows: rows) == .decode }) {   // a launch each, side by side
            let ready = try decodeRows(enc, x: x, rows: rows, for: parts.map(\.weight), power: power)
            return try enc.launchLanes(parts.map { part in
                [{ try self.linear(enc, x: x, weight: part.weight, out: part.out, rows: rows, split: nil, power: power, ready: ready) }]
            })
        }
        guard fusedDecode, parts.count >= 2, parts.count <= 3, parts.allSatisfy({
            usesFastLinear($0.weight, rows: rows) && $0.weight.dtype == w0.dtype && $0.weight.shape[1] == w0.shape[1]
                && $0.weight.int4?.groupSize == w0.int4?.groupSize && ($0.weight.int4 == nil) == (w0.int4 == nil)
        }) else {
            for part in parts { try linear(enc, x: x, weight: part.weight, out: part.out, rows: rows, split: split, power: power) }
            return
        }
        let r = Ops.linearFastBlockRows(rows)
        let p = try weightPipeline("linear_fast_multi_r\(r)", w0)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        let outsPerGroup = 4 * context.tuning.performance.linearFastOuts   // kLinOutsPerGroup x kLinFastOuts
        var params: [LinearParams] = []
        var starts: [UInt32] = [], width = 0
        for i in 0..<3 {
            let part = parts[min(i, parts.count - 1)]
            let w = part.weight
            enc.setBuffer(w.buffer, offset: w.offset, index: 1 + i)
            bind(enc, part.out, 4 + i)
            let shift = bindScales(enc, w, index: 7 + i)
            params.append(LinearParams(rows: UInt32(rows), inDim: UInt32(w.shape[1]), outDim: UInt32(w.shape[0]),
                                       inStride: UInt32(w.shape[1]), outStride: UInt32(w.shape[0]),
                                       wStride: UInt32(w.rowStride), groupShift: shift))
            starts.append(UInt32(width))
            if i < parts.count { width += (w.shape[0] + outsPerGroup - 1) / outsPerGroup }
        }
        enc.setBytes(&params, length: params.count * MemoryLayout<LinearParams>.stride, index: 10)
        if parts.count == 2 { starts[2] = UInt32(width) }
        enc.setBytes(&starts, length: 12, index: 11)
        enc.launchThreadgroups(MTLSize(width: width, height: (rows + r - 1) / r, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// out = silu(x @ gate^T) * (x @ up^T) in one dispatch (decode rows):
    /// bit-identical to two `linear` calls on `linear_fast` plus `swiglu`.
    /// Both weights must pass `fastLinearSupported`, with equal dtype and row stride.
    public func linearSwiGLU(_ enc: MTLComputeCommandEncoder, x: BufferSlice, gate: GPUTensor, up: GPUTensor,
                             out: BufferSlice, rows: Int, activation: Activation = .silu) throws {
        precondition(gate.shape == up.shape && gate.dtype == up.dtype && gate.rowStride == up.rowStride
                     && gate.int4?.groupSize == up.int4?.groupSize
                     && fastLinearSupported(gate) && fastLinearSupported(up), "unsupported fused SwiGLU")
        let outDim = gate.shape[0], inDim = gate.shape[1]
        let r = Ops.linearFastBlockRows(rows)
        let p = try weightPipeline("linear_swiglu_fast_r\(r)", gate)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        enc.setBuffer(gate.buffer, offset: gate.offset, index: 1)
        enc.setBuffer(up.buffer, offset: up.offset, index: 2)
        bind(enc, out, 3)
        let shift = bindScales(enc, gate, index: 5)
        _ = bindScales(enc, up, index: 6)
        set(enc, LinearParams(rows: UInt32(rows), inDim: UInt32(inDim), outDim: UInt32(outDim), inStride: UInt32(inDim),
                              outStride: UInt32(outDim), wStride: UInt32(gate.rowStride), groupShift: shift,
                              activation: activation.kernelCode), index: 4)
        let simdgroups = 4, outs = simdgroups * context.tuning.performance.linearSwigluOuts   // kLinOutsPerGroup, x kLinGluOuts
        enc.launchThreadgroups(MTLSize(width: (outDim + outs - 1) / outs, height: (rows + r - 1) / r, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * simdgroups, height: 1, depth: 1))
    }

    /// out = act(gate) * up (SiLU unless given), element-wise over `count` floats.
    /// x = act(x) over `count` floats in place.
    public func activate(_ enc: MTLComputeCommandEncoder, _ x: BufferSlice, count: Int, activation: Activation) throws {
        let p = try pipeline("activate_floats")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); set(enc, UInt32(count), index: 1); set(enc, activation.kernelCode, index: 2)
        dispatch1D(enc, p, count: count)
    }

    public func swiglu(_ enc: MTLComputeCommandEncoder, gate: BufferSlice, up: BufferSlice,
                       out: BufferSlice, count: Int, activation: Activation = .silu) throws {
        let p = try pipeline("swiglu")
        enc.setComputePipelineState(p)
        bind(enc, gate, 0); bind(enc, up, 1); bind(enc, out, 2)
        set(enc, UInt32(count), index: 3)
        set(enc, activation.kernelCode, index: 4)
        dispatch1D(enc, p, count: count)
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

    /// out = x over `count` floats.
    public func copy(_ enc: MTLComputeCommandEncoder, _ x: BufferSlice, to out: BufferSlice, count: Int) throws {
        guard count > 0 else { return }
        let p = try pipeline("copy_floats")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, out, 1)
        set(enc, UInt32(count), index: 2)
        dispatch1D(enc, p, count: count)
    }

    /// One destination of `scatterRows`: rows [srcRow, srcRow + rows) of
    /// the source go to `dst` from row 0.
    struct ScatterTarget { var dst: UInt64; var srcRow, rows: UInt32 }
    struct ScatterParams { var width, rows, targets: UInt32 }
    static let maxScatterTargets = 4096 / MemoryLayout<ScatterTarget>.stride   // setBytes limit

    /// Copies rows of `x` ([rows, width] floats) to several buffers in one
    /// dispatch: `targets` (source row, row count, destination) cover the
    /// rows. The destinations are declared resident and written. `split`: as
    /// split rows, in as many bytes (`AttentionCache.Format.split`).
    func scatterRows(_ enc: MTLComputeCommandEncoder, _ x: BufferSlice, width: Int, rows: Int,
                     targets: [(srcRow: Int, rows: Int, dst: BufferSlice)], split: Bool = false) throws {
        guard rows > 0, !targets.isEmpty else { return }
        precondition(targets.count <= Self.maxScatterTargets && (!split || width % 4 == 0), "too many scatter targets, or not whole values of four")
        let p = try pipeline(split ? "scatter_rows_split" : "scatter_rows")
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        var table = targets.map {
            ScatterTarget(dst: $0.dst.buffer.gpuAddress + UInt64($0.dst.offset), srcRow: UInt32($0.srcRow), rows: UInt32($0.rows))
        }
        enc.setBytes(&table, length: table.count * MemoryLayout<ScatterTarget>.stride, index: 1)
        set(enc, ScatterParams(width: UInt32(width), rows: UInt32(rows), targets: UInt32(targets.count)), index: 2)
        for t in targets { enc.useResource(t.dst.buffer, usage: .write) }
        dispatch2D(enc, p, width: split ? width / 4 : width, height: rows)
    }

    /// ... with the targets in a buffer, `count` of them inside `buffers`.
    func scatterRows(_ enc: MTLComputeCommandEncoder, _ x: BufferSlice, width: Int, rows: Int, table: BufferSlice, count: Int,
                     into buffers: [MTLBuffer]) throws {
        let p = try pipeline("scatter_rows")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, table, 1)
        set(enc, ScatterParams(width: UInt32(width), rows: UInt32(rows), targets: UInt32(count)), index: 2)
        for b in buffers { enc.useResource(b, usage: .write) }
        dispatch2D(enc, p, width: width, height: rows)
    }

    /// out = a + b, element-wise over `count` floats.
    struct BiasParams { var cols, rows, stride: UInt32 }

    /// x[r, c] += bias[c] for `rows` rows of the bias's width (row stride
    /// `stride`, default the width): a Linear's bias after its product.
    func addBias(_ enc: MTLComputeCommandEncoder, x: BufferSlice, bias: GPUTensor, rows: Int,
                 stride: Int? = nil) throws {
        let cols = bias.elementCount
        let p = try weightPipeline("add_bias", bias)
        enc.setComputePipelineState(p)
        bind(enc, x, 0); enc.setBuffer(bias.buffer, offset: bias.offset, index: 1)
        set(enc, BiasParams(cols: UInt32(cols), rows: UInt32(rows), stride: UInt32(stride ?? cols)), index: 2)
        dispatch2D(enc, p, width: cols, height: rows)
    }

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
