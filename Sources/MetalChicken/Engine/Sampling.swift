import Foundation
import Metal

/// Non-greedy sampling of a request's tokens (greedy is `nil`): as
/// transformers' warpers, temperature, then top-k, then top-p (ties at a
/// cut-off kept). Draws come from a counter-based generator keyed by
/// `seed` and the token's position, so a request's tokens depend only on
/// its prompt, its parameters and its seed: not on chunking, batch mates
/// or how many steps are queued ahead.
public struct SamplingParams: Sendable, Equatable, Hashable, Codable {
    /// > 0.
    public var temperature: Float
    /// Keep the k most likely tokens (and any tied with the k-th); 0: all.
    public var topK: Int
    /// Keep the most likely tokens holding at least this share of the
    /// probability (ties at the cut-off kept); in (0, 1], 1: all.
    public var topP: Float
    public var seed: UInt64

    public init(temperature: Float = 1, topK: Int = 0, topP: Float = 1, seed: UInt64) {
        precondition(temperature > 0 && temperature.isFinite, "temperature must be positive (greedy: no sampling)")
        precondition(topK >= 0, "topK must be at least 0")
        precondition(topP > 0 && topP <= 1, "topP must be in (0, 1]")
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.seed = seed
    }

    /// A random seed (for requests that give none).
    public static func randomSeed() -> UInt64 { UInt64.random(in: 0...UInt64.max) }
}

/// One row for `Ops.sample`.
public struct SampleRow {
    /// Row of the logits buffer (of `stride` floats each).
    public var logitsRow: Int
    public var params: SamplingParams
    /// The sampled token's position in its sequence (keys the draw).
    public var position: Int
    /// Receives the token (Int32): the next step's input...
    public var nextID: BufferSlice
    /// ... and `generated[outIndex]`.
    public var generated: BufferSlice
    public var outIndex: Int
    /// Allowed ids, one bit each (`GrammarMatcher.mask`); nil: all.
    public var mask: BufferSlice?

    public init(logitsRow: Int, params: SamplingParams, position: Int, nextID: BufferSlice,
                generated: BufferSlice, outIndex: Int, mask: BufferSlice? = nil) {
        self.mask = mask
        self.logitsRow = logitsRow
        self.params = params
        self.position = position
        self.nextID = nextID
        self.generated = generated
        self.outIndex = outIndex
    }
}

extension Ops {
    /// Samples rows of `logits` (see `sample_tokens`): one threadgroup per
    /// row, all rows in one dispatch (several if the row table passes 4 KB).
    /// `threads` (tests): the threadgroup size, a power of two from 32,
    /// which must not change a token.
    /// `stride`: floats from one logits row to the next (default `vocab`;
    /// more when only a prefix of each row is sampled, as MTP drafts).
    public func sample(_ enc: MTLComputeCommandEncoder, logits: BufferSlice, vocab: Int, stride: Int? = nil,
                       rows: [SampleRow], threads: Int? = nil) throws {
        struct Row {
            var nextID, generated, mask: UInt64
            var logitsRow, outIndex: UInt32
            var invTemperature: Float
            var topK: UInt32
            var topP: Float
            var seedLo, seedHi, position: UInt32
        }
        guard !rows.isEmpty else { return }
        // Bit-identical either way.
        let from = context.tuning.performance.sampleSplitFrom
        let split = threads == nil && from > 0 && vocab >= from
        let p = try pipeline(split ? "sample_split_stage" : "sample_tokens")
        var n = 32
        while n * 2 <= min(1024, p.maxTotalThreadsPerThreadgroup, threads ?? 1024) { n *= 2 }
        enc.setComputePipelineState(p)
        bind(enc, logits, 0)
        set(enc, UInt32(vocab), index: 2)
        set(enc, UInt32(stride ?? vocab), index: 3)
        var buffers: [ObjectIdentifier: MTLBuffer] = [:]
        for r in rows { for b in [r.nextID.buffer, r.generated.buffer] { buffers[ObjectIdentifier(b)] = b } }
        for b in buffers.values { enc.useResource(b, usage: [.read, .write]) }
        var masks: [ObjectIdentifier: MTLBuffer] = [:]
        for r in rows { if let m = r.mask { masks[ObjectIdentifier(m.buffer)] = m.buffer } }
        for b in masks.values where buffers[ObjectIdentifier(b)] == nil { enc.useResource(b, usage: .read) }
        let table = rows.map { r in
            Row(nextID: r.nextID.buffer.gpuAddress + UInt64(r.nextID.offset),
                generated: r.generated.buffer.gpuAddress + UInt64(r.generated.offset),
                mask: r.mask.map { $0.buffer.gpuAddress + UInt64($0.offset) } ?? 0,
                logitsRow: UInt32(r.logitsRow), outIndex: UInt32(r.outIndex), invTemperature: 1 / r.params.temperature,
                topK: UInt32(min(r.params.topK, Int(UInt32.max))), topP: r.params.topP,
                seedLo: UInt32(truncatingIfNeeded: r.params.seed),
                seedHi: UInt32(truncatingIfNeeded: r.params.seed >> 32), position: UInt32(r.position))
        }
        let perDispatch = 4096 / MemoryLayout<Row>.stride
        var start = 0
        while start < table.count {
            let part = Array(table[start..<min(table.count, start + perDispatch)])
            defer { start += part.count }
            if split {
                try part.withUnsafeBytes {
                    try sampleSplit(enc, stage: p, logits: logits, vocab: vocab, stride: stride ?? vocab, rows: part.count, table: $0,
                                    topK: part.contains { $0.topK > 0 && $0.topK < vocab }, topP: part.contains { $0.topP < 1 })
                }
                continue
            }
            part.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
            enc.launchThreadgroups(MTLSize(width: part.count, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: n, height: 1, depth: 1))
        }
    }

    /// `sample` with each row spread over the GPU's cores (core/sample_split):
    /// one launch per scan of the logits, the cut-offs' only if a row has them.
    private func sampleSplit(_ enc: MTLComputeCommandEncoder, stage p: MTLComputePipelineState, logits: BufferSlice, vocab: Int,
                             stride: Int, rows: Int, table: UnsafeRawBufferPointer, topK: Bool, topP: Bool) throws {
        struct Stage { var kind, shift, prevKind, prevShift, vocab, stride: UInt32 }
        // SplitState: 4 words and 16 per lane group. The command buffer keeps the scratch alive.
        let bytes = rows * (4 + 32 * 16) * 4
        guard let scratch = context.device.makeBuffer(length: 2 * bytes, options: .storageModePrivate) else {
            throw EngineError.bufferCreationFailed("sampler scratch")
        }
        let shifts = (0..<8).map { UInt32(28 - 4 * $0) }
        var stages: [(kind: UInt32, shift: UInt32)] = [(0, 0)]
        if topK { stages += shifts.map { (1, $0) } }
        if topP { stages += shifts.map { (2, $0) } }
        stages.append((3, 0))
        for (i, s) in stages.enumerated() {
            let prev = i > 0 ? stages[i - 1] : (kind: 0, shift: 0)
            enc.setComputePipelineState(p)
            bind(enc, logits, 0)
            enc.setBytes(table.baseAddress!, length: table.count, index: 1)
            set(enc, Stage(kind: s.kind, shift: s.shift, prevKind: prev.kind, prevShift: prev.shift,
                           vocab: UInt32(vocab), stride: UInt32(stride)), index: 2)
            enc.setBuffer(scratch, offset: (1 - i % 2) * bytes, index: 3)
            enc.setBuffer(scratch, offset: i % 2 * bytes, index: 4)
            enc.launchThreadgroups(MTLSize(width: 32, height: rows, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        let pick = try pipeline("sample_split_pick")
        enc.setComputePipelineState(pick)
        enc.setBytes(table.baseAddress!, length: table.count, index: 0)
        enc.setBuffer(scratch, offset: (stages.count - 1) % 2 * bytes, index: 1)
        dispatch1D(enc, pick, count: rows)
    }
}

/// Log-probabilities of a generated token under the model's raw
/// distribution (log softmax of its logits: no temperature, top-k or
/// top-p), and the most likely tokens there (larger first, ties to the
/// lower id).
public struct TokenLogprobs: Sendable, Equatable {
    public var logprob: Float
    public var top: [Alternative]
    public struct Alternative: Sendable, Equatable {
        public var token: Int
        public var logprob: Float
        public init(token: Int, logprob: Float) {
            self.token = token
            self.logprob = logprob
        }
    }
    public init(logprob: Float, top: [Alternative]) {
        self.logprob = logprob
        self.top = top
    }

    /// Alternatives reported per token, at most.
    public static let maxTop = 20
    /// Words per row of `Ops.tokenLogprobs`' results.
    static let words = 1 + 2 * maxTop

    /// Reads results row `row` with `top` alternatives (past the non-NaN
    /// logits there are fewer).
    init(results: MTLBuffer, row: Int, top: Int) {
        let p = (results.contents() + row * Self.words * 4).bindMemory(to: UInt32.self, capacity: Self.words)
        logprob = Float(bitPattern: p[0])
        self.top = (0..<top).compactMap { k in
            p[1 + k] == UInt32.max ? nil
                : Alternative(token: Int(p[1 + k]), logprob: Float(bitPattern: p[1 + Self.maxTop + k]))
        }
    }
}

/// One row for `Ops.tokenLogprobs`.
public struct LogprobRow {
    /// Row of the logits buffer (of `vocab` floats each).
    public var logitsRow: Int
    /// The token chosen for it (Int32, written earlier in the same encoder).
    public var chosen: BufferSlice
    /// Alternatives to report, 0...TokenLogprobs.maxTop.
    public var top: Int
    /// Its row of the results.
    public var out: Int

    public init(logitsRow: Int, chosen: BufferSlice, top: Int, out: Int) {
        precondition(top >= 0 && top <= TokenLogprobs.maxTop, "top logprobs out of range")
        self.logitsRow = logitsRow
        self.chosen = chosen
        self.top = top
        self.out = out
    }
}

extension Ops {
    /// Log-probabilities of rows of `logits` (see `token_logprobs`) into rows
    /// of `results` (TokenLogprobs.words words each): one threadgroup per
    /// row, all rows in one dispatch (several if the row table passes 4 KB).
    /// `threads` (tests): the threadgroup size, a multiple of 32, which must
    /// not change a result.
    public func tokenLogprobs(_ enc: MTLComputeCommandEncoder, logits: BufferSlice, vocab: Int, stride: Int? = nil, rows: [LogprobRow],
                              results: MTLBuffer, threads: Int? = nil) throws {
        struct Row {
            var chosen: UInt64
            var logitsRow, top, out: UInt32
        }
        guard !rows.isEmpty else { return }
        let p = try pipeline("token_logprobs")
        var n = 32
        while n * 2 <= min(1024, p.maxTotalThreadsPerThreadgroup, threads ?? 1024) { n *= 2 }
        enc.setComputePipelineState(p)
        bind(enc, logits, 0)
        set(enc, UInt32(vocab), index: 2)
        enc.setBuffer(results, offset: 0, index: 3)
        set(enc, UInt32(stride ?? vocab), index: 4)
        var buffers: [ObjectIdentifier: MTLBuffer] = [:]
        for r in rows { buffers[ObjectIdentifier(r.chosen.buffer)] = r.chosen.buffer }
        for b in buffers.values { enc.useResource(b, usage: .read) }
        let table = rows.map { r in
            Row(chosen: r.chosen.buffer.gpuAddress + UInt64(r.chosen.offset), logitsRow: UInt32(r.logitsRow),
                top: UInt32(r.top), out: UInt32(r.out))
        }
        let perDispatch = 4096 / MemoryLayout<Row>.stride
        var start = 0
        while start < table.count {
            let part = Array(table[start..<min(table.count, start + perDispatch)])
            part.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
            enc.launchThreadgroups(MTLSize(width: part.count, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: n, height: 1, depth: 1))
            start += part.count
        }
    }
}
