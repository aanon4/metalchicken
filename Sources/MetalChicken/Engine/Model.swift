import Foundation
import Metal

/// A loaded model: architecture plus GPU weight views for every layer.
/// Built entirely from `ModelArchitecture`; nothing model-specific here.
public final class Model: @unchecked Sendable {
    public enum FFN: Sendable {
        case dense(SwiGLUWeights)
        case moe(MoEWeights)
    }
    public struct Layer: Sendable {
        public let index: Int
        public let attnNorm: GPUTensor
        public let attention: MLAWeights
        public let ffnNorm: GPUTensor
        public let ffn: FFN
    }

    public let arch: ModelArchitecture
    public let mla: MLASpec
    public let context: MetalContext
    public let ops: Ops
    public let weights: ModelWeights
    public let embedding: GPUTensor
    public let layers: [Layer]
    public let finalNorm: GPUTensor
    public let head: GPUTensor
    let attention: MLAAttention
    let moe: MoEFFN?

    public convenience init(directory: URL, context: MetalContext) throws {
        let arch = try ModelArchitecture.load(contentsOf: directory.appendingPathComponent("config.json"))
        try self.init(arch: arch, store: WeightStore(directory: directory), context: context)
    }

    public init(arch: ModelArchitecture, store: WeightStore, context: MetalContext) throws {
        guard case .mla(let mla) = arch.attention else { throw ConfigError.unsupported("attention type") }
        self.arch = arch
        self.mla = mla
        self.context = context
        self.ops = Ops(context: context)
        let w = ModelWeights(store: store, device: context.device)
        self.weights = w
        let h = arch.hiddenSize
        embedding = try w.tensor("model.embed_tokens.weight", shape: [arch.vocabSize, h])
        layers = try arch.layers.map { l in
            let p = "model.layers.\(l.index)"
            let ffn: FFN
            switch l.ffn {
            case .dense(let inter):
                ffn = .dense(try SwiGLUWeights(weights: w, prefix: "\(p).mlp", hidden: h, intermediate: inter))
            case .moe(let spec):
                ffn = .moe(try MoEWeights(weights: w, layer: l.index, spec: spec, hidden: h))
            }
            return Layer(index: l.index,
                         attnNorm: try w.tensor("\(p).input_layernorm.weight", shape: [h]),
                         attention: try MLAWeights(weights: w, layer: l.index, spec: mla, hidden: h),
                         ffnNorm: try w.tensor("\(p).post_attention_layernorm.weight", shape: [h]),
                         ffn: ffn)
        }
        finalNorm = try w.tensor("model.norm.weight", shape: [h])
        head = arch.tieWordEmbeddings ? embedding
            : try w.tensor("lm_head.weight", shape: [arch.vocabSize, h])
        attention = try MLAAttention(context: context, spec: mla, rope: arch.rope, eps: arch.rmsNormEps)
        // All MoE layers share one spec in this architecture description.
        moe = try arch.layers.lazy.compactMap { l -> MoESpec? in
            if case .moe(let s) = l.ffn { return s } else { return nil }
        }.first.map { try MoEFFN(spec: $0, hidden: h) }
    }

    public func makeSession(maxContext: Int, maxChunk: Int = 512) throws -> Session {
        try Session(model: self, maxContext: maxContext, maxChunk: maxChunk)
    }
}

/// One sequence being processed: its KV cache, position, and scratch.
public final class Session: @unchecked Sendable {
    public let model: Model
    public let maxContext: Int
    public let maxChunk: Int
    /// Number of tokens already in the cache.
    public private(set) var position = 0

    let cache: KVCache
    let attnScratch: MLAScratch
    let mlpScratch: SwiGLUScratch?
    let moeScratch: MoEScratch?
    let x, normed, attnOut, ffnOut, logits: MTLBuffer
    let ids, positions: MTLBuffer

    init(model: Model, maxContext: Int, maxChunk: Int) throws {
        self.model = model
        self.maxContext = maxContext
        self.maxChunk = maxChunk
        let ctx = model.context, a = model.arch, h = a.hiddenSize
        cache = try KVCache(context: ctx, spec: model.mla, numLayers: a.numLayers, maxPositions: maxContext)
        attnScratch = try MLAScratch(context: ctx, spec: model.mla, maxTokens: maxChunk, maxContext: maxContext)
        let denseInter = a.layers.compactMap { l -> Int? in
            if case .dense(let i) = l.ffn { return i } else { return nil }
        }.max()
        mlpScratch = try denseInter.map { try SwiGLUScratch(context: ctx, maxTokens: maxChunk, intermediate: $0) }
        moeScratch = try model.moe.map { try MoEScratch(context: ctx, spec: $0.spec, hidden: h, maxTokens: maxChunk) }
        x = try ctx.floatBuffer(count: maxChunk * h)
        normed = try ctx.floatBuffer(count: maxChunk * h)
        attnOut = try ctx.floatBuffer(count: maxChunk * h)
        ffnOut = try ctx.floatBuffer(count: maxChunk * h)
        logits = try ctx.floatBuffer(count: maxChunk * a.vocabSize)
        ids = try ctx.floatBuffer(count: maxChunk)
        positions = try ctx.floatBuffer(count: maxChunk)
    }

    public func reset() { position = 0 }

    public enum LogitsMode { case last, all }

    /// Appends `tokens` to the sequence and returns logits: for the last token
    /// ([vocab]) or for every token ([tokens * vocab]). Long inputs are split
    /// into chunks of at most `maxChunk` tokens.
    public func forward(_ tokens: [Int], logits mode: LogitsMode = .last) throws -> [Float] {
        precondition(!tokens.isEmpty, "no tokens")
        guard position + tokens.count <= maxContext else {
            throw EngineError.contextFull(position + tokens.count, maxContext)
        }
        var all: [Float] = []
        var start = 0
        while start < tokens.count {
            let n = min(maxChunk, tokens.count - start)
            let isLast = start + n == tokens.count
            let rows = mode == .all ? n : (isLast ? 1 : 0)
            let out = try forwardChunk(Array(tokens[start..<(start + n)]), headRows: rows)
            all += out
            start += n
        }
        return all
    }

    /// Runs one chunk; computes logits for the last `headRows` tokens.
    func forwardChunk(_ tokens: [Int], headRows: Int) throws -> [Float] {
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, n = tokens.count
        let start = position
        let idp = ids.contents().bindMemory(to: Int32.self, capacity: n)
        let pp = positions.contents().bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n {
            idp[i] = Int32(tokens[i])
            pp[i] = Int32(start + i)
        }
        try m.context.run { enc in
            try ops.embedding(enc, table: m.embedding, ids: BufferSlice(ids), out: BufferSlice(x), tokens: n)
            for layer in m.layers {
                try ops.rmsNorm(enc, x: BufferSlice(x), weight: layer.attnNorm, out: BufferSlice(normed),
                                rows: n, eps: a.rmsNormEps)
                try m.attention.encode(enc, ops: ops, weights: layer.attention, x: BufferSlice(normed),
                                       out: BufferSlice(attnOut), tokens: n, startPosition: start,
                                       positions: BufferSlice(positions), cache: cache.layers[layer.index],
                                       scratch: attnScratch)
                try ops.add(enc, BufferSlice(x), BufferSlice(attnOut), out: BufferSlice(x), count: n * h)
                try ops.rmsNorm(enc, x: BufferSlice(x), weight: layer.ffnNorm, out: BufferSlice(normed),
                                rows: n, eps: a.rmsNormEps)
                switch layer.ffn {
                case .dense(let w):
                    try ops.swiGLUMLP(enc, weights: w, x: BufferSlice(normed), out: BufferSlice(ffnOut),
                                      rows: n, scratch: mlpScratch!)
                case .moe(let w):
                    try m.moe!.encode(enc, ops: ops, weights: w, x: BufferSlice(normed), out: BufferSlice(ffnOut),
                                      tokens: n, scratch: moeScratch!)
                }
                try ops.add(enc, BufferSlice(x), BufferSlice(ffnOut), out: BufferSlice(x), count: n * h)
            }
            if headRows > 0 {
                let first = n - headRows
                try ops.rmsNorm(enc, x: BufferSlice(x, offset: first * h * 4), weight: m.finalNorm,
                                out: BufferSlice(normed), rows: headRows, eps: a.rmsNormEps)
                try ops.linear(enc, x: BufferSlice(normed), weight: m.head, out: BufferSlice(logits), rows: headRows)
            }
        }
        position += n
        return headRows > 0 ? logits.floats(count: headRows * a.vocabSize) : []
    }
}

extension Session {
    /// Greedy decoding: argmax with lowest-index tie-breaking. Stops after
    /// `maxNewTokens` or at an EOS token (which is included in the result).
    public func generateGreedy(prompt: [Int], maxNewTokens: Int, stopAtEOS: Bool = true,
                               onToken: ((Int) -> Void)? = nil) throws -> [Int] {
        var logits = try forward(prompt)
        var out: [Int] = []
        let eos = Set(model.arch.eosTokenIDs)
        for i in 0..<maxNewTokens {
            let next = argmax(logits)
            out.append(next)
            onToken?(next)
            if stopAtEOS && eos.contains(next) { break }
            if i + 1 < maxNewTokens { logits = try forward([next]) }
        }
        return out
    }
}

/// Index of the largest value; the lowest index wins ties. NaN never wins.
public func argmax(_ v: [Float]) -> Int {
    var best = 0
    for i in 1..<v.count where v[i] > v[best] || (v[best].isNaN && !v[i].isNaN) { best = i }
    return best
}
