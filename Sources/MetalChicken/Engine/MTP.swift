import Foundation
import Metal

/// Multi-token prediction head of a hyper-connection (Qwen4-style) model:
/// from the final residual streams H_t at position t and the token x_{t+1},
/// predicts x_{t+2}.
///
/// transformers ignores the `mtp.*` weights, so the wiring follows the main
/// model's blocks and the weight shapes (checked by draft acceptance on the
/// real model, `Session.mtpAcceptance`):
///   streams = fc_hidden(pre_fc_norm_hidden(H_t))        per stream (grouped norm)
///           + fc_embedding(pre_fc_norm_embedding(embed(x_{t+1})))   added to every stream
///   streams = one decoder layer (hyper read -> attention -> hyper write,
///             hyper read -> MoE -> hyper write), with its own attention cache
///   logits  = lm_head(mtp.hyper_connection_mixer(streams))
/// (the split form of the usual fc(cat[embedding, hidden])). Rope offsets do
/// not matter: attention sees relative positions only.
public final class MTPHead: @unchecked Sendable {
    public let fcEmbedding, fcHidden: GPUTensor     // [hidden, hidden]
    public let normEmbedding: GPUTensor             // [hidden]
    public let normHidden: GPUTensor                // [streams * hidden]
    public let mixer: HyperWeights                  // final stream reduction
    public let layer: Model.Layer

    /// Loads the head if the model declares one the engine supports (one
    /// indexed-attention + MoE layer) and its weights are present; else nil.
    static func load(weights w: ModelWeights, arch a: ModelArchitecture, plan: PartitionPlan) throws -> MTPHead? {
        guard let spec = a.mtp, spec.numLayers == 1, case .attention(let att) = spec.mixers[0],
              case .hyper(let streams, let rank) = a.residual, w.contains("mtp.fc_embedding.weight"),
              let moe = a.layers.lazy.compactMap({ l -> MoESpec? in if case .moe(let s) = l.ffn { s } else { nil } }).first
        else { return nil }
        return try MTPHead(weights: w, attention: att, moe: moe, hidden: a.hiddenSize, streams: streams, rank: rank,
                           layerIndex: a.numLayers, plan: plan, quantization: a.quantization)
    }

    init(weights w: ModelWeights, attention att: AttentionSpec, moe: MoESpec, hidden h: Int, streams: Int,
         rank: Int, layerIndex: Int, plan: PartitionPlan, quantization: WeightQuantization?) throws {
        fcEmbedding = try w.tensor("mtp.fc_embedding.weight", shape: [h, h])
        fcHidden = try w.tensor("mtp.fc_hidden.weight", shape: [h, h])
        normEmbedding = try w.tensor("mtp.pre_fc_norm_embedding.weight", shape: [h])
        normHidden = try w.tensor("mtp.pre_fc_norm_hidden.weight", shape: [streams * h])
        mixer = try HyperWeights(weights: w, prefix: "mtp.hyper_connection_mixer", hidden: h, streams: streams,
                                 rank: rank, inject: false, quantization: quantization)
        let p = "mtp.layers.0"
        let pair = Model.HyperPair(
            attn: try HyperWeights(weights: w, prefix: "\(p).attn_hyper_connection", hidden: h, streams: streams,
                                   rank: rank, inject: true, quantization: quantization),
            ffn: try HyperWeights(weights: w, prefix: "\(p).mlp_hyper_connection", hidden: h, streams: streams,
                                  rank: rank, inject: true, quantization: quantization))
        layer = Model.Layer(
            index: layerIndex,
            mixer: .attention(try AttentionWeights(weights: w, prefix: "\(p).self_attn", spec: att, hidden: h,
                                                   quantization: quantization)),
            ffn: .moe(try MoEWeights(weights: w, layer: layerIndex, spec: moe, hidden: h, plan: plan,
                                     quantization: quantization, prefix: "\(p).mlp")),
            attnNorm: nil, ffnNorm: nil, hyper: pair)
    }
}

/// Per-session MTP state: the head's attention cache; its two stream
/// buffers are the batch's.
final class MTPResources: @unchecked Sendable {
    let cache: AttentionCache
    let a, b: MTLBuffer   // [maxRows, streams * hidden]

    init(model m: Model, head: MTPHead, capacity: Int, scratch: HybridScratch) throws {
        guard case .attention(let w) = head.layer.mixer else { throw ConfigError.unsupported("MTP mixer") }
        cache = try AttentionCache(context: m.context, spec: w.spec, maxPositions: capacity,
                                   format: scratch.attn.map { m.ops.cacheFormat(w, scratch: $0) } ?? .floats)
        a = scratch.mtpA!
        b = scratch.mtpB!
    }
}

extension Session {
    /// The MTP head over `n` positions starting at `start`: hidden streams
    /// from `hidden` (n rows of streams * hidden), the next tokens from ids
    /// slot `slot` (positions from the same slot). Writes logits for the last
    /// `headRows` rows (default all), for the first `vocabulary` token ids
    /// (default all; rows keep the full vocabulary's stride). Uses the main
    /// step's scratch, so it must not overlap a main step.
    func buildMTPWork(tokens n: Int, hidden: BufferSlice, slot: Int, start: Int, headRows: Int? = nil,
                      vocabulary: Int? = nil) throws -> Segment {
        let rows = headRows ?? n, first = n - rows
        try ensureLogitRows(rows)
        let v = model.arch.vocabSize, k = min(vocabulary ?? v, v)
        precondition(k >= 1, "empty draft vocabulary")
        let headWeight = k == v ? model.head : model.head.rows(0..<k)
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, sN = a.residual.streams, norm = a.norm
        guard let head = m.mtp, let r = hybrid, let mr = r.mtp else { throw ConfigError.unsupported("model without MTP head") }
        guard case .attention(let att) = head.layer.mixer, case .moe(let moe) = head.layer.ffn,
              let hp = head.layer.hyper else { throw ConfigError.unsupported("MTP layer") }
        let A = BufferSlice(mr.a), B = BufferSlice(mr.b)
        let mixed = BufferSlice(r.mixed), y = BufferSlice(r.blockOut)
        var seg = Segment(label: "mtp")
        seg.add("mtp input", bytes: head.fcHidden.byteCount + head.fcEmbedding.byteCount) { enc in
            // Hidden part, per stream: B = fc_hidden(norm(H)).
            try ops.normRows(enc, x: hidden, weight: head.normHidden, out: A, rows: n * sN, dim: h, eps: norm.eps, offset: norm.weightOffset)
            try ops.linear(enc, x: A, weight: head.fcHidden, out: B, rows: n * sN)
            // Embedding part, added to every stream.
            try ops.embedding(enc, table: m.embedding, ids: self.idsSlot(slot), out: BufferSlice(self.x), tokens: n)
            try ops.normRows(enc, x: BufferSlice(self.x), weight: head.normEmbedding, out: BufferSlice(self.normed),
                             rows: n, dim: h, eps: norm.eps, offset: norm.weightOffset)
            try ops.linear(enc, x: BufferSlice(self.normed), weight: head.fcEmbedding, out: BufferSlice(self.attnOut), rows: n)
            try ops.hyperExpand(enc, x: BufferSlice(self.attnOut), streams: A, tokens: n, hidden: h, count: sN)
            try ops.add(enc, B, A, out: B, count: n * sN * h)
        }
        seg.add("mtp attention", bytes: hp.attn.byteCount + att.byteCount) { enc in
            try ops.hyperRead(enc, w: hp.attn, streams: B, mixed: mixed, tokens: n, hidden: h, count: sN, norm: norm,
                              scratch: r.hyper)
            try ops.attention(enc, w: att, x: mixed, out: y, tokens: n, start: start,
                                     positions: self.positionsSlot(slot), invFreq: m.invFreq!, ropeDim: a.rope.dim,
                                     cache: mr.cache, norm: norm, scratch: r.attn!)
            try ops.hyperWrite(enc, streams: B, y: y, tokens: n, hidden: h, count: sN, scratch: r.hyper)
        }
        seg.add("mtp MoE", bytes: hp.ffn.byteCount + moe.bytesRead(tokens: n)) { enc in
            try ops.hyperRead(enc, w: hp.ffn, streams: B, mixed: mixed, tokens: n, hidden: h, count: sN, norm: norm,
                              scratch: r.hyper)
            try m.moe!.encode(enc, ops: ops, weights: moe, x: mixed, out: y, tokens: n, scratch: self.moeScratch!)
            try ops.hyperWrite(enc, streams: B, y: y, tokens: n, hidden: h, count: sN, scratch: r.hyper)
        }
        if rows > 0 { seg.add("mtp head", bytes: head.mixer.byteCount + headWeight.byteCount) { enc in
            try ops.hyperRead(enc, w: head.mixer, streams: BufferSlice(mr.b, offset: first * sN * h * 4),
                              mixed: BufferSlice(self.normed), tokens: rows, hidden: h, count: sN, norm: norm,
                              scratch: r.hyper)
            try ops.linear(enc, x: BufferSlice(self.normed), weight: headWeight, out: BufferSlice(self.logits), rows: rows,
                           outStride: v)
        } }
        return seg
    }

    /// Teacher-forced check of the MTP head on a fresh session: runs the main
    /// model over `tokens` (one chunk), then the head at every position t
    /// with token t + 1. Returns, per position t < count - 2, the main
    /// model's prediction for token t + 2 and the head's.
    public func mtpAcceptance(_ tokens: [Int]) throws -> (main: [Int], draft: [Int]) {
        guard speculative else { throw ConfigError.unsupported("session made with speculative: false") }
        precondition(position == 0 && tokens.count >= 3 && tokens.count <= maxChunk, "fresh session, 3...maxChunk tokens")
        let n = tokens.count, v = model.arch.vocabSize
        func argmaxRows(_ rows: Int) -> [Int] {
            let p = logits.contents().bindMemory(to: Float.self, capacity: rows * v)
            return (0..<rows).map { r in
                var best = 0
                for i in 1..<v where p[r * v + i] > p[r * v + best] { best = i }
                return best
            }
        }
        _ = try forward(tokens, logits: .all)
        let main = argmaxRows(n)
        // Head inputs: H_t (the streams after the chunk) and token t + 1, t < n - 1.
        writeInputs(slot: 1, tokens: Array(tokens[1...]), startPosition: 0)
        let seg = try buildMTPWork(tokens: n - 1, hidden: BufferSlice(hybrid!.streams), slot: 1, start: 0)
        try model.context.run { enc in for w in seg.work { try batch.spoilScratch(enc); try w.body(enc) } }
        let draft = argmaxRows(n - 1)
        // Head row t predicts token t + 2; the main model's prediction for it is row t + 1.
        return (Array(main[1..<(n - 1)]), Array(draft[0..<(n - 2)]))
    }
}
