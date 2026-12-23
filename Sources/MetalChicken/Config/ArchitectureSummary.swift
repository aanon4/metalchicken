import Foundation

extension ModelArchitecture {
    /// Multi-line human-readable summary (used by `chicken inspect`).
    public var summary: String {
        var lines: [String] = []
        let type = wrapperModelType.map { "\(modelType) (in \($0))" } ?? modelType
        lines.append("model type     \(type)")
        lines.append("hidden         \(hiddenSize), vocab \(vocabSize), layers \(numLayers), max pos \(maxPositionEmbeddings)")
        if case .mla(let m) = attention {
            let q = m.qLoraRank.map { "q_lora \($0)" } ?? "no q compression"
            lines.append("attention      MLA, \(m.numHeads) heads, \(q), kv_lora \(m.kvLoraRank), "
                + "nope \(m.qkNopeHeadDim) + rope \(m.qkRopeHeadDim), v \(m.vHeadDim), "
                + "cache entry \(m.kvCacheEntryWidth), scale \(m.softmaxScale)")
        }
        var rope = "theta \(rope.theta), dim \(rope.dim), \(rope.interleaved ? "interleaved" : "half-split")"
        if case .yarn(let y) = self.rope.kind {
            rope += ", YaRN factor \(y.factor) orig \(y.originalMaxPositionEmbeddings) attn factor \(y.attentionFactor)"
        }
        lines.append("rope           \(rope)")
        let dense = layers.filter { !$0.ffn.isMoE }.map(\.index)
        lines.append("dense layers   \(dense.isEmpty ? "none" : dense.map(String.init).joined(separator: ","))")
        if case .moe(let e) = layers.first(where: { $0.ffn.isMoE })?.ffn {
            let r = e.router
            lines.append("MoE            \(e.numRoutedExperts) routed top-\(e.topK) + \(e.numSharedExperts) shared, "
                + "inter \(e.expertIntermediateSize); \(r.scoring.rawValue)"
                + "\(r.usesCorrectionBias ? " + bias" : "")\(r.normalizeTopK ? ", normalized" : ""), "
                + "scale \(r.routedScalingFactor), groups \(r.topKGroups)/\(r.numGroups)")
        }
        lines.append("tied head      \(tieWordEmbeddings)")
        lines.append("tokens         bos \(bosTokenID.map(String.init) ?? "-"), eos \(eosTokenIDs)")
        if let q = quantMethod { lines.append("quantization   \(q)") }
        return lines.joined(separator: "\n")
    }
}
