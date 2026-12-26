import Foundation

extension ModelArchitecture {
    /// Multi-line human-readable summary (used by `chicken inspect`).
    public var summary: String {
        var lines: [String] = []
        let type = wrapperModelType.map { "\(modelType) (in \($0))" } ?? modelType
        lines.append("family         \(family) (model type \(type))")
        lines.append("hidden         \(hiddenSize), vocab \(vocabSize), layers \(numLayers), max pos \(maxPositionEmbeddings)")
        var seen: [MixerSpec] = []
        for l in layers where !seen.contains(l.mixer) {
            seen.append(l.mixer)
            let at = layers.filter { $0.mixer == l.mixer }.map(\.index)
            let which = at.count == layers.count ? "all layers" : "\(at.count) layers"
            switch l.mixer {
            case .mla(let m):
                let q = m.qLoraRank.map { "q_lora \($0)" } ?? "no q compression"
                lines.append("attention      MLA, \(m.numHeads) heads, \(q), kv_lora \(m.kvLoraRank), "
                    + "nope \(m.qkNopeHeadDim) + rope \(m.qkRopeHeadDim), v \(m.vHeadDim), "
                    + "cache entry \(m.kvCacheEntryWidth), scale \(m.softmaxScale) (\(which))")
            case .attention(let a):
                let ix = a.indexer.map { "indexer \($0.numHeads) heads x \($0.headDim), groups of \($0.compressRatio), "
                    + "budget \($0.budget)" } ?? "full"
                var opts: [String] = []
                if a.outputGate { opts.append("gated") }
                if a.qkNorm { opts.append("q/k norm") }
                if a.qkvBias { opts.append("qkv bias") }
                if let w = a.slidingWindow { opts.append("window \(w)") }
                if let c = a.logitSoftcap { opts.append("softcap \(c)") }
                if a.sinks { opts.append("sinks") }
                if a.rope == nil { opts.append("no rope") } else if a.rope != rope { opts.append("own rope") }
                opts.append(ix)
                lines.append("attention      GQA \(a.numHeads)/\(a.numKVHeads) heads x \(a.headDim), "
                    + "\(opts.joined(separator: ", ")) (\(which))")
            case .gatedDeltaNet(let d):
                lines.append("linear attn    Gated DeltaNet, qk \(d.numKeyHeads) x \(d.keyHeadDim), "
                    + "v \(d.numValueHeads) x \(d.valueHeadDim), conv \(d.convKernel) (\(which))")
            case .mamba2(let m):
                lines.append("state space    Mamba2, \(m.numHeads) heads x \(m.headDim), state \(m.stateSize), "
                    + "\(m.groups) group(s), conv \(m.convKernel)\(m.convBias ? " + bias" : "") (\(which))")
            }
        }
        if case .hyper(let n, let r) = residual { lines.append("residual       \(n) hyper-connection streams, rank \(r)") }
        if let g = ngram {
            lines.append("n-gram embed   before layer \(g.layer): \(g.ngramSize)-grams, \(g.heads) heads x \(g.headDim), "
                + "conv \(g.convKernel) dilation \(g.convDilation)")
        }
        if let m = mtp { lines.append("MTP            \(m.numLayers) layer(s)") }
        var rope = "theta \(rope.theta), dim \(rope.dim), \(rope.interleaved ? "interleaved" : "half-split")"
        if case .yarn(let y) = self.rope.kind {
            rope += ", YaRN factor \(y.factor) orig \(y.originalMaxPositionEmbeddings) attn factor \(y.attentionFactor)"
        }
        lines.append("rope           \(rope)")
        let dense = layers.filter { !$0.ffn.isMoE }.map(\.index)
        lines.append("dense layers   \(dense.isEmpty ? "none" : dense.map(String.init).joined(separator: ","))")
        if case .moe(let e) = layers.first(where: { $0.ffn.isMoE })?.ffn {
            let r = e.router
            lines.append("MoE            \(e.numRoutedExperts) routed top-\(e.topK) + \(e.numSharedExperts) shared"
                + "\(e.sharedExpertGate ? " (gated, inter \(e.sharedIntermediateSize))" : ""), "
                + "inter \(e.expertIntermediateSize); \(r.scoring.rawValue)"
                + "\(r.usesCorrectionBias ? " + bias" : "")\(r.normalizeTopK ? ", normalized" : ""), "
                + "scale \(r.routedScalingFactor), groups \(r.topKGroups)/\(r.numGroups)")
        }
        lines.append("norms          \(norm.kind.rawValue), eps \(norm.eps), \(norm.placement.rawValue)"
            + (norm.weightOffset != 0 ? ", (\(norm.weightOffset) + w)" : ""))
        lines.append("FFN            \(activation.rawValue)\(gatedFFN ? ", gated" : "")\(mlpBias ? ", biases" : "")")
        if let s = embeddingScale { lines.append("embed scale    \(s)") }
        if let c = finalLogitSoftcap { lines.append("logit softcap  \(c)") }
        lines.append("tied head      \(tieWordEmbeddings)")
        lines.append("tokens         bos \(bosTokenID.map(String.init) ?? "-"), eos \(eosTokenIDs)")
        if let q = quantMethod { lines.append("quantization   \(q)") }
        let gaps = unsupportedFeatures
        lines.append("engine         " + (gaps.isEmpty ? "supported" : "not yet: " + gaps.joined(separator: "; ")))
        return lines.joined(separator: "\n")
    }
}
