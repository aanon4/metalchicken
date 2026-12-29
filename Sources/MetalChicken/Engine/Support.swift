import Foundation

extension ModelArchitecture {
    /// Switches this description sets that the engine cannot run yet, in
    /// words (empty: it can run it). `Model` refuses a model with any; the
    /// catalog shows them. A switch moves out of this list when its engine
    /// support is checked against transformers, not merely written.
    ///
    /// Two step paths exist today: the MLA path (DeepSeek-shaped: every
    /// layer MLA, one residual stream) and the general path (attention /
    /// DeltaNet layers, one residual stream or hyper-connections, dense or
    /// MoE FFNs).
    public var unsupportedFeatures: [String] {
        var out: [String] = []
        func add(_ s: String) { if !out.contains(s) { out.append(s) } }

        // Whole-model switches.
        // LayerNorms on the general single-stream path, before each block (StarCoder2).
        if norm.kind != .rms && (residual != .single || isDeepseekShaped || norm.placement != .pre
                                 || norm.weightOffset != 0 || mtp != nil) {
            add("\(norm.kind.rawValue) norms outside one-stream pre-norm layers")
        }
        if norm.kind != .rms && layers.contains(where: { $0.mixers.contains { if case .attention(let a) = $0.mixer { a.qkNorm } else { false } } }) {
            add("\(norm.kind.rawValue) norms with q / k norms")
        }
        if norm.placement == .post && (residual != .single || isDeepseekShaped || layers.contains { !$0.isClassic }) {
            add("post norm placement outside one-stream classic layers")
        }
        if activation == .gelu { add("activation gelu") }
        // Ungated dense MLPs run on the general single-stream path (Nemotron-H).
        if !gatedFFN && (isDeepseekShaped || residual != .single) {
            add("ungated FFN with MLA or hyper-connections")
        }
        // Dense MLP biases on the general single-stream path (StarCoder2, Llama's mlp_bias).
        if parallelBlocks && (isDeepseekShaped || residual != .single || norm.placement != .pre
                              || layers.contains { !$0.isClassic }) {
            add("parallel blocks outside one-stream pre-norm classic layers")
        }
        if mlpBias && (isDeepseekShaped || residual != .single || layers.contains { $0.ffn?.isMoE == true }) {
            add("FFN biases with MLA, hyper-connections or experts")
        }
        // Final softcap after the head (Muse Glimmer); the MTP head's drafts would need it too.
        if finalLogitSoftcap != nil && mtp != nil { add("final logit softcapping with an MTP head") }
        // Muse Glimmer's norm switches, on the general single-stream path.
        if (embeddingNorm || norm.outputEps != nil || norm.finalWeightOffset != nil)
            && (isDeepseekShaped || residual != .single || mtp != nil) {
            add("embedding norm or separate output-norm eps / final-norm offset with MLA or hyper-connections")
        }
        let hasMoE = layers.contains { if case .moe = $0.ffn { true } else { false } }
        let moes = layers.compactMap { if case .moe(let m) = $0.ffn { m } else { nil } }
        // `Model.moe` is one block for every layer (its spec was the first layer's, silently).
        if let m = moes.first, moes.contains(where: { $0 != m }) { add("expert blocks that differ between layers") }
        // Experts run their own activation (`expertActivation`); SiLU ones would ignore the model's.
        if activation != .silu && (mtp != nil || moes.contains { $0.expertActivation == .silu }) {
            add("activation \(activation.rawValue) in experts")
        }
        if moes.contains(where: { $0.expertActivation == .relu2Ungated }) && activation != .relu2 {
            add("ungated relu2 experts with dense activation \(activation.rawValue)")
        }
        let gptOssMoE = moes.contains { $0.expertBias || $0.expertActivation != .silu || $0.router.logitBias
            || $0.latentSize != nil }
        if moes.contains(where: { $0.router.logitBias && $0.router.scoring != .softmax }) {
            add("router logit bias with sigmoid scoring")
        }

        if mlpGateScale != nil || mlpOutputScale != nil {
            if hasMoE || mtp != nil { add("MLP multipliers with experts") }
            if residual != .single || isDeepseekShaped { add("MLP multipliers with MLA or hyper-connections") }
        }
        let mixers = layers.flatMap { $0.mixers.map(\.mixer) } + (mtp?.mixers ?? [])
        // Layer shapes: the general single-stream path runs mixer-only,
        // FFN-only and parallel-mixer layers; a layer holds at most one
        // recurrent mixer and one attention mixer (state and cache are kept
        // per layer).
        for l in layers where !l.isClassic {
            if residual != .single || mtp != nil { add("layers other than one mixer + FFN with hyper-connections") }
            if l.mixers.contains(where: { if case .mla = $0.mixer { true } else { false } }) {
                add("MLA layers other than one mixer + FFN")
            }
            let recurrent = l.mixers.filter {
                switch $0.mixer { case .gatedDeltaNet, .mamba2: true; default: false }
            }.count
            let attention = l.mixers.filter { if case .attention = $0.mixer { true } else { false } }.count
            if recurrent > 1 || attention > 1 { add("layers with two mixers of one kind") }
            if l.mixers.isEmpty && l.ffn == nil { add("empty layers") }
            if l.mixers.count > 1 && norm.placement == .sandwich { add("parallel mixers with sandwich norms") }
        }
        let hasMLA = mixers.contains { if case .mla = $0 { true } else { false } }
        if hasMLA {
            if !isDeepseekShaped { add("MLA layers alongside other mixers or with hyper-connections") }
            if norm.weightOffset != 0 { add("(1 + w) norms with MLA") }
            if case .llama3 = rope.kind { add("llama3 rope with MLA") }
            if case .linear = rope.kind { add("linear rope with MLA") }
            if case .longrope = rope.kind { add("longrope with MLA") }
            if norm.placement != .pre { add("\(norm.placement.rawValue) norm placement with MLA") }
            if activation != .silu { add("activation \(activation.rawValue) with MLA") }
            if embeddingScale != nil { add("scaled token embeddings with MLA") }
            if gptOssMoE { add("expert biases, clamped, ungated or latent experts or router logit bias with MLA") }
            if residualScale != nil || logitScale != nil { add("residual or logit multipliers with MLA") }
            if names.gateUp != nil { add("fused gate / up projections with MLA") }
            if names.fusedQKV != nil { add("fused q / k / v projections with MLA") }
        } else {
            // The general path, as checked so far (Qwen4, Llama / Qwen2 / Qwen3 /
            // Mistral, Gemma 3).
            if residual == .single {
                if norm.placement != .pre && (names.attnOutNorm == nil || names.ffnOutNorm == nil) {
                    add("\(norm.placement.rawValue) norms without their names")
                }
                if mtp != nil { add("an MTP head without hyper-connections") }
                if ngram != nil { add("n-gram embedding without hyper-connections") }
            }
            if rope.interleaved && residual != .single { add("interleaved rope with hyper-connections") }
            if case .yarn = rope.kind, residual != .single { add("YaRN rope with hyper-connections") }
            if case .longrope = rope.kind, residual != .single { add("longrope with hyper-connections") }
            if residual != .single {
                if gptOssMoE { add("expert biases, clamped, ungated or latent experts or router logit bias with hyper-connections") }
                if norm.placement != .pre { add("\(norm.placement.rawValue) norm placement with hyper-connections") }
                if embeddingScale != nil { add("scaled token embeddings with hyper-connections") }
                if activation != .silu { add("activation \(activation.rawValue) with hyper-connections") }
                if residualScale != nil || logitScale != nil { add("residual or logit multipliers with hyper-connections") }
                if names.fusedQKV != nil { add("fused q / k / v projections with hyper-connections") }
            }
        }
        for m in mixers {
            guard case .mamba2(let s) = m else { continue }
            if residual != .single { add("Mamba2 with hyper-connections") }
            // transformers clamps dt in prefill only: a limit would make the two paths differ.
            if s.timeStepMin != 0 || s.timeStepMax != .infinity { add("Mamba2 time_step_limit") }
        }
        for m in mixers {
            guard case .attention(let a) = m else { continue }
            if a.outputGate && !a.qkNorm { add("attention output gate without q/k norms") }
            if a.gateProjection && !a.outputGate { add("a gate projection without an output gate") }
            if a.gateProjection && (residual != .single || mtp != nil) { add("attention gate projection with hyper-connections") }
            if !a.qkNormWeight && (a.qkNormWhole || residual != .single) {
                add("q/k norms without weights over the whole projection or with hyper-connections")
            }
            if a.qkNormWhole && (a.outputGate || a.indexer != nil || residual != .single) {
                add("whole-projection q/k norms with an output gate, indexer or hyper-connections")
            }
            if a.slidingWindow != nil && a.indexer != nil { add("sliding-window attention with an indexer") }
            if a.logitSoftcap != nil { add("attention logit softcapping") }
            if a.sinks && (hasMLA || residual != .single) { add("attention sinks with MLA or hyper-connections") }
            if a.rope == nil && (hasMLA || residual != .single) { add("attention layers without rope with hyper-connections") }
            else if a.rope != rope && (hasMLA || residual != .single) { add("per-layer rope settings") }
            if let r = a.rope {
                if r.interleaved && !hasMLA && residual != .single { add("interleaved rope with hyper-connections") }
                if case .yarn = r.kind, !hasMLA, residual != .single { add("YaRN rope with hyper-connections") }
                if case .longrope = r.kind, !hasMLA, residual != .single { add("longrope with hyper-connections") }
                if case .longrope = r.kind, a.indexer != nil { add("longrope with an indexer") }
            }
        }
        for m in mixers {
            guard case .gatedDeltaNet(let d) = m, d.isProduct else { continue }
            if !d.separateProjections || !d.groupedNorm || d.outputGate != .silu || d.updates < 1 {
                add("DeltaNet with several updates, separate projections or a grouped norm, but not all of them with a SiLU gate")
            }
            if residual != .single || mtp != nil { add("DeltaProduct with hyper-connections") }
        }
        if let loop {
            if residual != .single || mtp != nil || ngram != nil || hasMLA || parallelBlocks || norm.kind != .rms
                || norm.placement != .pre || norm.weightOffset != 0 {
                add("looped layers outside one-stream models with plain RMS pre-norms")
            }
            if layers.dropFirst(loop.firstLayer).contains(where: { $0.mixers.count + ($0.ffn == nil ? 0 : 1) != 1 }) {
                add("conditioned layers of more than one block")
            }
        }
        if case .unsupported(let q) = quantization { add("quantization \(q)") }
        return out
    }
}
