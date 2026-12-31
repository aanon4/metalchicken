import Metal

/// Attention of generation steps on the neural accelerators, with float32
/// accuracy (attention/attend_step, merge_step, indexer_step): each query reads
/// only the keys it needs, once, and leaves a partial output per slice of them,
/// not per 64 keys, so long contexts cost little more than reading them.
/// `numerics.decodeKernels` `.tensor`. A row's bits depend on its own
/// position, keys and picks, never on the step's rows.
extension Ops {
    /// kStepSlices, kStepGroups x 4 and kStepHeads in the kernels.
    static let stepSlices = 40, stepKeys = 64, stepHeads = 8

    /// Mirrors `StepAttendParams`.
    struct StepAttendParams {
        var rows, firstRow, heads, kvHeads, slots, listStride, window, sinks, gateStride: UInt32
        var scale: Float
    }

    /// Whether the kernels take this shape.
    static func stepAttentionSupported(_ a: AttentionSpec) -> Bool {
        guard [64, 128, 256].contains(a.headDim), a.numKVHeads > 0, a.numHeads % a.numKVHeads == 0,
              a.numHeads / a.numKVHeads % stepHeads == 0 else { return false }
        guard let ix = a.indexer else { return true }
        // Groups of 4 positions; qsa_scores_step's and qsa_select_step's shapes; room beside the keys and values (`stepAttention`).
        return ix.compressRatio == 4 && ix.budget / 4 >= 4 && ix.headDim % 16 == 0 && ix.headDim <= a.headDim
            && [1, 2, 4, 8].contains(ix.numHeads) && a.slidingWindow == nil
    }

    /// Whether sequences of these layers below `matmulMinRows` tokens run them: by the layer and the settings only.
    func takesStepAttention(_ a: AttentionSpec, scratch s: AttentionScratch) -> Bool {
        decodeKernels == .tensor && s.kernels != .reference && s.partO != nil && Self.stepAttentionSupported(a)
            && context.hasDecodeLayout && context.hasAttendLayout
    }

    /// Whether a sequence's cache of this layer holds split rows (`AttentionCache.split`): if all its tokens go through the
    /// step kernels or, in larger chunks, the accelerators' (attention/attend_tensor), which are the ones that read them.
    func splitsCache(_ w: AttentionWeights, scratch s: AttentionScratch) -> Bool {
        let a = w.spec
        return splitCaches && takesStepAttention(a, scratch: s) && canFuseHeadNormRope(w) && a.rope?.longFrom == nil
            && (a.indexer == nil || w.indexQ != nil && w.indexK != nil && w.indexQNorm != nil && w.indexKNorm != nil && s.tileBlocks != nil)
            && attentionTensorFrom > 0 && attentionTensorFrom <= matmulMinRows && Self.hasTensorAttention(a, context)
    }

    /// UInt32s of a row's list.
    static func stepListStride(_ a: AttentionSpec, maxGroups: Int) -> Int {
        a.indexer.map { min($0.budget / $0.compressRatio, maxGroups) + 2 } ?? 0
    }

    /// The slices a row that sees up to `positions` keys, in whole groups, may have.
    static func stepSlices(positions: Int) -> Int { min(stepSlices, (positions + stepKeys - 1) / stepKeys) }

    /// Attention of `rows` rows of q over their sequences' caches (`table`, `count`
    /// of them; `reads`: the caches) into `out`: every key from the window's start, or with
    /// `listed` those of the rows' lists in the scratch. `positions`: more than any row's position.
    func attendStep(_ enc: MTLComputeCommandEncoder, q: BufferSlice, table: BufferSlice?, sequences: [QSASequence], reads: [MTLBuffer],
                    rows n: Int, positions: Int, listed: Bool, out: BufferSlice, spec a: AttentionSpec, scratch s: AttentionScratch,
                    gate: BufferSlice? = nil, gateStride: Int = 0, sinks: MTLBuffer? = nil, splitCache: Bool = false) throws {
        let hd = a.headDim, words = listed ? Self.stepListStride(a, maxGroups: s.maxGroups) : 0
        let slots = min(Self.stepSlices, s.maxBlocks)
        let seen = listed ? words * 4 : a.slidingWindow.map { $0 + 8 } ?? positions
        let partO = s.partO!, partML = s.partML!
        // Rows whose partials fit what the scratch planned for (`splitTokens` at a slice per 64 keys, or more).
        let most = min(s.scoreBytes / (a.numHeads * slots * hd * 4), s.splitTokens * s.maxBlocks / slots)
        precondition(most > 0 && positions <= s.maxBlocks * AttentionScratch.splitKeys, "attention scratch too small")
        for b in reads { enc.useResource(b, usage: .read) }
        let lists = listed ? s.selected! : partML, suffix = listed ? "listed" : "all"
        func common(_ p: StepAttendParams) {
            if let table {
                bind(enc, table, 1)
            } else {
                enc.setBytes(sequences, length: sequences.count * MemoryLayout<QSASequence>.stride, index: 1)
            }
            set(enc, UInt32(sequences.count), index: 2)
            enc.setBuffer(lists, offset: 0, index: 3)
            set(enc, p, index: 6)
        }
        for r in stride(from: 0, to: n, by: most) {
            let rows = min(most, n - r)
            let p = StepAttendParams(rows: UInt32(rows), firstRow: UInt32(r), heads: UInt32(a.numHeads), kvHeads: UInt32(a.numKVHeads),
                                     slots: UInt32(slots), listStride: UInt32(words), window: UInt32(a.slidingWindow ?? 0),
                                     sinks: sinks == nil ? 0 : 1, gateStride: UInt32(gate == nil ? 0 : gateStride), scale: a.softmaxScale)
            enc.setComputePipelineState(try hybridPipeline("qsa_attend_step_\(suffix)_d\(hd)\(splitCache ? "_split" : "")"))
            common(p)
            bind(enc, q, 0)
            enc.setBuffer(partO, offset: 0, index: 4); enc.setBuffer(partML, offset: 0, index: 5)
            enc.launchThreadgroups(MTLSize(width: a.numHeads / Self.stepHeads, height: min(slots, Self.stepSlices(positions: min(positions, seen))), depth: rows),
                                   threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))
            enc.setComputePipelineState(try hybridPipeline("qsa_merge_step_\(suffix)"))
            common(p)
            enc.setBuffer(partO, offset: 0, index: 0); bind(enc, out, 4); enc.setBuffer(partML, offset: 0, index: 5)
            bind(enc, gate ?? BufferSlice(partML), 7)
            enc.setBuffer(sinks ?? partML, offset: 0, index: 8)
            enc.launchThreadgroups(MTLSize(width: a.numHeads, height: rows, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: hd / 4, height: 1, depth: 1))
        }
    }

    /// Whether `attention` over these sequences goes through `stepAttention`.
    func usesStepAttention(_ w: AttentionWeights, sequences: [AttentionSequence], scratch s: AttentionScratch) -> Bool {
        let a = w.spec
        guard takesStepAttention(a, scratch: s), canFuseHeadNormRope(w), a.rope?.longFrom == nil,
              sequences.count <= min(Self.maxQSASequences, Self.maxScatterTargets), sequences.allSatisfy({ $0.tokens < matmulMinRows }) else { return false }
        guard a.indexer != nil else { return true }
        return w.indexQ != nil && w.indexK != nil && w.indexQNorm != nil && w.indexKNorm != nil
            && sequences.allSatisfy { $0.cache.rawIndexKeys != nil && $0.cache.indexKeys != nil }
    }

    /// `attention` up to the gated output (s.out; or not gated yet: returns
    /// false) in few stages: what does not depend on each other runs side by
    /// side. The indexer only where it has more groups to choose from than its budget.
    func stepAttention(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, x: BufferSlice, rows n: Int, sequences: [AttentionSequence],
                       positions: BufferSlice, invFreq: MTLBuffer, ropeDim: Int, norm: NormSpec, scratch s: AttentionScratch,
                       split: SplitRows?, power: Float) throws -> Bool {
        let a = w.spec, hd = a.headDim, heads = a.numHeads, kvh = a.numKVHeads, row = kvh * hd, r = a.rope!
        let alone = sequences.count == 1 ? sequences[0] : nil
        func stage(_ launches: [LaunchStep]) throws { if !launches.isEmpty { try enc.launchLanes(launches.map { [$0] }) } }
        func lin(_ weight: GPUTensor, _ to: BufferSlice) -> LaunchStep {
            { try self.linear(enc, x: x, weight: weight, out: to, rows: n, split: split, power: power) }
        }
        // One sequence: into its caches. Several, or caches of split rows: beside each other in s.out, then scattered.
        let splits = sequences[0].cache.split, direct = splits ? nil : alone
        precondition(sequences.allSatisfy { $0.cache.split == splits }, "caches of one format")
        func slot(_ at: Int) -> BufferSlice { BufferSlice(s.out, offset: n * at * 4) }
        let qRaw = BufferSlice(a.qkNorm ? s.qg : s.q), kRaw = slot(0)
        let v = direct.map { BufferSlice($0.cache.values, offset: $0.start * row * 4) } ?? slot(row)
        let k = direct.map { BufferSlice($0.cache.keys, offset: $0.start * row * 4) } ?? slot(2 * row)
        func scatter(_ from: BufferSlice, _ width: Int, split: Bool = false, _ cache: @escaping (AttentionCache) -> MTLBuffer) -> LaunchStep {
            { try self.scatterRows(enc, from, width: width, rows: n, targets: sequences.map {
                ($0.row, $0.tokens, BufferSlice(cache($0.cache), offset: $0.start * width * 4))
            }, split: split) }
        }
        let ratio = a.indexer?.compressRatio ?? 1, budget = (a.indexer?.budget ?? 0) / ratio
        func groups(_ q: AttentionSequence) -> Int { (q.start + q.tokens) / ratio }
        let choosing = a.indexer == nil ? [] : sequences.filter { groups($0) > budget }

        var first = [lin(w.q, qRaw), lin(w.k, kRaw), lin(w.v, v)], biases: [LaunchStep] = []
        for (bias, to) in [(w.qBias, qRaw), (w.kBias, kRaw), (w.vBias, v)] {
            if let bias { biases.append { try self.addBias(enc, x: to, bias: bias, rows: n) } }
        }
        var second: [LaunchStep] = [{
            try self.headNormRope(enc, q: qRaw, qOut: BufferSlice(s.q), qInStride: a.gateInQ ? 2 * hd : hd, qHeads: heads, k: kRaw, kOut: k,
                                  kHeads: kvh, qNorm: w.qNorm, kNorm: w.kNorm, rows: n, headDim: hd, eps: norm.eps, offset: norm.weightOffset,
                                  positions: positions, invFreq: invFreq, ropeDim: ropeDim, attnFactor: Float(r.attentionFactor),
                                  interleaved: r.interleaved, longFrom: nil)
        }]
        var third: [LaunchStep] = [], scores: [LaunchStep] = [], picks: [LaunchStep] = []
        if direct == nil {
            second.append(scatter(v, row, split: splits) { $0.values })
            // One sequence has nothing else to wait for there: beside its scores, if it has any.
            let keys = scatter(k, row, split: splits) { $0.keys }
            if alone != nil, !choosing.isEmpty { scores.append(keys) } else { third.append(keys) }
        }
        if let ix = a.indexer, let ik = w.indexK, let iq = w.indexQ, let iqn = w.indexQNorm, let ikn = w.indexKNorm {
            let d = ix.headDim, raw = alone.map { BufferSlice($0.cache.rawIndexKeys!, offset: $0.start * d * 4) } ?? slot(3 * row)
            first.append(lin(ik, raw))
            if alone == nil { second.append(scatter(raw, d) { $0.rawIndexKeys! }) }
            for q in sequences where groups(q) > q.start / ratio {
                let compress: LaunchStep = {
                    try self.compressGroups(enc, q.cache, from: q.start / ratio, to: groups(q), ratio: ratio, dim: d, weight: ikn, norm: norm,
                                            invFreq: invFreq, ropeDim: ropeDim)
                }
                if alone == nil { third.append(compress) } else { second.append(compress) }
            }
            if !choosing.isEmpty {
                let qn = s.indexQ!, qr = s.indexQRaw!, stride = Self.stepListStride(a, maxGroups: s.maxGroups)
                first.append(lin(iq, BufferSlice(qr)))
                second.append {
                    try self.headNormRope(enc, q: BufferSlice(qr), qOut: BufferSlice(qn), qInStride: d, qHeads: ix.numHeads, k: BufferSlice(qr),
                                          kOut: BufferSlice(qn), kHeads: 0, qNorm: iqn, kNorm: iqn, rows: n, headDim: d, eps: norm.eps,
                                          offset: norm.weightOffset, positions: positions, invFreq: invFreq, ropeDim: ropeDim, attnFactor: 1,
                                          interleaved: false, longFrom: nil)
                }
                for q in sequences {
                    let g = groups(q), rowScores = BufferSlice(s.scores!, offset: q.row * s.maxGroups * 4)
                    precondition(g <= s.maxGroups, "indexer scratch too small")
                    if g > budget {
                        scores.append {
                            try self.stepScores(enc, q: BufferSlice(qn, offset: q.row * ix.numHeads * d * 4), keys: BufferSlice(q.cache.indexKeys!),
                                                scores: rowScores, tokens: q.tokens, heads: ix.numHeads, dim: d, ratio: ratio, groups: g, start: q.start)
                        }
                    }
                    picks.append {
                        try self.selectStep(enc, scores: rowScores, lists: BufferSlice(s.selected!, offset: q.row * stride * 4), stride: stride,
                                            tokens: q.tokens, groups: g, budget: budget, start: q.start, ratio: ratio)
                    }
                }
            }
        }
        try stage(first); try stage(biases); try stage(second); try stage(third); try stage(scores); try stage(picks)

        // The gate with the merge, unless it is made later or a chunk's output projection takes it with its rows (`gateAndProject`).
        let gated = a.outputGate && w.gate == nil && !usesTensorLinear(w.o, rows: n)
        try attendStep(enc, q: BufferSlice(s.q), table: nil, sequences: sequences.map { QSASequence($0) },
                       reads: sequences.flatMap { [$0.cache.keys, $0.cache.values] }, rows: n,
                       positions: sequences.map { $0.start + $0.tokens }.max()!, listed: !choosing.isEmpty, out: BufferSlice(s.out), spec: a, scratch: s,
                       gate: gated ? BufferSlice(s.qg, offset: hd * 4) : nil, gateStride: 2 * hd, sinks: w.sinks?.buffer, splitCache: splits)
        return gated
    }

    /// `qsa_scores_step`: `groupScores` for generation steps.
    func stepScores(_ enc: MTLComputeCommandEncoder, q: BufferSlice, keys: BufferSlice, scores: BufferSlice, tokens t: Int, heads: Int,
                    dim d: Int, ratio: Int, groups: Int, start: Int) throws {
        enc.setComputePipelineState(try pipeline("qsa_scores_step"))
        bind(enc, q, 0); bind(enc, keys, 1); bind(enc, scores, 2)
        set(enc, ScoreParams(tokens: UInt32(t), heads: UInt32(heads), dim: UInt32(d), ratio: UInt32(ratio), groups: UInt32(groups),
                             startPos: UInt32(start), scale: 1 / Float(d).squareRoot()), index: 3)
        enc.launchThreadgroups(MTLSize(width: (groups + 31) / 32, height: (t * heads + 7) / 8, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// `qsa_select_step`: the groups each token sees, as lists `stride` UInt32s apart.
    func selectStep(_ enc: MTLComputeCommandEncoder, scores: BufferSlice, lists: BufferSlice, stride: Int, tokens t: Int, groups: Int,
                    budget: Int, start: Int, ratio: Int, simdgroups: Int? = nil) throws {
        let p = try hybridPipeline("qsa_select_step")
        enc.setComputePipelineState(p)
        bind(enc, scores, 0); bind(enc, lists, 1)
        set(enc, SelectParams(tokens: UInt32(t), groups: UInt32(groups), budgetGroups: UInt32(budget), startPos: UInt32(start), ratio: UInt32(ratio)), index: 2)
        set(enc, UInt32(stride), index: 3)
        let sgs = min(simdgroups ?? Self.selectSimdgroups(tokens: t, groups: groups), p.maxTotalThreadsPerThreadgroup / 32, 32)
        enc.launchThreadgroups(MTLSize(width: t, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32 * sgs, height: 1, depth: 1))
    }
}

extension Model {
    /// The attention layers of the general path.
    var attentionWeights: [(layer: Int, weights: AttentionWeights)] {
        layers.flatMap { l in l.mixers.compactMap { if case .attention(let w) = $0.mixer { (l.index, w) } else { nil } } }
    }
}

extension Ops.QSASequence {
    /// A sequence's rows over its cache, without picks of its own (attend_step's lists go by row).
    init(_ q: Ops.AttentionSequence) {
        self.init(keys: q.cache.keys.gpuAddress, values: q.cache.values.gpuAddress, selected: q.cache.keys.gpuAddress, row0: UInt32(q.row),
                  tokens: UInt32(q.tokens), startPos: UInt32(q.start), groups: 1, hasIndexer: 0, pad: 0)
    }
}
