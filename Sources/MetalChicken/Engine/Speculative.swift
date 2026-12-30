import Foundation
import Metal

/// Speculative decoding counts (`Session.lastSpeculativeStats`,
/// `Scheduler.speculativeStats`).
public struct SpeculativeStats: Sendable, Equatable {
    /// Verify steps run, the drafts they checked (one or more each) and
    /// those kept.
    public var cycles = 0, drafted = 0, accepted = 0
    public init() {}
}

extension Session {
    /// Draft vocabulary of `generateSpeculative` unless given: the first
    /// 65536 token ids.
    public static let defaultDraftVocabulary: Int? = 65536

    /// Greedy decoding with one drafted token per step (hyper-connection
    /// models): each step runs the main model on [next token, draft] and
    /// keeps the draft if it equals the model's own prediction, so it yields
    /// 1 or 2 tokens (the last token, if one is left, takes a plain step). The tokens are exactly those of `generateGreedy`: the
    /// two rows use the same per-row decode kernels as single-token steps,
    /// and a rejected draft is rolled back to the state after the first
    /// token (DeltaNet recurrent state written by the kernel, convolution
    /// histories rebuilt by copying rows; attention caches are positional).
    ///
    /// Drafts come from the model's MTP head (run in the same command buffer
    /// for both outcomes: its row 0 input is the model's first prediction
    /// either way), or from `draft` (given the tokens generated so far, it
    /// guesses the one after the last; tests use it on models without a
    /// head). One step at a time on the GPU: the CPU reads each step's result
    /// before committing the next, which it has encoded meanwhile, once for
    /// each outcome.
    ///
    /// The head drafts from the first `draftVocabulary` token ids only
    /// (default `defaultDraftVocabulary`; nil or 0: all). In a BPE vocabulary
    /// ids are merge ranks, common tokens first, so reading only those rows
    /// of the 1 GB lm_head costs few drafts. The tokens are the same either
    /// way. Qwen4 (2026-12-24, five generated texts): 64k ids accept 74.0%
    /// of drafts vs 76.2% (correct token in range 94.7%), with the head's
    /// read a quarter; French drops most (76 -> 68%).
    public func generateSpeculative(prompt: [Int], maxNewTokens: Int, stopAtEOS: Bool = true,
                                    stopTokens: Set<Int> = [], draft: (([Int]) -> Int)? = nil,
                                    draftVocabulary: Int? = Session.defaultDraftVocabulary,
                                    onToken: ((Int) -> Void)? = nil) throws -> [Int] {
        guard let r = hybrid else { throw ConfigError.unsupported("speculative decoding needs a hyper-connection model") }
        guard speculative else { throw ConfigError.unsupported("session made with speculative: false") }
        let useHead = draft == nil
        if useHead && (model.mtp == nil || r.mtp == nil) { throw ConfigError.unsupported("model without MTP head") }
        guard maxNewTokens > 0 else { return [] }
        precondition(!prompt.isEmpty, "empty prompt")
        // A verify step may write one position past the last token kept.
        guard position + prompt.count + maxNewTokens <= maxContext else {
            throw EngineError.contextFull(position + prompt.count + maxNewTokens, maxContext)
        }
        let v = model.arch.vocabSize, ops = model.ops
        let dv = min(draftVocabulary.flatMap { $0 > 0 ? $0 : nil } ?? v, v)
        let stops = stopTokens.union(stopAtEOS ? Set(model.arch.eosTokenIDs) : [])
        guard let results = model.context.device.makeBuffer(length: 8 * 4, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed("speculative results")
        }
        let res = BufferSlice(results), dummy = BufferSlice(results, offset: 7 * 4)
        func result(_ i: Int) -> Int { Int(results.contents().load(fromByteOffset: i * 4, as: Int32.self)) }
        func logitsRow(_ i: Int) -> BufferSlice { BufferSlice(logits, offset: i * v * 4) }
        var stats = SpeculativeStats()
        var drafts: [Int: DraftRecord] = [:]
        defer { lastSpeculativeDrafts = drafts }
        var out: [Int] = []
        var stopped = false
        func emit(_ t: Int) {
            out.append(t)
            onToken?(t)
            if stops.contains(t) { stopped = true }
        }

        // Prefill. With the head, each chunk also runs it over the chunk's
        // positions (next tokens known, but the last chunk's last one is the
        // model's first token, sampled on the GPU into the head's input).
        var start = 0
        while start < prompt.count {
            let n = min(maxChunk, prompt.count - start)
            let isLast = start + n == prompt.count
            model.readAhead(prompt, range: (start + n)..<min(start + n + maxChunk, prompt.count))
            let p0 = position
            writeInputs(slot: 0, tokens: Array(prompt[start..<(start + n)]), startPosition: p0)
            var extra: [Work] = []
            if isLast {
                extra.append(Work(label: "sample", bytes: 0) { enc in
                    try ops.argmaxSample(enc, logits: logitsRow(0), vocab: v,
                                         nextID: BufferSlice(self.ids, offset: self.idsSlot(1).offset + (n - 1) * 4),
                                         generated: res, outIndex: 0)
                })
            }
            if useHead {
                let next = Array(prompt[(start + 1)..<min(start + n + 1, prompt.count)])
                writeInputs(slot: 1, tokens: next, startPosition: p0)
                if isLast { writeInputs(slot: 1, tokens: nil, startPosition: p0, count: n) }
                extra += try buildMTPWork(tokens: n, hidden: BufferSlice(r.streams), slot: 1, start: p0,
                                          headRows: isLast ? 1 : 0, vocabulary: dv).work
                if isLast {
                    extra.append(Work(label: "sample draft", bytes: 0) { enc in
                        try ops.argmaxSample(enc, logits: logitsRow(0), vocab: dv, nextID: dummy, generated: res, outIndex: 1)
                    })
                }
            }
            try finish(try encodeStep(tokens: n, slot: 0, headRows: isLast ? 1 : 0, sample: nil, extra: extra,
                                  idsKnown: true))
            start += n
        }
        var next = result(0)                                  // first token: emitted, not yet in the cache
        emit(next)
        var guess = useHead ? result(1) : draft!(out)
        if useHead && recordDrafts { drafts[out.count] = DraftRecord(token: guess, logits: batch.logitsHash(row: 0, count: dv)) }

        // Verify steps: the cache holds everything before `next`.
        // A step is encoded while the one before it runs on the GPU: once
        // for each outcome of that one's draft, the wrong one dropped.
        struct Verify {
            let step: Batch.Prepared
            let from, to, mid: Int
            /// `stateFromOverride` once the step is committed.
            let override: Int?
        }
        /// Encodes the verify step number `k` at the session's position and state.
        func prepareVerify(_ k: Int) throws -> Verify {
            let from = stateFromOverride ?? stateIndex % r.slots, to = (stateIndex + 1) % r.slots
            let mid = r.midSlots[k % 2], p0 = position
            var extra = [Work(label: "sample", bytes: 0) { enc in
                for i in 0..<2 {
                    try ops.argmaxSample(enc, logits: logitsRow(i), vocab: v,
                                         nextID: BufferSlice(self.ids, offset: self.idsSlot(1).offset + i * 4),
                                         generated: res, outIndex: i)
                }
            }]
            if useHead {
                extra += try buildMTPWork(tokens: 2, hidden: BufferSlice(r.streams), slot: 1, start: p0, headRows: 2,
                                          vocabulary: dv).work
                extra.append(Work(label: "sample draft", bytes: 0) { enc in
                    for i in 0..<2 {
                        try ops.argmaxSample(enc, logits: logitsRow(i), vocab: dv, nextID: dummy, generated: res,
                                             outIndex: 2 + i)
                    }
                })
            }
            let before = stateFromOverride
            defer { stateFromOverride = before }
            let e = stepEntry(tokens: 2, headRows: 2, sample: nil, mid: mid)
            // A queue has 64 command buffers; a dropped step gives its own back
            // only once the references Metal autoreleased are gone.
            let step = try autoreleasepool {
                try batch.prepareStep([e], slot: 0, extra: extra, idsKnown: true)
            }
            return Verify(step: step, from: from, to: to, mid: mid, override: stateFromOverride)
        }
        var verifies = 0
        preparedAhead = 0
        var ready: Verify? = nil
        while out.count < maxNewTokens && !stopped {
            let p0 = position
            if out.count == maxNewTokens - 1 {
                // One token to go: a plain step (the head only fills its cache).
                writeInputs(slot: 0, tokens: [next], startPosition: p0)
                writeInputs(slot: 1, tokens: nil, startPosition: p0, count: 1)
                var extra = [Work(label: "sample", bytes: 0) { enc in
                    try ops.argmaxSample(enc, logits: logitsRow(0), vocab: v, nextID: self.idsSlot(1),
                                         generated: res, outIndex: 0)
                }]
                if useHead {
                    extra += try buildMTPWork(tokens: 1, hidden: BufferSlice(r.streams), slot: 1, start: p0, headRows: 0,
                                              vocabulary: dv).work
                }
                try finish(try encodeStep(tokens: 1, slot: 0, headRows: 1, sample: nil, extra: extra))
                emit(result(0))
                break
            }
            let verify = try ready ?? prepareVerify(verifies)
            if ready != nil { preparedAhead += 1 }
            ready = nil
            verifies += 1
            writeInputs(slot: 0, tokens: [next, guess], startPosition: p0)
            writeInputs(slot: 1, tokens: nil, startPosition: p0, count: 2)
            stateFromOverride = verify.override
            let running = batch.commit(verify.step)
            // The next step, if it is a verify step too (two tokens to go).
            var ifKept: Verify? = nil, ifRejected: Verify? = nil
            do {
                if out.count + 2 < maxNewTokens - 1 { ifKept = try prepareVerify(verifies) }
                if out.count + 1 < maxNewTokens - 1 {
                    let o = stateFromOverride
                    position -= 1; stateFromOverride = verify.mid
                    defer { position += 1; stateFromOverride = o }
                    ifRejected = try prepareVerify(verifies)
                }
            } catch {
                try finish(running)
                throw error
            }
            try finish(running)
            stats.cycles += 1
            stats.drafted += 1
            let g0 = result(0), g1 = result(1)
            emit(g0)
            var keepSecond = g0 == guess
            if keepSecond {
                stats.accepted += 1
                if out.count < maxNewTokens && !stopped { emit(g1) } else { keepSecond = false }
            }
            if keepSecond {
                // The cache holds next and the draft (= g0); g1 comes next.
                next = g1
                ready = ifKept
                guess = useHead ? result(3) : draft!(out)
                if useHead && recordDrafts { drafts[out.count] = DraftRecord(token: guess, logits: batch.logitsHash(row: 1, count: dv)) }
            } else {
                // Keep only `next`: roll the draft's position back.
                rollBack(from: verify.from, to: verify.to, mid: verify.mid)
                ready = ifRejected
                next = g0
                guess = useHead ? result(2) : draft!(out)
                if useHead && recordDrafts { drafts[out.count] = DraftRecord(token: guess, logits: batch.logitsHash(row: 0, count: dv)) }
            }
        }
        lastSpeculativeStats = stats
        stepCount += 1
        return out
    }

    /// Undoes all but the first `k` tokens of the step of `n` tokens that read
    /// state slot `from` and wrote `to`: the state after token k goes to `mid`
    /// (the DeltaNet and Mamba2 kernels wrote the recurrent part there; convolution
    /// histories are the last R >= n inputs, so mid = from[k...] + the step's
    /// first k inputs, to[R - n ..< R - n + k]) and the next step reads it.
    /// The step must have finished.
    /// `redo`: `mid` is written by `Batch.redo` instead.
    func rollBack(from: Int, to: Int, mid: Int?, tokens n: Int = 2, keep k: Int = 1, redo: Bool = false) {
        precondition(k >= 1 && k < n, "a rollback keeps some of the step's tokens")
        // Caches are positional: without recurrent state that is all.
        guard let r = hybrid, model.keepsRecurrentState else { position -= n - k; return }
        let mid = mid!
        defer {
            position -= n - k
            stateFromOverride = mid
        }
        guard !redo else { return }
        batch.settle()
        func shift(_ f: MTLBuffer, _ t: MTLBuffer, _ m: MTLBuffer, rows: Int) {
            let row = f.length / rows
            precondition(rows >= n && row * rows == f.length, "convolution history layout")
            let fp = f.contents(), tp = t.contents(), mp = m.contents()
            mp.copyMemory(from: fp + k * row, byteCount: (rows - k) * row)
            (mp + (rows - k) * row).copyMemory(from: tp + (rows - n) * row, byteCount: k * row)
        }
        for (index, s) in r.deltaStates {
            for b in model.layers.first(where: { $0.index == index })?.mixers ?? [] {
                switch b.mixer {
                case .gatedDeltaNet(let w): shift(s.conv[from], s.conv[to], s.conv[mid], rows: w.spec.convKernel - 1)
                case .deltaProduct(let w): shift(s.conv[from], s.conv[to], s.conv[mid], rows: w.spec.convKernel - 1)
                case .mamba2(let w): shift(s.conv[from], s.conv[to], s.conv[mid], rows: w.spec.convKernel - 1)
                default: continue
                }
            }
        }
        if let g = model.ngram, !r.ngramConv.isEmpty {
            shift(r.ngramConv[from], r.ngramConv[to], r.ngramConv[mid], rows: (g.spec.convKernel - 1) * g.spec.convDilation)
        }
    }
}

extension Model {
    /// Whether sessions hold state other than caches by position, which a
    /// rejected draft must not leave changed.
    var keepsRecurrentState: Bool {
        ngram != nil || layers.contains { $0.mixers.contains {
            switch $0.mixer {
            case .gatedDeltaNet, .deltaProduct, .mamba2: true
            default: false
            }
        } }
    }

    /// Tokens a verify step may have, the last one and its drafts (at most 7
    /// from a head, `performance.mostCopiedDrafts` copied ones).
    var maxVerifyTokens: Int { 1 + max(7, context.tuning.performance.mostCopiedDrafts) }

    /// Tokens of a verify step whose states inside the kernels keep (longer
    /// ones: `Batch.redo`): 2 or 3 where every convolution history holds that
    /// many inputs (`Session.rollBack`) and the layers can keep the states.
    /// Without recurrent state any number.
    var midTokens: Int {
        guard keepsRecurrentState else { return .max }
        var most = 3
        for l in layers { for b in l.mixers {
            switch b.mixer {
            case .gatedDeltaNet(let w): most = min(most, w.spec.convKernel - 1)
            case .mamba2: most = min(most, 2)
            case .deltaProduct(let w): most = min(most, w.spec.convKernel - 1)
            default: break
            }
        } }
        if let g = ngram { most = min(most, (g.spec.convKernel - 1) * g.spec.convDilation) }
        return most
    }
}
