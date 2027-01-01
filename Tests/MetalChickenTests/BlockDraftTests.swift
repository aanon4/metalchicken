import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Block drafts (`BlockDraft`) against the PyTorch reference
/// (tools/reference/dflash2_model.py; fixtures by dflash2_fixtures.py): four tiny random
/// drafts for two test models, with and without convolutions and selector, blocks that see
/// themselves whole or not, a window shorter than the text.
@Suite struct BlockDraftTests {
    static let names = ["qwen4", "qwen4-mean", "llama", "llama-plain", "qwen4-wide", "llama-wide", "llama-first-wide"]
    static func directory(_ name: String) -> URL { TestPaths.fixtures.appendingPathComponent("drafts/\(name)") }

    struct Reference: Decodable {
        struct Draft: Decodable { let anchor: Int; let tokens: [Int]; let sure: [Double] }
        let model: String
        let drafts: [Draft]
    }

    struct Setup {
        let ctx: MetalContext, model: Model, draft: BlockDraft, reference: Reference, tensors: SafeTensorsFile, text: [Int]
        init(_ name: String, tuning: KernelTuning? = nil) throws {
            let dir = BlockDraftTests.directory(name), ref = TestPaths.reference("\(name)-draft")
            ctx = try tuning.map { try MetalContext(tuning: $0) } ?? MetalContext.accurate()
            reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: ref.appendingPathComponent("draft.json")))
            model = try Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(reference.model)"), context: ctx)
            draft = try BlockDraft(directory: dir, for: model.arch, context: ctx)
            let f = try SafeTensorsFile(url: ref.appendingPathComponent("draft.safetensors"))
            tensors = f
            text = try f.bytes("input_ids").withMemoryRebound(to: Int64.self) { $0.map(Int.init) }
        }
        func floats(_ n: String) throws -> [Float] { try tensors.bytes(n).withMemoryRebound(to: Float.self) { Array($0) } }

        /// Writes rows `range` of the recorded rows into the scratch from `row` on.
        func put(_ range: Range<Int>, _ s: BlockDraftScratch, at row: Int) throws {
            let w = draft.spec.reads.count * draft.spec.hidden, all = try floats("read")
            all.withUnsafeBufferPointer { p in
                (s.read.contents() + row * w * 4).copyMemory(from: p.baseAddress! + range.lowerBound * w, byteCount: range.count * w * 4)
            }
        }

        /// The recorded rows ..< end into `cache`, in steps of `chunk`.
        func fill(_ cache: BlockDraftCache, to end: Int, chunk: Int, scratch s: BlockDraftScratch, from: Int = 0) throws {
            var at = from
            while at < end {
                let n = min(chunk, end - at)
                try put(at..<(at + n), s, at: 0)
                cache.makeRoom(at: at, to: at + n + draft.spec.blockSize)
                let pos = try ctx.int32Buffer((at..<(at + n)).map(Int32.init))
                try ctx.run { enc in
                    try model.ops.draftContext(enc, draft, sessions: [.init(row: 0, tokens: n, start: at, cache: cache)], rows: n,
                                               positions: BufferSlice(pos), scratch: s)
                }
                at += n
            }
        }

        func pass(_ caches: [(BlockDraftCache, anchor: Int)], scratch s: BlockDraftScratch, vocabulary: Int? = nil) throws -> BlockDraftScratch.Pass {
            let b = draft.spec.blockSize
            let p = try s.pass(ctx, draft: draft, blocks: caches.count, positions: caches[0].0.bufferRows, vocabulary: vocabulary ?? model.arch.vocabSize)
            let ids = p.ids.contents().assumingMemoryBound(to: Int32.self), pos = p.positions.contents().assumingMemoryBound(to: Int32.self)
            for (i, c) in caches.enumerated() {
                for j in 0..<b {
                    ids[i * b + j] = Int32(j == 0 ? text[c.anchor] : draft.spec.maskToken)
                    pos[i * b + j] = Int32(c.anchor + j)
                }
            }
            let blocks = caches.enumerated().map { i, c in Ops.DraftTokens(row: i * b, tokens: b, start: c.anchor, cache: c.0) }
            model.ops.draftTables(draft, blocks: blocks, rows: caches.map { $0.anchor - $0.0.base }, scratch: p)
            try ctx.run { enc in try model.ops.draftBlocks(enc, draft, model: model, blocks: blocks, scratch: p) }
            return p
        }

        /// Compares block `i` of a pass with the reference draft at `anchor`: the largest errors of
        /// its rows and confidences, and whether the guesses are the same.
        func compare(_ p: BlockDraftScratch.Pass, block i: Int, anchor: Int) throws -> (rows: Float, sure: Double, same: Bool) {
            let want = reference.drafts[anchor - 1], h = draft.spec.hidden, b = draft.spec.blockSize
            try #require(want.anchor == anchor)
            let got = p.hidden.floats(count: (b - 1) * h, offset: (i * b + 1) * h * 4)
            let g = draft.select(p, block: i, anchor: text[anchor], position: anchor, sampling: nil, limit: b - 1)
            return (zip(got, try floats("hidden.\(anchor)")).map { abs($0 - $1) }.max()!, zip(g, want.sure).map { abs($0.confidence - $1) }.max()!,
                    g.map(\.token) == want.tokens)
        }
    }

    /// Rounding errors only, and every guess the same.
    @Test(arguments: names) func matchesReference(name: String) throws {
        let s = try Setup(name)
        func newCache() throws -> BlockDraftCache {
            try BlockDraftCache(context: s.ctx, spec: s.draft.spec, maxRows: 64, maxContext: 256)
        }
        let scratch = try BlockDraftScratch(context: s.ctx, draft: s.draft, maxRows: 64)
        var worst: (rows: Float, sure: Double) = (0, 0), other = 0
        func check(_ p: BlockDraftScratch.Pass, block: Int, anchor: Int) throws {
            let r = try s.compare(p, block: block, anchor: anchor)
            worst = (max(worst.rows, r.rows), max(worst.sure, r.sure))
            other += r.same ? 0 : 1
        }
        // One conversation read token by token.
        let cache = try newCache()
        for a in 1..<s.text.count {
            try s.fill(cache, to: a, chunk: 1, scratch: scratch, from: a - 1)
            try check(try s.pass([(cache, a)], scratch: scratch), block: 0, anchor: a)
        }
        // Several conversations in one pass, each read in larger pieces.
        let anchors = [s.text.count - 1, 1, s.text.count / 2, 7]
        let caches = try anchors.enumerated().map { i, a in
            let c = try newCache()
            try s.fill(c, to: a, chunk: [40, 9, 24, 3][i], scratch: scratch)
            return (c, anchor: a)
        }
        let p = try s.pass(caches, scratch: scratch)
        for (i, a) in anchors.enumerated() { try check(p, block: i, anchor: a) }
        print("BLOCK DRAFT \(name) \(worst) \(other)")
        #expect(worst.rows < 1e-4 && worst.sure < 1e-4 && other == 0)
        if hasNeuralAccelerators {
            #expect(s.model.ops.pipelineNames.contains { $0.hasPrefix("qsa_attend_step_all") } == name.hasSuffix("-wide"))
        }
    }

    /// The main model beside its draft.
    static func paired(_ name: String, _ ctx: MetalContext) throws -> Model {
        let r = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: TestPaths.reference("\(name)-draft").appendingPathComponent("draft.json")))
        return try Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(r.model)"), context: ctx, draft: directory(name))
    }

    /// The rows a step copies out of the main model are transformers', whatever the chunks, and
    /// the guesses after them the reference's.
    @Test(arguments: names, [1, 7, 64]) func stepsFeedTheDraft(name: String, chunk: Int) throws {
        let s = try Setup(name), m = try Self.paired(name, s.ctx), spec = s.draft.spec
        #expect(m.mtp == nil)
        let batch = try m.makeBatch(maxRows: 64, maxContext: 256, maxWindow: 1)
        try batch.useBlockDraft()
        let session = try m.makeSession(maxContext: 256, maxWindow: 1, batch: batch)
        let want = try s.floats("read"), width = spec.reads.count * spec.hidden
        var at = 0, worst: Float = 0, other = 0, asked = 0
        while at < s.text.count - 1 {
            let n = min(chunk, s.text.count - 1 - at)
            session.blockDraft!.makeRoom(at: at, to: at + n + spec.blockSize)
            _ = try session.forward(Array(s.text[at..<(at + n)]))
            let got = batch.blockDraft!.read.floats(count: n * width)
            for (i, g) in got.enumerated() { worst = max(worst, abs(g - want[at * width + i])) }
            at += n
            let g = try batch.guessBlocks([.init(session: session, anchor: s.text[at], sampling: nil, limit: spec.guesses)], vocabulary: m.arch.vocabSize)
            other += g[0].map(\.token) == s.reference.drafts[at - 1].tokens ? 0 : 1
            asked += 1
        }
        print("DRAFT ROWS \(name) \(chunk) \(worst) \(other) of \(asked)")
        #expect(worst < 2e-4)
        #expect(other <= 1 + asked / 10)
    }

    /// Many conversations in one pass, as the M5 Max runs them, each with the bits it has alone.
    @Test(arguments: names, [2, 1]) func sharedPassKeepsTheBits(name: String, halves: Int) throws {
        var t = try MetalContext.accurate().tuning
        if halves == 1 {
            guard try MetalContext().info.supports("apple10") else { return }
            t = try DecodeLinearTests.context(halves: 1).tuning
        }
        t.numerics.tensorLinearMinWork = 1024
        t.numerics.tensorLinearMinWorkWide = 1024
        t.numerics.matmulMinRows = 9
        let ctx = try MetalContext(tuning: t), m = try Self.paired(name, ctx), text = try Setup(name).text, spec = m.blockDraft!.spec
        m.ops.decodeRowsFrom.outputs = 0
        let batch = try m.makeBatch(maxRows: 64, maxContext: 64, maxWindow: 1)
        try batch.useBlockDraft()
        let all = try (0..<16).map { i in
            let s = try m.makeSession(maxContext: 64, requestID: i, maxWindow: 1, batch: batch)
            _ = try s.forward((0..<(5 + i)).map { text[(i + $0) % text.count] })
            return Batch.BlockRequest(session: s, anchor: text[(2 * i + 5) % text.count], sampling: SchedulerTests.sampling(i, true), limit: spec.guesses)
        }
        let alone = try all.map { try batch.guessBlocks([$0], vocabulary: m.arch.vocabSize)[0] }
        #expect(Set(alone.map { $0.map(\.token) }).count > 4)
        for n in [2, 4, 5, 9, 16] {
            #expect(try batch.guessBlocks(Array(all.prefix(n)), vocabulary: m.arch.vocabSize) == Array(alone.prefix(n)), "\(name) \(n)")
        }
    }

    /// With one product per activation and rows prepared for the decode linears: what the draft keeps of a step that checks many
    /// guesses is what it keeps of its tokens one at a time, so it guesses the same.
    @Test(arguments: names) func contextOfChecksKeepsTheBits(name: String) throws {
        guard try MetalContext().info.supports("apple10") else { return }
        let ctx = try DecodeLinearTests.context(halves: 1), m = try Self.paired(name, ctx), text = try Setup(name).text, spec = m.blockDraft!.spec
        m.ops.decodeRowsFrom.outputs = 0
        let batch = try m.makeBatch(maxRows: 64, maxContext: 64, maxWindow: 1)
        try batch.useBlockDraft()
        if m.keepsRecurrentState { try batch.keepInputs() }
        func guesses(_ n: Int, atOnce: Bool) throws -> [[BlockDraft.Guess]] {
            let s = try m.makeSession(maxContext: 64, requestID: n, maxWindow: 1, batch: batch), t = (0..<(5 + n)).map { text[(n + $0) % text.count] }
            for x in t[..<(atOnce ? 5 : 5 + n)] { _ = try s.forward([x]) }
            if atOnce {
                try batch.ensureLogitRows(n)
                s.writeInputs(slot: 0, row: 0, tokens: Array(t[5...]), startPosition: 5)
                try batch.finish(batch.encodeStep([s.stepEntry(tokens: n, headRows: n, sample: nil, rollback: true)], slot: 0))
            }
            #expect(s.position == 5 + n)
            return try batch.guessBlocks([.init(session: s, anchor: text[5], sampling: nil, limit: spec.guesses)], vocabulary: m.arch.vocabSize)
        }
        for n in [7, 9, 16, 32] { #expect(try guesses(n, atOnce: true) == guesses(n, atOnce: false), "\(name) \(n)") }
        #expect(m.ops.pipelineNames.contains("linear_decode_rows"))
    }

    // MARK: Choosing

    @Test func bestAsSorted() {
        let size = Ops.draftMaximaBlock
        for (n, v) in [40, size, 3 * size + 5, 9000, 20 * size].enumerated() {
            var l = SamplingTests.logits(v, seed: UInt64(n))
            for i in stride(from: 0, to: v, by: 3) { l[i] = (l[i] * 4).rounded() / 4 }       // ties, within blocks and across
            let maxima = stride(from: 0, to: v, by: size).map { b in l[b..<min(b + size, v)].filter { !$0.isNaN }.max()! }
            let sorted = l.indices.filter { !l[$0].isNaN }.sorted { l[$0] > l[$1] || (l[$0] == l[$1] && $0 < $1) }
            for k in [1, 2, 16, 33] {
                let got = BlockDraft.best(k, logits: l, maxima: maxima, vocabulary: v)
                #expect(got.map(\.id) == Array(sorted.prefix(k)) && got.allSatisfy { l[$0.id] == $0.logit }, "\(v) \(k)")
            }
        }
    }

    @Test func maximaOfEveryBlock() throws {
        let ctx = try MetalContext.accurate(), v = 300, size = Ops.draftMaximaBlock, blocks = 3
        // Row r's largest value of a block is at its first, last or a middle id.
        var l: [Float] = [], want: [Float] = []
        for r in 0..<6 {
            var row = SamplingTests.logits(v, seed: UInt64(r))      // (within 50)
            for b in 0..<blocks {
                let ids: [Int] = [b * size, min((b + 1) * size, v) - 1, b * size + 17], top = Float(100 + 10 * r + b)
                row[ids[(r + b) % 3]] = top
                want.append(top)
            }
            l += row
        }
        want.append(-7)
        let out = try ctx.floatBuffer([Float](repeating: -7, count: 6 * blocks + 1))
        let logits = try ctx.floatBuffer(l)
        try ctx.run { try Ops(context: ctx).draftMaxima($0, logits: BufferSlice(logits), out: BufferSlice(out), rows: 6, vocabulary: v) }
        #expect(out.floats(count: 6 * blocks + 1) == want)
    }

    /// Guesses for a sampled request are drawn as the main model will: with its logits they are its tokens.
    @Test func choosesAsTheSampler() throws {
        let v = 1000, l = SamplingTests.logits(v, seed: 11), ids = l.indices.filter { !l[$0].isNaN }
        var draws: [(row: Int, params: SamplingParams, position: Int)] = []
        for p in SamplingTests.settings { for at in 0..<60 { draws.append((0, p, at * 31 + 2)) } }
        let got = try SamplingTests.gpu([l], draws)
        var close = 0
        for (d, t) in zip(draws, got) {
            let mine = ids[BlockDraft.choose(ids.map { Double(l[$0]) }, ids: ids, d.params, position: d.position)]
            if mine != t { close += 1 }                         // equal scores at a cut-off, or a draw nearly tied
        }
        #expect(close <= 4, "\(close) of \(draws.count)")
        #expect(ids[BlockDraft.choose(ids.map { Double(l[$0]) }, ids: ids, nil, position: 0)] == ids.max { l[$0] < l[$1] || (l[$0] == l[$1] && $0 > $1) })
    }

    /// A guess is drawn at its own position, as the token it stands for will be.
    @Test func drawsAtItsPosition() throws {
        let s = try Setup("llama-plain"), scratch = try BlockDraftScratch(context: s.ctx, draft: s.draft, maxRows: 64), v = s.model.arch.vocabSize
        let cache = try BlockDraftCache(context: s.ctx, spec: s.draft.spec, maxRows: 64, maxContext: 64)
        try s.fill(cache, to: 9, chunk: 9, scratch: scratch)
        let p = try s.pass([(cache, 9)], scratch: scratch), n = s.draft.spec.guesses
        for seed in 0..<20 {
            let how = SamplingParams(temperature: 1.5, topK: 9, topP: 0.95, seed: UInt64(seed))
            let got = s.draft.select(p, block: 0, anchor: s.text[9], position: 9, sampling: how, limit: n).map(\.token)
            #expect(got == (1...n).map { j in
                let l = p.logits.floats(count: v, offset: j * v * 4)
                return SamplingTests.draw(l, SamplingTests.kept(l, how), how, position: 9 + j).token
            })
        }
    }

    // MARK: Rows of the main model

    /// The draft `name` with its config changed, for `model`.
    static func changed(_ name: String, _ from: String, _ to: String, model: URL, _ ctx: MetalContext) throws -> Model {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("blockdraft-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: directory(name), to: dir)
        let config = dir.appendingPathComponent("config.json"), text = try String(contentsOf: config, encoding: .utf8)
        let new = text.replacingOccurrences(of: from, with: to, options: .regularExpression)
        #expect(new != text)
        try new.write(to: config, atomically: true, encoding: .utf8)
        return try Model(directory: model, context: ctx, draft: dir)
    }

    /// The rows of `tokens` as the draft gets them, read in one step.
    static func rows(_ m: Model, _ tokens: [Int], _ logits: Session.LogitsMode) throws -> (rows: [Float], logits: [Float]) {
        let batch = try m.makeBatch(maxRows: 64, maxContext: 128, maxWindow: 1), spec = m.blockDraft!.spec
        try batch.useBlockDraft()
        let s = try m.makeSession(maxContext: 128, maxWindow: 1, batch: batch), l = try s.forward(tokens, logits: logits)
        return (batch.blockDraft!.read.floats(count: tokens.count * spec.reads.count * spec.hidden), l)
    }

    /// A draft that reads the last layer's output gets every row of it, also where only the last row's logits are asked for.
    @Test(arguments: ["llama", "qwen4-mean"]) func readsTheLastLayer(name: String) throws {
        let s = try Setup(name), last = s.model.layers.count - 1, first = s.draft.spec.reads[0].layer - 1
        let m = try Self.changed(name, #""target_layer_ids": \[[^\]]*\]"#, "\"target_layer_ids\": [\(first), \(last)]",
                                 model: s.model.weights.store.directory, s.ctx)
        #expect(m.blockDraft!.spec.reads.last == .init(source: .residual, layer: last + 1))
        let n = min(40, s.text.count), all = try Self.rows(m, Array(s.text[..<n]), .all)
        #expect(try Self.rows(m, Array(s.text[..<n]), .last).rows == all.rows)
        guard name == "llama" else { return }
        // The last norm and the head make the logits of them.
        let h = m.arch.hiddenSize, v = m.arch.vocabSize
        let x = try s.ctx.floatBuffer((0..<n).flatMap { all.rows[(2 * $0 + 1) * h..<(2 * $0 + 2) * h] }), out = try s.ctx.floatBuffer([Float](repeating: 0, count: n * v))
        try s.ctx.run { enc in
            try m.ops.rmsNorm(enc, x: BufferSlice(x), weight: m.finalNorm, out: BufferSlice(x), rows: n, eps: m.arch.norm.eps)
            try m.ops.linear(enc, x: BufferSlice(x), weight: m.head, out: BufferSlice(out), rows: n)
        }
        #expect(zip(out.floats(count: n * v), all.logits).allSatisfy { abs($0 - $1) < 1e-4 })
    }

    /// What was saved beside one draft model is not found beside another, or none.
    @Test func savedStatesNameTheDraft() throws {
        let ctx = try MetalContext.accurate(), plain = try Setup("llama").model
        let ids = try [Self.paired("llama", ctx), Self.paired("llama-plain", ctx), plain].map { m in
            let s = try Self.scheduler(m, SchedulerTests.Log(), sessions: 1, cache: .init(memoryBytes: 1 << 20, directory: nil, diskBytes: 0, minTokens: 1))
            return try #require(s.runner.prefixCache).identity
        }
        #expect(Set(ids).count == 3)
    }

    // MARK: Served

    static let context = 420, chunk = 20

    /// A draft's guesses along `tokens` (from the token at `from` on), its rows read one token at a time.
    static func guesses(_ m: Model, _ tokens: [Int], from: Int, sampling: SamplingParams? = nil) throws -> [Int: [Int]] {
        let batch = try m.makeBatch(maxRows: 64, maxContext: context, maxWindow: 1)
        try batch.useBlockDraft()
        let s = try m.makeSession(maxContext: context, maxWindow: 1, batch: batch), spec = m.blockDraft!.spec
        var out: [Int: [Int]] = [:]
        for at in 0..<(tokens.count - 1) {
            s.blockDraft!.makeRoom(at: at, to: at + 1 + spec.blockSize)
            _ = try s.forward([tokens[at]])
            guard at + 1 >= from else { continue }
            out[at + 1] = try batch.guessBlocks([.init(session: s, anchor: tokens[at + 1], sampling: sampling, limit: spec.guesses)],
                                                vocabulary: m.arch.vocabSize)[0].map(\.token)
        }
        return out
    }

    /// How many of the guesses a scheduler logged for `request` differ in their first token from `guesses`' (rounding: few).
    static func different(_ s: Scheduler, _ id: Int, _ prompt: [Int], _ out: [Int], _ m: Model, sampling: SamplingParams? = nil) throws -> (Int, of: Int) {
        let want = try guesses(m, prompt + out, from: prompt.count, sampling: sampling), got = s.draftLog[id] ?? [:]
        let both = got.compactMap { n, d in want[prompt.count + n - 1].map { ($0, [d.token] + s.moreDraftsLog[id]![n]!.map(\.token)) } }
        return (both.count { !$0.0.starts(with: $0.1) }, both.count)
    }

    static func scheduler(_ m: Model, _ log: SchedulerTests.Log, sessions: Int, costs: [Double]? = [], cache: PrefixCache.Config? = nil) throws -> Scheduler {
        let s = try Scheduler(model: m, config: .init(maxContext: context, chunkTokens: chunk, stepTokens: 90, maxSessions: sessions, speculativeMaxDecoding: 9,
                                                      draftVocabulary: 0, prefixCache: cache,
                                                      preemption: .init(timeSlice: nil, store: .init(memoryBytes: 1 << 30, directory: nil)),
                                                      decodeStepCosts: costs), onEvent: { log.record($0) }).scrubbing()
        s.recordDrafts = true
        return s
    }

    /// Requests of all kinds in shared steps get the tokens they have without a draft model, also where some or
    /// all drafts are right, their caches move, and steps are encoded ahead; the
    /// drafts are those of the conversation alone.
    @Test(arguments: names, [0, 4]) func servedTokensAreSolo(name: String, ahead: Int) throws {
        let ctx = try MetalContext.accurate(), m = try Self.paired(name, ctx), plain = try Setup(name).model
        m.blockDraft!.spareRows = 0
        let ids = try ReferenceFixture(plain.weights.store.directory.lastPathComponent).inputIDs, v = m.arch.vocabSize
        let lengths = [45, 7, 130, 12], new = [60, 230, 40, 90]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let truth = try prompts.indices.map { i in
            try plain.makeSession(maxContext: Self.context, maxChunk: Self.chunk)
                .generate(prompt: prompts[i], maxNewTokens: new[i], sampling: SchedulerTests.sampling(i, true), stopAtEOS: false)
        }
        for right in [0, 3, 99, -1] {          // so many drafts are right (-1: as they come)
            let log = SchedulerTests.Log(), s = try Self.scheduler(m, log, sessions: 3)
            #expect(s.speculative && !s.copiesDrafts)
            s.runner.stepsAhead = ahead
            s.runner.encodesAheadAlways = true
            var asked = 0
            if right >= 0 {
                s.draftOverride = { id, out in
                    asked = out.count == (log.tokens[id]?.count ?? 0) ? 0 : asked + 1
                    let t = out.count < truth[id].count ? truth[id][out.count] : 0
                    return asked < right ? t : (t + 1) % v
                }
            }
            for i in prompts.indices {
                _ = try s.submit(prompt: prompts[i], maxNewTokens: new[i], sampling: SchedulerTests.sampling(i, true), stopAtEOS: false)
                if i % 2 == 1 { _ = try s.step() }
            }
            try s.runUntilIdle()
            var wrong = 0, of = 0
            for i in prompts.indices {
                #expect(log.tokens[i] == truth[i], "\(name) \(right) request \(i)")
                let d = try Self.different(s, i, prompts[i], truth[i], m, sampling: SchedulerTests.sampling(i, true))
                (wrong, of) = (wrong + d.0, of + d.of)
            }
            print("SERVED DRAFTS \(name) \(right): \(wrong) of \(of) differ, \(s.speculativeStats)")
            #expect(of > 40 && wrong * 6 < of, "\(name) \(right): \(wrong) of \(of)")
            #expect(s.verifyLog.contains { $0.drafts == m.blockDraft!.spec.guesses })
            if ahead > 0 { #expect(s.runner.aheadStats.hits > 0) }
        }
    }

    /// Where the GPU starts blocks behind a step: the tables are those written for the place the CPU finds, for checks with
    /// any number of right guesses and for prompt chunks that look like one, also in caches that have moved.
    @Test(arguments: names) func followsAStep(name: String) throws {
        let m = try Self.paired(name, MetalContext.accurate()), d = m.blockDraft!, b = d.spec.blockSize, mask = Int32(d.spec.maskToken)
        d.spareRows = 0
        let batch = try m.makeBatch(maxRows: 64, maxContext: Self.context, maxWindow: 1)
        try batch.useBlockDraft()
        // Tokens, checked or not, right ones, position.
        let steps = [(8, true, 7, 0), (8, true, 0, 390), (5, true, 3, 64), (1, false, 0, 400), (6, false, 2, 391), (6, false, 6, 11), (2, true, 1, 128)]
        let sessions = try steps.map { _ in try m.makeSession(maxContext: Self.context, maxWindow: 1, batch: batch) }
        let p = try batch.blockDraft!.pass(m.context, draft: d, blocks: steps.count, positions: sessions[0].blockDraft!.bufferRows, vocabulary: m.arch.vocabSize)
        let checked = batch.ids.contents().assumingMemoryBound(to: Int32.self), follow = p.follow.contents().assumingMemoryBound(to: Ops.DraftFollow.self)
        var row = 3, blocks: [Ops.DraftTokens] = [], rows: [Int] = [], ids: [Int32] = [], positions: [Int32] = [], moved = 0
        for (i, (n, verify, right, start)) in steps.enumerated() {
            let cache = sessions[i].blockDraft!, sampled = sessions[i].generated.contents().assumingMemoryBound(to: Int32.self) + 2
            if !cache.holds(start + n + b) { cache.reset(from: cache.firstKept(start)) }      // as a restored one
            moved += cache.base > 0 ? 1 : 0
            for j in 0..<n {
                sampled[j] = Int32(100 * i + j)
                checked[row + j] = j == 0 ? 7 : sampled[j - 1] + (j <= right ? 0 : 50)
            }
            follow[i] = .init(generated: sessions[i].generated.gpuAddress + 8, row: UInt32(row), tokens: UInt32(n), start: UInt32(start),
                              base: UInt32(cache.base), verify: verify ? 1 : 0)
            let at = start + (verify ? right + 1 : n)
            blocks.append(.init(row: i * b, tokens: b, start: start + n, cache: cache))
            rows.append(at - cache.base)
            ids += [sampled[verify ? right : 0]] + Array(repeating: mask, count: b - 1)
            positions += (0..<b).map { Int32(at + $0) }
            row += n
        }
        #expect(moved > 1 || d.spec.window >= Self.context)
        func bytes(_ x: MTLBuffer) -> Data { Data(bytes: x.contents(), count: x.length) }
        for x in [p.sequences, p.targets] { memset(x.contents(), 0, x.length) }
        m.ops.draftTables(d, blocks: blocks, rows: rows, scratch: p)
        let want = (bytes(p.sequences), bytes(p.targets))
        m.ops.draftTables(d, blocks: blocks, rows: steps.map { _ in 0 }, scratch: p)
        #expect(bytes(p.sequences) != want.0 && bytes(p.targets) != want.1)
        try m.context.run { enc in try m.ops.draftFollow(enc, d, sessions: sessions, checked: BufferSlice(batch.ids), scratch: p) }
        #expect(bytes(p.sequences) == want.0 && bytes(p.targets) == want.1)
        #expect(Array(UnsafeBufferPointer(start: p.ids.contents().assumingMemoryBound(to: Int32.self), count: ids.count)) == ids)
        #expect(Array(UnsafeBufferPointer(start: p.positions.contents().assumingMemoryBound(to: Int32.self), count: ids.count)) == positions)
    }

    /// The pass sent behind a step before its results are known starts where the CPU would have it start: the same
    /// tokens and guesses, to the bit, whichever drafts were right, and with steps sent in pieces.
    @Test(arguments: names) func earlyGuessesAreTheSame(name: String) throws {
        let m = try Self.paired(name, MetalContext.accurate()), v = m.arch.vocabSize
        m.blockDraft!.spareRows = 0
        let ids = try ReferenceFixture(m.weights.store.directory.lastPathComponent).inputIDs
        let lengths = [45, 7, 130, 12], new = [60, 330, 40, 90], prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        func run(early: Bool, pieces: Int, ahead: Int = 0, truth: [Int: [Int]]?) throws -> StepsAheadTests.Outcome {
            let log = SchedulerTests.Log(), s = try Self.scheduler(m, log, sessions: 3)
            (s.runner.draftsEarly, s.runner.batch.startLayers, s.runner.stepsAhead) = (early, pieces, ahead)
            s.runner.encodesAheadAlways = true
            // Of the guesses after token n, the first n % 9 are right.
            var asked = 0, from = -1
            if let truth {
                s.draftOverride = { id, out in
                    let n = log.tokens[id]?.count ?? 0
                    if n != from || out.count == n { (asked, from) = (0, n) } else { asked += 1 }
                    let t = out.count < truth[id]!.count ? truth[id]![out.count] : 0
                    return asked < n % 9 ? t : (t + 1) % v
                }
            }
            for i in prompts.indices {
                _ = try s.submit(prompt: prompts[i], maxNewTokens: new[i], sampling: SchedulerTests.sampling(i, true), stopAtEOS: false)
                if i % 2 == 1 { _ = try s.step() }
            }
            try s.runUntilIdle()
            let kept = Set(s.verifyLog.map(\.kept))
            if truth != nil { #expect(kept.isSuperset(of: 0...m.blockDraft!.spec.guesses), "\(name): \(kept)") }
            return .init(tokens: log.tokens, drafts: s.draftLog, more: s.moreDraftsLog)
        }
        let truth = try run(early: false, pieces: 0, truth: nil).tokens
        let late = try run(early: false, pieces: 0, truth: truth)
        #expect(late.tokens == truth && late.more.values.contains { $0.count > 20 })
        for (early, pieces, ahead) in [(true, 0, 0), (true, 1, 0), (true, 2, 4), (false, 1, 0)] {
            #expect(try run(early: early, pieces: pieces, ahead: ahead, truth: truth) == late, "\(name) \(early) \(pieces) \(ahead)")
        }
    }

    /// Back to where a reply starts, when the saved conversation goes on for longer than a draft's cache holds.
    @Test(arguments: names) func backToTheStartOfALongReply(name: String) throws {
        let m = try Self.paired(name, MetalContext.accurate())
        m.blockDraft!.spareRows = 0
        let ids = try ReferenceFixture(m.weights.store.directory.lastPathComponent).inputIDs, log = SchedulerTests.Log()
        let s = try Self.scheduler(m, log, sessions: 1, cache: .init(memoryBytes: 1 << 30, directory: nil, diskBytes: 0, minTokens: 1))
        let first = SchedulerTests.prompt(ids, 0, 101), split = 98, again = Array(first[...split]) + SchedulerTests.prompt(ids, 5, 25)
        _ = try s.submit(prompt: first, maxNewTokens: 300, stopAtEOS: false, replyStart: split)
        try s.runUntilIdle()
        let b = try s.submit(prompt: again, maxNewTokens: 40, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.prefixCacheStats!.tokensReused == split)
        let r = try Self.different(s, b, again, log.tokens[b]!, m)
        #expect(r.of > 5 && r.0 * 4 < r.of, "\(name): \(r)")
    }

    /// Beside copied drafts: the same tokens, and each time all the draft model's guesses, whatever was checked before.
    @Test(arguments: ["qwen4", "llama"]) func besideCopiedDrafts(name: String) throws {
        let ctx = try MetalContext(tuning: .defaults), m = try Self.paired(name, ctx), plain = try Setup(name, tuning: .defaults).model, guesses = m.blockDraft!.spec.guesses
        let piece = SchedulerTests.prompt(try ReferenceFixture(plain.weights.store.directory.lastPathComponent).inputIDs, 1, 30)
        let prompts = [piece + piece, Array(piece[7...]) + piece], new = 80
        let truth = try prompts.map { try plain.makeSession(maxContext: Self.context, maxChunk: Self.chunk).generate(prompt: $0, maxNewTokens: new, sampling: nil, stopAtEOS: false) }
        // Prompts that hold their answers: copies are right.
        let log = SchedulerTests.Log(), all = zip(prompts, truth).map { $1 + $0 }
        let want = try all.map { try plain.makeSession(maxContext: Self.context, maxChunk: Self.chunk).generate(prompt: $0, maxNewTokens: new, sampling: nil, stopAtEOS: false) }
        let s = try Scheduler(model: m, config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 90, maxSessions: 2,
                                                      decodeStepCosts: (1...40).map { 10 + Double($0) / 10 }), onEvent: { log.record($0) }).scrubbing()
        s.recordDrafts = true
        #expect(s.copiesDrafts)
        for p in all { _ = try s.submit(prompt: p, maxNewTokens: new, sampling: nil, stopAtEOS: false) }
        try s.runUntilIdle()
        for i in all.indices {
            #expect(log.tokens[i] == want[i])
            for (n, more) in s.moreDraftsLog[i]! where n < new - guesses - 1 { #expect(more.count == guesses - 1, "\(name) \(i) \(n)") }
        }
        print("BESIDE COPIES \(name) \(s.verifyLog.map(\.drafts).max()!) \(s.verifyLog.count)")
        // (The random Qwen4 hardly repeats itself.)
        if name == "llama" { #expect(s.verifyLog.contains { $0.drafts > guesses }) }
    }

    /// Paused and resumed, and continued from a saved conversation (its end or its reply's start): the drafts are
    /// still those of the conversation alone.
    @Test(arguments: names, [false, true]) func savedWithTheConversation(name: String, disk: Bool) throws {
        let m = try Self.paired(name, MetalContext.accurate())
        m.blockDraft!.spareRows = 0
        let ids = try ReferenceFixture(m.weights.store.directory.lastPathComponent).inputIDs
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("blockdraft-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(m, log, sessions: 1, cache: .init(memoryBytes: disk ? 0 : 1 << 30, directory: disk ? dir : nil, diskBytes: 1 << 30, minTokens: 1))
        let first = SchedulerTests.prompt(ids, 0, 281), split = 278
        let a = try s.submit(prompt: first, maxNewTokens: 40, stopAtEOS: false, priority: 5, replyStart: split)
        while (log.tokens[a] ?? []).count < 9 { try s.step() }
        let b = try s.submit(prompt: SchedulerTests.prompt(ids, 3, 9), maxNewTokens: 12, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.pauses == 1)
        let more = SchedulerTests.prompt(ids, 5, 25), after = first + log.tokens[a]! + more, before = Array(first[...split]) + more
        let c = try s.submit(prompt: after, maxNewTokens: 30, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.prefixCacheStats!.tokensReused == first.count + 39)
        let d = try s.submit(prompt: before, maxNewTokens: 30, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.prefixCacheStats!.tokensReused == first.count + 39 + split)
        for (id, p) in [(a, first), (b, SchedulerTests.prompt(ids, 3, 9)), (c, after), (d, before)] {
            let r = try Self.different(s, id, p, log.tokens[id]!, m)
            print("SAVED DRAFTS \(name) \(id): \(r)")
            #expect(r.of > 5 && r.0 * 4 < r.of, "\(name) request \(id): \(r)")
        }
    }
}
