import Foundation
import Testing
@testable import MetalChicken

/// Steps carrying rows of several sessions: weight-only work runs once over
/// all rows, stateful work per session. Below the matrix-kernel threshold
/// every row uses the per-row kernels, so a batched step gives each
/// session exactly its solo results; at or above it rows round as matrix
/// rows do (within tolerance, as other chunkings).
@Suite struct BatchTests {
    /// Kernel settings whose per-sequence code paths differ (bf16Cache:
    /// the fast kernels over BF16 attention caches).
    enum Kernels: String, CaseIterable, Sendable { case fast, unfused, reference, bf16Cache, overlap }

    static func load(_ m: ReferenceHarnessTests.Model, _ k: Kernels) throws -> MetalChicken.Model {
        var t = KernelTuning.defaults
        switch k {
        case .fast: break
        case .bf16Cache: t.numerics.kvCacheBF16 = true
        case .unfused: t.performance.fusedDecode = false
        case .overlap:   // as the M5 Max runs decode steps
            t.performance.overlappingLaunches = true
            t.performance.linearFastOuts = 2
            t.performance.linearSwigluOuts = 1
            t.performance.linearRowsInside = true
        case .reference:
            t.numerics.attentionKernels = .reference
            t.numerics.deltaNetKernels = .reference
            t.numerics.mamba2Kernels = .reference
        }
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
        model.overlappingLaunches = k == .overlap   // for every model, not only those that gain
        return model
    }

    static func prompts(_ m: ReferenceHarnessTests.Model) throws -> [[Int]] {
        let ids = try ReferenceFixture(m.name).inputIDs
        return [ids, Array(ids.reversed()), Array(ids[3...] + ids[..<3])]
    }

    /// Batched decode steps (one or two tokens per session, sessions at
    /// different positions) give bit for bit the logits of solo steps.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, Kernels.allCases)
    func decodeStepsAreBitIdentical(_ m: ReferenceHarnessTests.Model, _ k: Kernels) throws {
        let model = try Self.load(m, k)
        let prompts = try Self.prompts(m)
        let batch = try model.makeBatch(maxContext: 96)
        // Lean sessions (one step in flight, no rollback copies), as batched
        // generation makes them: the slots they use give the same bits.
        let shared = try (0..<3).map {
            try model.makeSession(maxContext: 96, requestID: $0, maxWindow: 1, speculative: false, batch: batch)
        }
        let solo = try (0..<3).map { try model.makeSession(maxContext: 96, requestID: $0) }
        var last: [Int] = []
        for i in 0..<3 {
            // Different prompt lengths, so the sessions sit at different positions.
            let p = Array(prompts[i].prefix(prompts[i].count - i))
            let a = try shared[i].forward(p), b = try solo[i].forward(p)
            #expect(a == b)
            last.append(argmax(a))
        }
        for step in 0..<8 {
            // Session 1 takes two tokens on odd steps (as a speculative step).
            let tokens = (0..<3).map { i in i == 1 && step % 2 == 1 ? [last[i], 7] : [last[i]] }
            let manifest = StepManifest(step: step, entries: (0..<3).map {
                .init(requestID: $0, tokens: tokens[$0], startPosition: shared[$0].position, logits: .all)
            })
            #expect(manifest.tokenCount < model.ops.matmulMinRows)
            let together = try batch.run(manifest, sessions: shared)
            for i in 0..<3 {
                let alone = try solo[i].forward(tokens[i], logits: .all)
                #expect(together[i] == alone, "\(m.name) \(k) step \(step) session \(i)")
                last[i] = argmax(Array(alone.suffix(model.arch.vocabSize)))
            }
        }
        #expect(zip(shared, solo).allSatisfy { $0.position == $1.position })
    }

    /// A prompt in the same step as other sessions' decode tokens: each
    /// session gets its solo bits (decode rows take the per-row kernels, a
    /// prompt of matmulMinRows tokens or more the matrix kernels, as alone).
    @Test(arguments: ReferenceHarnessTests.endToEndModels, Kernels.allCases)
    func promptBesideDecodeAgrees(_ m: ReferenceHarnessTests.Model, _ k: Kernels) throws {
        let model = try Self.load(m, k)
        let prompts = try Self.prompts(m)
        let batch = try model.makeBatch(maxContext: 96)
        let shared = try (0..<3).map { try model.makeSession(maxContext: 96, requestID: $0, batch: batch) }
        let solo = try (0..<3).map { try model.makeSession(maxContext: 96, requestID: $0) }
        var next: [Int] = [0, 0, 0]
        for i in [0, 2] {
            _ = try shared[i].forward(prompts[i])
            next[i] = argmax(try solo[i].forward(prompts[i]))
        }
        let tokens = [[next[0]], prompts[1], [next[2]]]
        let manifest = StepManifest(step: 0, entries: (0..<3).map {
            .init(requestID: $0, tokens: tokens[$0], startPosition: shared[$0].position, logits: $0 == 1 ? .all : .last)
        })
        let together = try batch.run(manifest, sessions: shared)
        let alone = try (0..<3).map { try solo[$0].forward(tokens[$0], logits: $0 == 1 ? .all : .last) }
        for i in 0..<3 {
            #expect(together[i] == alone[i], "\(m.name) \(k) session \(i)")
        }
    }

    /// More decode rows than matmulMinRows (17 sessions of one token) beside
    /// a 20-token prompt chunk and a short one: the decode rows still take
    /// the per-row kernels and the long prompt the matrix kernels, as alone,
    /// so every session gets its solo bits (head rows included: the prompt
    /// asks for all its logits).
    @Test(arguments: ReferenceHarnessTests.endToEndModels, Kernels.allCases)
    func manyDecodeRowsBesidePrompts(_ m: ReferenceHarnessTests.Model, _ k: Kernels) throws {
        let model = try Self.load(m, k)
        let ids = try ReferenceFixture(m.name).inputIDs
        let count = 19, decoding = 17, context = 64
        let batch = try model.makeBatch(maxContext: context)
        let shared = try (0..<count).map {
            try model.makeSession(maxContext: context, requestID: $0, maxWindow: 1, speculative: false, batch: batch)
        }
        let solo = try (0..<count).map {
            try model.makeSession(maxContext: context, requestID: $0, maxWindow: 1, speculative: false)
        }
        func prompt(_ i: Int, _ length: Int) -> [Int] { (0..<length).map { ids[($0 * 5 + i) % ids.count] } }
        var tokens: [[Int]] = []
        for i in 0..<decoding {
            let p = prompt(i, 3 + i % 4)
            _ = try shared[i].forward(p)
            tokens.append([argmax(try solo[i].forward(p))])
        }
        tokens.append(prompt(decoding, 20))
        tokens.append(prompt(decoding + 1, 6))
        #expect(tokens.reduce(0) { $0 + $1.count } >= 2 * model.ops.matmulMinRows)
        let all = { (i: Int) in i == decoding }
        let manifest = StepManifest(step: 0, entries: (0..<count).map {
            .init(requestID: $0, tokens: tokens[$0], startPosition: shared[$0].position, logits: all($0) ? .all : .last)
        })
        let together = try batch.run(manifest, sessions: shared)
        for i in 0..<count {
            let alone = try solo[i].forward(tokens[i], logits: all(i) ? .all : .last)
            #expect(together[i] == alone, "\(m.name) \(k) session \(i)")
        }
    }

    /// Batched greedy generation (prompts chunked alongside other requests'
    /// decode rows, requests of different lengths) gives each request its
    /// solo tokens, then continues every sequence in a second call.
    /// With 8 rows per step every row uses the per-row kernels.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func generateMatchesSolo(_ m: ReferenceHarnessTests.Model) throws {
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let prompts = try Self.prompts(m)
        let lengths = [12, 5, 9]
        var solo: [[Int]] = []
        for i in 0..<3 {
            let s = try model.makeSession(maxContext: 96, maxChunk: 8)
            let first = try s.generateGreedy(prompt: prompts[i], maxNewTokens: lengths[i], stopAtEOS: false)
            solo.append(first + (try s.generateGreedy(prompt: [first.last!], maxNewTokens: 6, stopAtEOS: false)))
        }
        let batch = try model.makeBatch(maxRows: 8, maxContext: 96)
        let sessions = try (0..<3).map {
            try model.makeSession(maxContext: 96, requestID: $0, maxWindow: 1, speculative: false, batch: batch)
        }
        var streamed = [[Int]](repeating: [], count: 3)
        let first = try batch.generateGreedy((0..<3).map {
            Batch.Request(session: sessions[$0], prompt: prompts[$0], maxNewTokens: lengths[$0])
        }, stopAtEOS: false, onToken: { streamed[$0].append($1) })
        #expect(streamed == first)
        let second = try batch.generateGreedy((0..<3).map {
            Batch.Request(session: sessions[$0], prompt: [first[$0].last!], maxNewTokens: 6)
        }, stopAtEOS: false)
        for i in 0..<3 {
            #expect(first[i] + second[i] == solo[i], "\(m.name) request \(i)")
            #expect(sessions[i].position == prompts[i].count + lengths[i] + 5)
        }
    }

    /// Batched attention with sessions past one key block (64 positions),
    /// a two-token step across the block boundary, and (Qwen4) a sparse
    /// indexer selection: each session gets its solo bits.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [Kernels.fast, .unfused])
    func attentionAcrossKeyBlocks(_ m: ReferenceHarnessTests.Model, _ k: Kernels) throws {
        let model = try Self.load(m, k)
        let ids = try ReferenceFixture(m.name).inputIDs
        func prompt(_ n: Int, _ shift: Int) -> [Int] { (0..<n).map { ids[($0 * 7 + shift) % ids.count] } }
        let prompts = [prompt(62, 0), prompt(63, 1), prompt(75, 2)]
        let batch = try model.makeBatch(maxContext: 160)
        let shared = try (0..<3).map {
            try model.makeSession(maxContext: 160, requestID: $0, maxWindow: 1, speculative: false, batch: batch)
        }
        let solo = try (0..<3).map { try model.makeSession(maxContext: 160, requestID: $0) }
        var last: [Int] = []
        for i in 0..<3 {
            #expect(try shared[i].forward(prompts[i]) == solo[i].forward(prompts[i]))
            last.append(prompts[i].last!)
        }
        for step in 0..<4 {
            // Session 1 (at 63) takes positions 63 and 64 on step 0.
            let tokens = (0..<3).map { i in i == 1 && step == 0 ? [last[i], 5] : [last[i]] }
            let manifest = StepManifest(step: step, entries: (0..<3).map {
                .init(requestID: $0, tokens: tokens[$0], startPosition: shared[$0].position, logits: .all)
            })
            let together = try batch.run(manifest, sessions: shared)
            for i in 0..<3 {
                let alone = try solo[i].forward(tokens[i], logits: .all)
                #expect(together[i] == alone, "\(m.name) \(k) step \(step) session \(i)")
                last[i] = argmax(Array(alone.suffix(model.arch.vocabSize)))
            }
        }
    }

    /// A session's window sets its copies of the recurrent state, and
    /// `speculative: false` leaves out the rollback copies and MTP cache.
    @Test func leanSessions() throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == Qwen4ReferenceTests.name }!
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let prompt = try Self.prompts(m)[0]
        let full = try model.makeSession(maxContext: 64)
        let r = full.hybrid!, d = r.deltaStates.values.first!
        #expect(full.maxWindow == 3 && r.slots == 4 && r.midSlots == [4, 5] && d.recurrent.count == 6)
        #expect(r.ngramConv.count == (model.ngram == nil ? 0 : 6) && (r.mtp != nil) == (model.mtp != nil))

        let batch = try model.makeBatch(maxContext: 64)
        let lean = try model.makeSession(maxContext: 64, maxWindow: 1, speculative: false, batch: batch)
        let l = lean.hybrid!
        #expect(lean.maxWindow == 1 && l.slots == 2 && l.midSlots.isEmpty)
        #expect(l.deltaStates.values.allSatisfy { $0.recurrent.count == 2 && $0.conv.count == 2 })
        #expect(l.ngramConv.count == (model.ngram == nil ? 0 : 2) && l.mtp == nil)
        // The window applies to the session's own generation too.
        let a = try lean.generateGreedy(prompt: prompt, maxNewTokens: 8, stopAtEOS: false, window: 1)
        let b = try full.generateGreedy(prompt: prompt, maxNewTokens: 8, stopAtEOS: false, window: 2)
        #expect(a == b)
        #expect(throws: ConfigError.self) { try lean.generateSpeculative(prompt: prompt, maxNewTokens: 4) }
        #expect(throws: ConfigError.self) { try lean.mtpAcceptance(prompt) }
        // Without a batch the window sizes the session's own.
        let own = try model.makeSession(maxContext: 64, maxWindow: 2)
        #expect(own.maxWindow == 2 && own.batch.maxWindow == 2 && own.hybrid!.slots == 3)
    }

    @Test func rejectsBadManifests() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let batch = try model.makeBatch(maxRows: 8, maxContext: 32)
        let s = try (0..<2).map { try model.makeSession(maxContext: 32, requestID: $0, batch: batch) }
        let other = try model.makeSession(maxContext: 32, requestID: 2)
        func run(_ entries: [StepManifest.Entry], _ sessions: [Session]) throws {
            _ = try batch.run(StepManifest(step: 0, entries: entries), sessions: sessions)
        }
        #expect(throws: ManifestError.self) { try run([.init(requestID: 0, tokens: [1], startPosition: 0),
                                                      .init(requestID: 0, tokens: [1], startPosition: 0)], s) }
        #expect(throws: ManifestError.self) { try run([.init(requestID: 5, tokens: [1], startPosition: 0)], s) }
        #expect(throws: ManifestError.self) { try run([.init(requestID: 0, tokens: [1], startPosition: 3)], s) }
        #expect(throws: ManifestError.self) { try run([.init(requestID: 0, tokens: Array(repeating: 1, count: 9),
                                                             startPosition: 0)], s) }
        #expect(throws: ManifestError.self) { try run([.init(requestID: 2, tokens: [1], startPosition: 0)], [other]) }
        #expect(s.allSatisfy { $0.position == 0 })
    }

    /// With thresholds apart (as the M5 Max's: experts batched from 24 tokens,
    /// matrix linears from 40), chunks on either side of each, beside
    /// decode rows, give each session its solo bits.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func separateThresholdsKeepSoloBits(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        var t = KernelTuning.defaults
        t.numerics.batchedExpertMinTokens = 24
        t.numerics.matmulMinRows = 40
        t.numerics.normThreads = 512
        t.performance.overlappingLaunches = true
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
        let ids = try ReferenceFixture(m.name).inputIDs
        let sizes = [1, 23, 24, 39, 40, 2]
        let batch = try model.makeBatch(maxContext: 160)
        let shared = try sizes.indices.map {
            try model.makeSession(maxContext: 160, requestID: $0, maxWindow: 1, speculative: false, batch: batch)
        }
        func tokens(_ i: Int, _ n: Int, from: Int) -> [Int] { (0..<n).map { ids[(from + $0 * (i + 1)) % ids.count] } }
        // Two steps, so the second starts from the first's state.
        var together: [[[Float]]] = []
        for step in 0..<2 {
            let entries = sizes.enumerated().map { i, n in
                StepManifest.Entry(requestID: i, tokens: tokens(i, n, from: step), startPosition: step * n, logits: .all)
            }
            together.append(try batch.run(StepManifest(step: step, entries: entries), sessions: shared))
        }
        for (i, n) in sizes.enumerated() {
            let solo = try model.makeSession(maxContext: 160)
            for step in 0..<2 {
                #expect(try solo.forward(tokens(i, n, from: step), logits: .all) == together[step][i], "\(n) tokens, step \(step)")
            }
        }
    }
}
