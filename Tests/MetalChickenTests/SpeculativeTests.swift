import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Speculative greedy decoding (`Session.generateSpeculative`) on the
/// synthetic Qwen4 models, whose MTP head is random (its drafts are rarely
/// right): drafts come from a stand-in guesser, so both outcomes of a
/// verify step (and the rollback of a rejected draft) are exercised. The tokens must be those of
/// `generateGreedy`, and the session must end in the same state.
@Suite struct SpeculativeTests {
    static let models = ["synthetic-qwen4", "synthetic-qwen4-wide", "synthetic-qwen4-int4", "synthetic-qwen4-linears-int4"]

    static func load(_ name: String) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"), context: MetalContext.accurate())
    }

    enum Guesser: String, CaseIterable, Sendable { case right, wrong, mixed }

    /// Tokens equal greedy's; the next forward gives the same logits bits
    /// (positions, attention caches and recurrent state all agree).
    @Test(arguments: models, Guesser.allCases)
    func matchesGreedy(_ name: String, guesser: Guesser) throws {
        let model = try Self.load(name)
        let prompt = try ReferenceFixture(name).inputIDs
        let n = 21
        let g = try model.makeSession(maxContext: 128, maxChunk: 64)
        let greedy = try g.generateGreedy(prompt: prompt, maxNewTokens: n, stopAtEOS: false)
        let v = model.arch.vocabSize
        let s = try model.makeSession(maxContext: 128, maxChunk: 64)
        let spec = try s.generateSpeculative(prompt: prompt, maxNewTokens: n, stopAtEOS: false, draft: { out in
            let truth = out.count < greedy.count ? greedy[out.count] : 0
            switch guesser {
            case .right: return truth
            case .wrong: return (truth + 1) % v
            case .mixed: return out.count % 3 == 0 ? (truth + 1) % v : truth
            }
        })
        #expect(spec == greedy, "\(name) \(guesser)")
        let st = s.lastSpeculativeStats
        switch guesser {
        case .right: #expect(st.accepted == st.cycles && st.cycles == n / 2, "\(st)")
        // The first token comes from the prompt's step, the last from a plain one.
        case .wrong: #expect(st.accepted == 0 && st.cycles == n - 2, "\(st)")
        case .mixed: #expect(st.accepted > 0 && st.accepted < st.cycles, "\(st)")
        }
        // Every verify step but the first was encoded while the one before ran.
        #expect(s.preparedAhead == st.cycles - 1)
        #expect(s.position == g.position)
        // Continue both sessions with the last token: identical logits.
        let a = try g.forward([greedy.last!], logits: .last), b = try s.forward([spec.last!], logits: .last)
        #expect(a == b, "\(name) \(guesser): state after speculative decoding differs")
    }

    /// A step whose ids the CPU knows looks its n-grams up from the commit
    /// on, in one command buffer; a prepared step that is dropped leaves no
    /// trace, and one prepared before another was committed is not used.
    @Test func earlyLookupAndDroppedSteps() throws {
        let model = try Self.load("synthetic-qwen4")
        let a = try model.makeSession(maxContext: 64, maxChunk: 16), b = try model.makeSession(maxContext: 64, maxChunk: 16)
        let v = model.arch.vocabSize
        for t in [5, 9, 5, 9, 7] {
            a.writeInputs(slot: 0, tokens: [t], startPosition: a.position)
            b.writeInputs(slot: 0, tokens: [t], startPosition: b.position)
            try a.finish(a.encodeStep(tokens: 1, slot: 0, headRows: 1, sample: nil))
            #expect(a.batch.lastStats.commandBuffers == 2 && a.batch.lastStats.syncs == 1)
            let value = b.batch.eventValue, position = b.position
            _ = try b.batch.prepareStep([b.stepEntry(tokens: 1, headRows: 1, sample: nil)], slot: 0, idsKnown: true)
            #expect(b.batch.eventValue == value && b.position == position)
            try b.finish(b.encodeStep(tokens: 1, slot: 0, headRows: 1, sample: nil, idsKnown: true))
            #expect(b.batch.lastStats.commandBuffers == 1 && b.batch.lastStats.syncs == 1)
            #expect(memcmp(a.logits.contents(), b.logits.contents(), v * 4) == 0)
        }
    }

    /// Every verify step drops a prepared one here, more of them than a Metal
    /// queue has command buffers (64): dropped ones must give theirs back,
    /// or the next one waits forever.
    @Test func droppedStepsGiveTheirBuffersBack() throws {
        let model = try Self.load("synthetic-qwen4"), v = model.arch.vocabSize, n = 100
        let greedy = try model.makeSession(maxContext: 128, maxChunk: 16)
            .generateGreedy(prompt: [5, 9], maxNewTokens: n, stopAtEOS: false)
        let s = try model.makeSession(maxContext: 128, maxChunk: 16)
        let spec = try s.generateSpeculative(prompt: [5, 9], maxNewTokens: n, stopAtEOS: false,
                                             draft: { out in out.count < n ? (greedy[out.count] + 1) % v : 0 })
        #expect(spec == greedy)
        #expect(s.lastSpeculativeStats.cycles == n - 2 && s.lastSpeculativeStats.accepted == 0)
    }

    /// With the (random) MTP head's drafts: greedy's tokens and state.
    @Test(arguments: models)
    func headDraftsMatchGreedy(_ name: String) throws {
        let model = try Self.load(name)
        let prompt = try ReferenceFixture(name).inputIDs
        let g = try model.makeSession(maxContext: 128, maxChunk: 16)
        let greedy = try g.generateGreedy(prompt: prompt, maxNewTokens: 20, stopAtEOS: false)
        let s = try model.makeSession(maxContext: 128, maxChunk: 16)
        #expect(try s.generateSpeculative(prompt: prompt, maxNewTokens: 20, stopAtEOS: false) == greedy)
        #expect(s.lastSpeculativeStats.cycles > 0)
        #expect(try g.forward([greedy.last!], logits: .last) == s.forward([greedy.last!], logits: .last))
    }

    /// The DeltaNet kernels' mid state (after token 0 of a 2-token chunk)
    /// equals the state a 1-token chunk writes, for both kernel families.
    @Test(arguments: [false, true])
    func midStateIsBitIdentical(fast: Bool) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.deltaNetKernels = fast ? .fast : .reference
        let kH = 2, vH = 4, kD = 40, vD = 16, convDim = 2 * kH * kD + vH * vD
        var rng = SplitMix(seed: 8)
        func rnd(_ c: Int, _ f: (Float) -> Float = { $0 }) throws -> MTLBuffer {
            try ctx.floatBuffer((0..<c).map { _ in f(Float(rng.normal())) })
        }
        let qn = try rnd(3 * kH * kD) { $0 / 6 }, kn = try rnd(3 * kH * kD) { $0 / 6 }, conv = try rnd(3 * convDim)
        let beta = try rnd(3 * vH) { 1 / (1 + exp(-$0)) }, decay = try rnd(3 * vH) { exp(-0.3 * abs($0)) }
        let count = vH * kD * vD
        let s0 = try rnd(count), one = try ctx.floatBuffer(count: count), two = try ctx.floatBuffer(count: count)
        let mid = try ctx.floatBuffer(count: count), core = try ctx.floatBuffer(count: 3 * vH * vD)
        func params(_ t: Int) -> Ops.DeltaParams {
            Ops.DeltaParams(tokens: UInt32(t), kHeads: UInt32(kH), vHeads: UInt32(vH), kDim: UInt32(kD), vDim: UInt32(vD),
                            convDim: UInt32(convDim))
        }
        try ctx.run { enc in
            try ops.deltaNetRecurrence(enc, qn: qn, kn: kn, conv: conv, beta: BufferSlice(beta), decay: BufferSlice(decay), stateIn: s0,
                                       stateOut: one, core: core, params: params(1))
        }
        try ctx.run { enc in
            try ops.deltaNetRecurrence(enc, qn: qn, kn: kn, conv: conv, beta: BufferSlice(beta), decay: BufferSlice(decay), stateIn: s0,
                                       stateOut: two, core: core, params: params(2), stateMid: mid)
        }
        #expect(mid.floats(count: count) == one.floats(count: count))
        #expect(two.floats(count: count) != one.floats(count: count))
        // Three tokens: the states after the first and the second.
        let mid1 = try ctx.floatBuffer(count: count), mid2 = try ctx.floatBuffer(count: count)
        let three = try ctx.floatBuffer(count: count)
        try ctx.run { enc in
            try ops.deltaNetRecurrence(enc, qn: qn, kn: kn, conv: conv, beta: BufferSlice(beta), decay: BufferSlice(decay), stateIn: s0,
                                       stateOut: three, core: core, params: params(3), stateMid: mid1, stateMid2: mid2)
        }
        #expect(mid1.floats(count: count) == one.floats(count: count))
        #expect(mid2.floats(count: count) == two.floats(count: count))
        #expect(three.floats(count: count) != two.floats(count: count))
    }
}
