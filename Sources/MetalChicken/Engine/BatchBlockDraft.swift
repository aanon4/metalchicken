import Foundation
import Metal

/// A draft model beside the steps of a batch: each step copies the rows it
/// reads out of the main model and ends by adding them to its caches (every row,
/// also of drafts that turn out wrong: the next step writes those again);
/// then one pass guesses a block of tokens for every session that wants some.
extension Batch {
    /// Makes the buffers: sessions made from now on (speculative ones) have a cache for the draft.
    func useBlockDraft() throws {
        guard let d = model.blockDraft, blockDraft == nil else { return }
        blockDraft = try BlockDraftScratch(context: model.context, draft: d, maxRows: maxRows)
    }

    /// Whether steps must copy these rows.
    func draftReads(_ source: BlockDraftSpec.Source, layer: Int) -> Bool {
        blockDraft != nil && model.blockDraft!.spec.reads.contains(.init(source: source, layer: layer))
    }

    /// Rows after the last layer are read: it must then run for all of them.
    var draftReadsLastOutput: Bool {
        let n = model.layers.count
        return draftReads(.residual, layer: n) || draftReads(.residual, layer: n - 1) && model.layers[n - 1].mixers.isEmpty
    }

    /// Copies `rows` rows for the draft, wherever it reads these.
    func captureForDraft(_ enc: MTLComputeCommandEncoder, _ source: BlockDraftSpec.Source, layer: Int, x: BufferSlice, streams: Int = 1, rows: Int) throws {
        guard let s = blockDraft, let spec = model.blockDraft?.spec else { return }
        for (i, r) in spec.reads.enumerated() where r == .init(source: source, layer: layer) {
            try model.ops.draftCapture(enc, x: x, streams: streams, out: BufferSlice(s.read), column: i * spec.hidden,
                                       width: spec.reads.count * spec.hidden, rows: rows, hidden: spec.hidden)
        }
    }

    /// The end of a step: its rows into the draft's caches.
    func blockDraftWork(_ es: [Entry], slot: Int, rows n: Int) -> [Session.Work] {
        guard let s = blockDraft, let d = model.blockDraft else { return [] }
        let sessions = es.compactMap { e in
            e.session.blockDraft.map { Ops.DraftTokens(row: e.row, tokens: e.tokens, start: e.start, cache: $0) }
        }
        precondition(sessions.allSatisfy { $0.cache.holds($0.start + $0.tokens + d.spec.blockSize) }, "the draft's cache must have room")
        let positions = positionsSlot(slot), ops = model.ops
        return [Session.Work(label: "draft context", bytes: d.fc.byteCount) { enc in
            try ops.draftContext(enc, d, sessions: sessions, rows: n, positions: positions, scratch: s)
        }]
    }

    struct BlockRequest {
        let session: Session
        /// The token after those in the session.
        let anchor: Int
        let sampling: SamplingParams?
        /// Guesses wanted.
        let limit: Int
    }

    /// Guesses for each request, after a finished step whose rejected tokens are rolled back.
    /// `meanwhile`: work for the CPU while the GPU runs them (called once, with what runs).
    func guessBlocks(_ all: [BlockRequest], vocabulary: Int, meanwhile: (MTLCommandBuffer) throws -> Void = { _ in }) throws -> [[BlockDraft.Guess]] {
        guard let s = blockDraft, let d = model.blockDraft, !all.isEmpty else { return all.map { _ in [] } }
        let b = d.spec.blockSize, most = d.spec.causal ? Ops.maxQSASequences : Ops.maxQSASequences / b
        var out: [[BlockDraft.Guess]] = []
        for at in stride(from: 0, to: all.count, by: most) {
            let es = all[at..<min(at + most, all.count)]
            let p = try s.pass(model.context, draft: d, blocks: es.count, positions: es.first!.session.blockDraft!.bufferRows, vocabulary: vocabulary)
            let ids = p.ids.contents().assumingMemoryBound(to: Int32.self), positions = p.positions.contents().assumingMemoryBound(to: Int32.self)
            for (i, e) in es.enumerated() {
                for j in 0..<b {
                    ids[i * b + j] = Int32(j == 0 ? e.anchor : d.spec.maskToken)
                    positions[i * b + j] = Int32(e.session.position + j)
                }
            }
            guard let cmd = model.context.queue.makeCommandBuffer(), let enc = model.stepEncoder(cmd, tokens: 1) else {
                throw MetalChickenError.commandBufferFailed("could not create command buffer")
            }
            cmd.label = "draft"
            do {
                // Decode kernels for any number of blocks: a guess does not depend on what shares the pass.
                try model.ops.decodeView().draftBlocks(enc, d, model: model, blocks: es.enumerated().map { i, e in
                    .init(row: i * b, tokens: b, start: e.session.position, cache: e.session.blockDraft!)
                }, scratch: p)
            } catch { enc.endEncoding(); throw error }
            enc.endEncoding()
            let committed = ProcessInfo.processInfo.systemUptime
            cmd.commit()
            let other = at + most >= all.count ? Result { try meanwhile(cmd) } : .success(())
            cmd.waitUntilCompleted()
            try other.get()
            if let e = cmd.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
            lastDraftSeconds = cmd.gpuEndTime - cmd.gpuStartTime
            lastDraftWait = cmd.gpuEndTime - committed
            for (i, e) in es.enumerated() {
                out.append(d.select(p, block: i, anchor: e.anchor, position: e.session.position, sampling: e.sampling, limit: e.limit))
            }
        }
        return out
    }
}
