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

    /// Where a block starts: after the session's tokens, with a token known already ...
    enum BlockStart {
        case after(Session, anchor: Int)
        /// ... or where the GPU finds it at the end of a step sent before (its entry; `verify`: guesses being checked).
        case step(Entry, verify: Bool)
    }

    /// A pass of the draft model on the GPU, for blocks of these sessions. One at a time.
    struct Guessing {
        let sessions: [Session]
        let pass: BlockDraftScratch.Pass
        let buffer: MTLCommandBuffer
    }

    /// Sends a pass over a block of guesses for each session. `slot`: the input slot of the step they follow.
    func startGuesses(_ all: [BlockStart], slot: Int, vocabulary: Int) throws -> Guessing? {
        guard let s = blockDraft, let d = model.blockDraft, !all.isEmpty else { return nil }
        let b = d.spec.blockSize
        let sessions = all.map { switch $0 { case .after(let s, _): s; case .step(let e, _): e.session } }
        let p = try s.pass(model.context, draft: d, blocks: all.count, positions: sessions[0].blockDraft!.bufferRows, vocabulary: vocabulary)
        let ids = p.ids.contents().assumingMemoryBound(to: Int32.self), positions = p.positions.contents().assumingMemoryBound(to: Int32.self)
        let follow = p.follow.contents().assumingMemoryBound(to: Ops.DraftFollow.self)
        var blocks: [Ops.DraftTokens] = [], rows: [Int] = [], follows = 0
        for (i, x) in all.enumerated() {
            let cache = sessions[i].blockDraft!, start: Int
            switch x {
            case .after(let s, let anchor):
                start = s.position
                rows.append(start - cache.base)
                for j in 0..<b {
                    ids[i * b + j] = Int32(j == 0 ? anchor : d.spec.maskToken)
                    positions[i * b + j] = Int32(start + j)
                }
            case .step(let e, let verify):
                start = e.start + e.tokens
                rows.append(0)
                follows += 1
                follow[i] = .init(generated: e.session.generated.gpuAddress + UInt64(e.sample!.outIndex * 4), row: UInt32(e.row),
                                  tokens: UInt32(e.tokens), start: UInt32(e.start), base: UInt32(cache.base), verify: verify ? 1 : 0)
            }
            precondition(cache.holds(start + b), "the draft's cache must have room")
            blocks.append(.init(row: i * b, tokens: b, start: start, cache: cache))
        }
        precondition(follows == 0 || follows == all.count, "all blocks follow the step, or none")
        model.ops.draftTables(d, blocks: blocks, rows: rows, scratch: p)
        guard let cmd = model.context.queue.makeCommandBuffer(), let enc = model.stepEncoder(cmd, tokens: 1) else {
            throw MetalChickenError.commandBufferFailed("could not create command buffer")
        }
        cmd.label = "draft"
        do {
            if follows > 0 { try model.ops.draftFollow(enc, d, sessions: sessions, checked: idsSlot(slot), scratch: p) }
            // Decode kernels for any number of blocks: a guess does not depend on what shares the pass.
            try model.ops.decodeView().draftBlocks(enc, d, model: model, blocks: blocks, scratch: p)
        } catch { enc.endEncoding(); throw error }
        enc.endEncoding()
        cmd.commit()
        return Guessing(sessions: sessions, pass: p, buffer: cmd)
    }

    /// The guesses of a pass, for those of its sessions that want some (nil: none), after the step's rejected tokens are rolled back.
    func guesses(_ g: Guessing, _ wanted: [BlockRequest?]) throws -> [[BlockDraft.Guess]] {
        g.buffer.waitUntilCompleted()
        if let e = g.buffer.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
        return zip(g.sessions, wanted).enumerated().map { i, x in
            guard let r = x.1 else { return [] }
            precondition(r.session === x.0, "guesses of another session")
            return model.blockDraft!.select(g.pass, block: i, anchor: r.anchor, position: r.session.position, sampling: r.sampling, limit: r.limit)
        }
    }

    /// Guesses for each request, after a finished step whose rejected tokens are rolled back.
    func guessBlocks(_ all: [BlockRequest], vocabulary: Int) throws -> [[BlockDraft.Guess]] {
        guard let g = try startGuesses(all.map { .after($0.session, anchor: $0.anchor) }, slot: 0, vocabulary: vocabulary) else { return all.map { _ in [] } }
        return try guesses(g, all)
    }
}
