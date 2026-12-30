import Foundation
import Metal

// Verify steps longer than the kernels can keep states inside of
// (`Model.midTokens`): each recurrent layer's inputs of the step stay in
// buffers of their own, and when only some of the tokens are kept, their
// convolution and recurrence run once more from the state before the step.
// The per-token kernels give the same bits however tokens are split into
// steps, so the state is the one a step of the kept tokens would leave.
extension Batch {
    /// Rows from a step's start whose inputs can stay.
    var keptRows: Int { max(24, model.maxVerifyTokens) }

    /// Makes the buffers for entries with `redo`.
    func keepInputs() throws {
        guard let r = hybrid, r.kept.isEmpty, r.keptNGram == nil else { return }
        let c = model.context, n = min(keptRows, maxRows), a = model.arch
        func make(_ width: Int, _ heads: Int) throws -> Ops.RecurrentInputs {
            .init(x: try c.floatBuffer(count: n * width), a: try c.floatBuffer(count: n * heads), b: try c.floatBuffer(count: n * heads))
        }
        for l in model.layers { for b in l.mixers {
            switch b.mixer {
            case .gatedDeltaNet(let w): r.kept[l.index] = try make(w.spec.convDim, w.spec.numValueHeads)
            case .deltaProduct(let w): r.kept[l.index] = try make(w.spec.convDim, w.spec.updates * w.spec.numValueHeads)
            case .mamba2(let w): r.kept[l.index] = try make(w.spec.convDim, w.spec.numHeads)
            case .attention, .mla: break
            }
        } }
        if model.ngram != nil { r.keptNGram = try c.floatBuffer(count: n * a.residual.streams * a.hiddenSize) }
    }

    /// The states after the first `keep` tokens of entries of the last step,
    /// from slot `from` into `mid`. Runs before any step committed later;
    /// the CPU waits for it with `settle`.
    func redo(_ es: [(entry: Entry, keep: Int)]) throws {
        guard !es.isEmpty, let r = hybrid else { return }
        settle()
        guard let cmd = model.context.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            throw MetalChickenError.commandBufferFailed("could not create command buffer")
        }
        cmd.label = "redo"
        let ops = es.allSatisfy { model.ops.decodesAlone($0.keep) } ? model.ops : model.ops.decodeView()
        do {
            for (e, keep) in es {
                let s = e.session.hybrid!
                for l in model.layers {
                    guard let k = r.kept[l.index], let state = s.deltaStates[l.index] else { continue }
                    let q = Ops.DeltaNetSequence(row: e.row, tokens: keep, state: state, from: e.from, to: e.mid!, mid: nil)
                    let x = BufferSlice(k.x), a = BufferSlice(k.a), b = BufferSlice(k.b)
                    for m in l.mixers {
                        switch m.mixer {
                        case .gatedDeltaNet(let w):
                            try ops.deltaNetConvolve(enc, w: w, q, qkv: x, scratch: r.delta!)
                            try ops.deltaNetRecur(enc, w: w, q, beta: a, decay: b, scratch: r.delta!)
                        case .deltaProduct(let w):
                            try ops.deltaProductStates(enc, w: w, q, mixed: x, beta: a, decay: b, scratch: r.product!)
                        case .mamba2(let w):
                            try ops.mamba2States(enc, w: w, q, xbc: x, dt: a, decay: b, scratch: r.mamba!)
                        case .attention, .mla: break
                        }
                    }
                }
                if let g = model.ngram {
                    try ops.ngramConvolve(enc, w: g.weights, spec: g.spec,
                                          .init(row: e.row, tokens: keep, convIn: BufferSlice(s.ngramConv[e.from]),
                                                convOut: BufferSlice(s.ngramConv[e.mid!])),
                                          inputs: BufferSlice(r.keptNGram!), width: model.arch.residual.streams * model.arch.hiddenSize,
                                          scratch: r.ngram!)
                }
            }
        } catch { enc.endEncoding(); throw error }
        enc.endEncoding()
        cmd.commit()
        redoing = cmd
    }

    /// Waits for `redo`: before the CPU reads or writes recurrent states.
    func settle() { redoing?.waitUntilCompleted() }
}
