import Foundation
import Metal

/// What the n-gram injection of prompt chunks reads in 8 bits (hyper/ngram_int8.metal), made from
/// the BF16 weights when a model with 8-bit hyper-connections is loaded (`numerics.hyperBits`).
struct NGramCodes: @unchecked Sendable {
    /// Both projections as `linear_codes` reads them, over `inputs` values: the embedding's, and zeros to whole groups.
    let key, value: LinearCodes
    let inputs: Int
    /// The convolution's weights [channels / 4, taps, 4 channels], BF16.
    let taps: MTLBuffer

    /// nil: other formats or shapes than the kernels take, or a weight that is not finite.
    init?(_ w: NGramWeights, spec g: NGramSpec, hidden: Int, streams: Int, context: MetalContext) throws {
        let all = [w.keyProj, w.valueProj, w.normKey, w.normQuery, w.normConv, w.conv], width = streams * hidden
        guard all.allSatisfy({ $0.dtype == .bf16 && $0.int4 == nil }),
              hidden % LinearCodes.tile == 0, streams <= 4, g.embedDim % 4 == 0, Ops.hyperNormValues(width: width) != nil else { return nil }
        inputs = (g.embedDim + LinearCodes.group - 1) / LinearCodes.group * LinearCodes.group
        let first = LinearCodes.byteCount(outputs: width, inputs: inputs), at = (first + 255) / 256 * 256
        guard let region = context.device.makeBuffer(length: at + LinearCodes.byteCount(outputs: hidden, inputs: inputs), options: .storageModeShared),
              let taps = context.device.makeBuffer(length: width * g.convKernel * 2, options: .storageModeShared) else {
            throw MetalChickenError.outOfMemory("no room for the n-gram projections in 8 bits")
        }
        guard let key = LinearCodes(bf16: w.keyProj, inputs: inputs, in: region, at: 0),
              let value = LinearCodes(bf16: w.valueProj, inputs: inputs, in: region, at: at) else { return nil }
        (self.key, self.value, self.taps) = (key, value, taps)
        let from = (w.conv.buffer.contents() + w.conv.offset).assumingMemoryBound(to: UInt16.self)
        let to = taps.contents().assumingMemoryBound(to: UInt16.self)
        for c in 0..<width { for k in 0..<g.convKernel { to[(c / 4 * g.convKernel + k) * 4 + c % 4] = from[c * g.convKernel + k] } }
    }
}

extension LinearCodes {
    static func byteCount(outputs: Int, inputs: Int) -> Int { outputs * inputs + outputs * inputs / group * 2 }

    /// A BF16 matrix, with zeros up to `inputs` values a row (whole groups): each group's largest value
    /// as 127, as `HyperCodes`. nil: a weight that is not finite.
    init?(bf16 w: GPUTensor, inputs: Int, in region: MTLBuffer, at: Int) {
        let outputs = w.shape[0], own = w.shape[1], stride = w.rowStride
        precondition(w.dtype == .bf16 && w.int4 == nil && outputs % Self.tile == 0 && inputs % Self.group == 0 && own <= inputs)
        codes = BufferSlice(region, offset: at)
        scales = BufferSlice(region, offset: at + outputs * inputs)
        nonisolated(unsafe) let from = (w.buffer.contents() + w.offset).assumingMemoryBound(to: UInt16.self)
        nonisolated(unsafe) let c = (region.contents() + codes.offset).assumingMemoryBound(to: Int8.self)
        nonisolated(unsafe) let s = (region.contents() + scales.offset).assumingMemoryBound(to: UInt16.self)
        var finite = [Bool](repeating: true, count: outputs / Self.tile)
        finite.withUnsafeMutableBufferPointer { p in
            nonisolated(unsafe) let finite = p
            DispatchQueue.concurrentPerform(iterations: outputs / Self.tile) { t in
                for y in 0..<Self.tile {
                    let row = from + (t * Self.tile + y) * stride
                    for g in 0..<(inputs / Self.group) {
                        let k = g * Self.group, n = max(0, min(Self.group, own - k))
                        var largest: UInt16 = 0                     // of BF16 magnitudes: as their bits
                        for i in 0..<n { largest = max(largest, row[k + i] & 0x7FFF) }
                        guard largest < 0x7F80 else { finite[t] = false; return }
                        // Rounded up, so that the largest value stays within 127.
                        let bits = UInt16(((Float(bitPattern: UInt32(largest) << 16) / 127).bitPattern + 0xFFFF) >> 16)
                        let inverse = 1 / Float(bitPattern: UInt32(bits) << 16), by = inverse.isFinite ? inverse : 0
                        s[t * (inputs / 2) + g * 32 + y % 16 / 4 * 8 + y / 16 * 4 + y % 4] = bits
                        for eight in 0..<8 {
                            let to = c + (t * inputs + k + eight / 4 * 32) * 32 + (y % 8) * 128 + eight % 4 * 32 + y / 8 * 8
                            for i in 0..<8 {
                                let at = eight * 8 + i, v = at < n ? Float(bitPattern: UInt32(row[k + at]) << 16) * by : 0
                                to[i / 2 + i % 2 * 4] = Int8(max(-127, min(127, v.rounded(.toNearestOrEven))))
                            }
                        }
                    }
                }
            }
        }
        guard finite.allSatisfy({ $0 }) else { return nil }
    }
}

/// Mirrors `NGramInt8Params` in hyper/ngram_int8.metal.
private struct NGramInt8Params {
    var rows, hidden, streams, write: UInt32
    var eps, offset: Float
    var taps, dilation: UInt32
}

extension Ops {
    /// `ngramInject` over streams in BF16 (the runs whose hyper-connection reads are in 8 bits). The last block's
    /// output goes into the streams first: `y`, or `sum`, its experts' rows; `logits`: of the read before it.
    func int8NGramInject(_ enc: MTLComputeCommandEncoder, w: NGramWeights, spec g: NGramSpec, streams x: BufferSlice, rows: Int,
                         hidden: Int, count n: Int, norm: NormSpec, sequences: [NGramSequence], embeddingRow: Int, scratch s: NGramScratch,
                         logits: BufferSlice, write y: BufferSlice?, sum: ExpertSum? = nil) throws {
        guard let c = w.codes else { preconditionFailure("an n-gram injection without weights in 8 bits") }
        let width = n * hidden, tile = Self.tensorLinearTile, held = max(rows, tile), format = "n\(Self.hyperNormValues(width: width)!)"
        let codes = BufferSlice(s.query), scales = codes.advanced(byBytes: held * c.inputs)
        let key = BufferSlice(s.key), value = BufferSlice(s.value), gates = BufferSlice(s.gated)
        enc.setComputePipelineState(try pipeline("ngram_codes"))
        for (i, b) in [BufferSlice(s.embedding, offset: embeddingRow * g.embedDim * 4), codes, scales].enumerated() { bind(enc, b, i) }
        set(enc, SIMD2(UInt32(g.embedDim), UInt32(c.inputs)), index: 3)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.setComputePipelineState(try pipeline(rows < tile ? "linear_codes_short_half" : "linear_codes_half"))
        for (weights, out, outputs) in [(c.key, key, width), (c.value, value, hidden)] {
            for (i, b) in [codes, weights.codes, out].enumerated() { bind(enc, b, i) }
            set(enc, LinearParams(rows: UInt32(rows), inDim: UInt32(c.inputs), outDim: UInt32(outputs), inStride: UInt32(c.inputs),
                                  outStride: UInt32(outputs), wStride: UInt32(c.inputs)), index: 3)
            bind(enc, weights.scales, 4)
            bind(enc, scales, 5)
            let across = 4 * tile
            enc.launchThreadgroups(MTLSize(width: (outputs + across - 1) / across, height: (rows + tile - 1) / tile, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        var p = NGramInt8Params(rows: UInt32(rows), hidden: UInt32(hidden), streams: UInt32(n), write: y == nil && sum == nil ? 0 : 1,
                                eps: norm.eps, offset: norm.weightOffset, taps: UInt32(g.convKernel), dilation: UInt32(g.convDilation))
        enc.setComputePipelineState(try pipeline("ngram_gate_\(sum == nil ? "int8" : "experts")_\(format)"))
        for (i, b) in [x, sum.map { BufferSlice($0.codes) } ?? y ?? x, logits, w.normKey.slice, w.normQuery.slice, key, value, gates].enumerated() { bind(enc, b, i) }
        set(enc, p, index: 8)
        if let sum {
            for (i, b) in [sum.scales, sum.slotRow, sum.weights, sum.sharedGate].enumerated() { bind(enc, BufferSlice(b), 9 + i) }
            set(enc, sum.slots, index: 13)
        }
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))

        enc.setComputePipelineState(try pipeline("ngram_conv_int8_\(format)"))
        for q in sequences {
            p.rows = UInt32(q.tokens)
            for (i, b) in [x.advanced(byBytes: q.row * width * 2), value.advanced(byBytes: q.row * hidden * 2), gates.advanced(byBytes: q.row * n * 8),
                           BufferSlice(c.taps), w.normConv.slice, q.convIn, q.convOut].enumerated() { bind(enc, b, i) }
            set(enc, p, index: 7)
            enc.launchThreadgroups(MTLSize(width: q.tokens + (g.convKernel - 1) * g.convDilation, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        }
    }
}
