import Foundation
import Metal

/// The guesses of a block, chosen by the CPU from its rows' best tokens.
extension BlockDraft {
    struct Guess: Equatable {
        var token: Int
        /// Its probability among its row's candidates, given the guesses before it.
        var confidence: Double
    }

    /// The `k` best of a row of `v` logits, the best first, the lower id first among
    /// equals. `maxima`: of every `draftMaximaBlock` ids: only blocks that can hold one are read.
    static func best(_ k: Int, logits: UnsafePointer<Float>, maxima: UnsafePointer<Float>, vocabulary v: Int) -> [(id: Int, logit: Float)] {
        let size = Ops.draftMaximaBlock, blocks = (v + size - 1) / size
        return withUnsafeTemporaryAllocation(of: Float.self, capacity: k) { top in
            // The k largest maxima, the largest first; at least k ids are as large as the last of them.
            top.initialize(repeating: -.infinity)
            for b in 0..<blocks where maxima[b] > top[k - 1] {
                var i = k - 1
                while i > 0, top[i - 1] < maxima[b] { top[i] = top[i - 1]; i -= 1 }
                top[i] = maxima[b]
            }
            let least = top[k - 1]
            var found: [(id: Int, logit: Float)] = []
            found.reserveCapacity(4 * k)
            for b in 0..<blocks where maxima[b] >= least {
                for i in b * size..<min((b + 1) * size, v) where logits[i] >= least { found.append((i, logits[i])) }
            }
            found.sort { $0.logit > $1.logit || ($0.logit == $1.logit && $0.id < $1.id) }
            return Array(found.prefix(k))
        }
    }

    /// Walks from the token before the block (`anchor`, at `position`) through the rows of block `b`, at most
    /// `limit` of them. `sampling`: the draw the main model will make at each guess's position.
    func select(_ s: BlockDraftScratch.Pass, block b: Int, anchor: Int, position: Int, sampling: SamplingParams?, limit: Int) -> [Guess] {
        let v = s.vocabulary, rank = spec.selectorRank, blocks = (v + Ops.draftMaximaBlock - 1) / Ops.draftMaximaBlock
        let logits = Self.pointer(s.logits), maxima = Self.pointer(s.maxima), projected = Self.pointer(s.projected)
        var before = anchor, out: [Guess] = []
        for j in 1...min(limit, spec.guesses) {
            let row = b * spec.blockSize + j
            let c = Self.best(selector == nil ? 16 : spec.selectorTopK, logits: logits + row * v, maxima: maxima + row * blocks, vocabulary: v)
            guard !c.isEmpty else { break }
            var score = c.map { Double($0.logit) }
            if let sel = selector {
                let h = projected + row * rank, p = sel.before + before * rank
                let q = (0..<rank).map { h[$0] * Self.bf16(p[$0]) }
                for (i, t) in c.enumerated() {
                    let w = sel.after + t.id * rank
                    var sum: Float = 0
                    for r in 0..<rank { sum += q[r] * Self.bf16(w[r]) }
                    score[i] += Double(sum)
                }
            }
            let i = Self.choose(score, ids: c.map(\.id), sampling, position: position + j), top = score.max()!
            out.append(Guess(token: c[i].id, confidence: exp(score[i] - top) / score.reduce(0) { $0 + exp($1 - top) }))
            before = c[i].id
        }
        return out
    }

    private static func pointer(_ b: MTLBuffer) -> UnsafePointer<Float> {
        UnsafePointer(b.contents().bindMemory(to: Float.self, capacity: b.length / 4))
    }
    private static func bf16(_ v: UInt16) -> Float { Float(bitPattern: UInt32(v) << 16) }

    /// The best score, or as the samplers draw (`sample_tokens`): the same noise by seed, position and id.
    static func choose(_ score: [Double], ids: [Int], _ sampling: SamplingParams?, position: Int) -> Int {
        let order = score.indices.sorted { score[$0] > score[$1] || (score[$0] == score[$1] && ids[$0] < ids[$1]) }
        guard let p = sampling else { return order[0] }
        let top = score[order[0]], t = Double(p.temperature)
        var kept = p.topK > 0 ? Array(order.prefix(p.topK)) : order
        if p.topP < 1 {
            let w = kept.map { exp((score[$0] - top) / t) }, share = Double(p.topP) * w.reduce(0, +)
            var mass = 0.0, n = 0
            while n < kept.count, mass < share { mass += w[n]; n += 1 }
            kept = Array(kept.prefix(max(n, 1)))
        }
        func mix(_ x: UInt64) -> UInt64 {   // sample_mix
            var z = x &+ 0x9e37_79b9_7f4a_7c15
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            return z ^ (z >> 31)
        }
        let row = mix(mix(p.seed) ^ UInt64(position))
        func noisy(_ i: Int) -> Double {
            let u = (Double(mix(row ^ UInt64(ids[i])) >> 40) + 0.5) / 16_777_216
            return (score[i] - top) / t - log(-log(u))
        }
        return kept.max { noisy($0) < noisy($1) }!
    }
}
