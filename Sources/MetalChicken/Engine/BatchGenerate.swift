import Foundation
import Metal

extension Batch {
    /// Runs one step for several requests at once: each manifest entry
    /// names one of `sessions` (by request id) at its current position.
    /// Rows go in manifest order and must fit in `maxRows`. Returns each
    /// entry's requested logits (as `Session.run`).
    /// A batch serves one caller at a time: steps of its sessions must not
    /// run concurrently.
    public func run(_ manifest: StepManifest, sessions: [Session]) throws -> [[Float]] {
        guard !manifest.entries.isEmpty else { throw ManifestError.empty }
        let byID = Dictionary(sessions.map { ($0.requestID, $0) }, uniquingKeysWith: { a, _ in a })
        guard byID.count == sessions.count else { throw ManifestError.unsupported("two sessions with one request id") }
        guard manifest.tokenCount <= maxRows else {
            throw ManifestError.unsupported("\(manifest.tokenCount) tokens in a step of at most \(maxRows) rows")
        }
        var used = Set<Int>()
        var entries: [Entry] = []
        var row = 0, logitRow = 0
        for e in manifest.entries {
            guard let s = byID[e.requestID] else {
                throw ManifestError.unsupported("request \(e.requestID) has no session here")
            }
            guard used.insert(e.requestID).inserted else {
                throw ManifestError.unsupported("request \(e.requestID) twice in one step")
            }
            guard s.batch === self else { throw ManifestError.unsupported("request \(e.requestID) is in another batch") }
            try s.validate(entry: e)
            let n = e.tokens.count
            let head: Int = switch e.logits { case .none: 0; case .last: 1; case .all: n }
            s.writeInputs(slot: 0, row: row, tokens: e.tokens, startPosition: s.position)
            entries.append(s.stepEntry(row: row, tokens: n, headRows: head, logitRow: logitRow, sample: nil))
            row += n
            logitRow += head
        }
        try finish(try encodeStep(entries, slot: 0))
        let v = model.arch.vocabSize
        let all = logits.floats(count: logitRow * v)
        for e in entries { e.session.stepCount += 1 }
        return entries.map { Array(all[($0.logitRow * v)..<(($0.logitRow + $0.headRows) * v)]) }
    }

    /// One request of `generateGreedy`: a prompt to append to `session`'s
    /// sequence and how many tokens to generate after it.
    public struct Request {
        public let session: Session
        public let prompt: [Int]
        public let maxNewTokens: Int
        public init(session: Session, prompt: [Int], maxNewTokens: Int) {
            self.session = session
            self.prompt = prompt
            self.maxNewTokens = maxNewTokens
        }
    }

    /// Greedy decoding of several sequences in shared steps. Each step
    /// takes one row from every request that is decoding (in request
    /// order, while rows last), then fills the remaining rows with prompt
    /// chunks of requests still prefilling (in request order): a prompt
    /// may run alongside other requests' decode tokens. Steps run one at a
    /// time (no steps queued ahead). `onToken(request, token)` gets every
    /// token as its step completes. Returns each request's tokens, ending
    /// at `maxNewTokens` or a stop token (included), as `Session.generateGreedy`:
    /// afterwards each session's position counts its prompt plus the
    /// generated tokens fed back.
    public func generateGreedy(_ requests: [Request], stopAtEOS: Bool = true, stopTokens: Set<Int> = [],
                               onToken: ((Int, Int) -> Void)? = nil) throws -> [[Int]] {
        let stops = stopTokens.union(stopAtEOS ? Set(model.arch.eosTokenIDs) : [])
        for (i, r) in requests.enumerated() {
            precondition(!r.prompt.isEmpty, "empty prompt")
            precondition(r.session.batch === self, "request \(i): session of another batch")
            precondition(!requests[..<i].contains { $0.session === r.session }, "request \(i): session listed twice")
            let s = r.session
            guard s.position + r.prompt.count + r.maxNewTokens - 1 <= s.maxContext else {
                throw EngineError.contextFull(s.position + r.prompt.count + r.maxNewTokens - 1, s.maxContext)
            }
        }
        var out = [[Int]](repeating: [], count: requests.count)
        var fed = [Int](repeating: 0, count: requests.count)   // prompt tokens run so far
        var done = requests.map { $0.maxNewTokens <= 0 }
        var step = 0
        while done.contains(false) {
            var entries: [Entry] = []
            var sampled: [Int] = []
            var row = 0
            let slot = step % 2, nextSlot = (step + 1) % 2
            func add(_ i: Int, tokens: [Int]) {
                let s = requests[i].session
                let k = out[i].count
                s.writeInputs(slot: slot, row: row, tokens: tokens, startPosition: s.position)
                let last = fed[i] + tokens.count >= requests[i].prompt.count
                entries.append(s.stepEntry(row: row, tokens: tokens.count, headRows: last ? 1 : 0,
                                           logitRow: sampled.count, sample: last ? .init(nextSlot: nextSlot, outIndex: k,
                                                                                          nextRow: row) : nil))
                if last { sampled.append(i) }
                row += tokens.count
            }
            // Decode rows first, then prompt chunks; entries in request order.
            var take = [Int](repeating: 0, count: requests.count)
            var budget = maxRows
            for i in requests.indices where !done[i] && fed[i] == requests[i].prompt.count && budget > 0 {
                take[i] = 1
                budget -= 1
            }
            for i in requests.indices where !done[i] && fed[i] < requests[i].prompt.count && budget > 0 {
                take[i] = min(budget, requests[i].prompt.count - fed[i])
                budget -= take[i]
            }
            for i in requests.indices where take[i] > 0 {
                let p = requests[i].prompt
                if fed[i] < p.count {
                    add(i, tokens: Array(p[fed[i]..<(fed[i] + take[i])]))
                    fed[i] += take[i]
                } else {
                    add(i, tokens: [out[i].last!])
                }
            }
            try finish(try encodeStep(entries, slot: slot))
            for i in sampled {
                let s = requests[i].session
                let tok = Int(s.generated.contents().load(fromByteOffset: out[i].count * 4, as: Int32.self))
                out[i].append(tok)
                onToken?(i, tok)
                if stops.contains(tok) || out[i].count == requests[i].maxNewTokens { done[i] = true }
            }
            step += 1
        }
        for r in requests { r.session.stepCount += 1 }
        return out
    }
}
