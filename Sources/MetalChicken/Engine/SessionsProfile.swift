import Foundation
import Metal

/// GPU time per block of a decode step shared by several sessions (one token
/// each, no drafts), for several session counts: which blocks share their
/// weight reads and which cost as much for every further session.
public struct SessionsProfile: CustomStringConvertible, Sendable {
    public struct Step: Sendable {
        public let sessions: Int
        /// GPU and wall time of a whole step, seconds (medians).
        public let gpuSeconds, wallSeconds: Double
        /// Blocks in step order, summed over the layers.
        public let entries: [DecodeProfile.Entry]
    }
    public let steps: [Step]
    /// Cached positions of every session when it was filled.
    public let context: Int

    public var description: String {
        func row(_ name: String, _ v: [Double], _ f: String) -> String {
            name.padding(toLength: 26, withPad: " ", startingAt: 0) + v.map { String(format: f, $0) }.joined()
        }
        guard let first = steps.first, let last = steps.last else { return "no steps" }
        let more = Double(last.sessions - first.sessions)
        var lines = ["decode steps shared by several sessions at context \(context), one token each, no drafts; GPU ms per step",
                     row("sessions", steps.map { Double($0.sessions) }, "%9.0f") + (more > 0 ? "   each further session" : "")]
        func times(_ name: String, _ v: [Double]) -> String {
            let share = more > 0 ? String(format: "   %6.2f (%3.0f%% of the first)", (v.last! - v[0]) / more * 1e3,
                                          v[0] > 0 ? (v.last! - v[0]) / more / v[0] * Double(first.sessions) * 100 : 0) : ""
            return row(name, v.map { $0 * 1e3 }, "%9.2f") + share
        }
        for e in first.entries {
            lines.append(times(e.name, steps.map { s in s.entries.first { $0.name == e.name }?.total ?? 0 }))
        }
        lines.append(times("sum of blocks", steps.map { $0.entries.reduce(0) { $0 + $1.total } }))
        lines.append(times("whole step, GPU", steps.map(\.gpuSeconds)))
        lines.append(times("whole step, wall", steps.map(\.wallSeconds)))
        lines.append(row("tokens per second", steps.map { Double($0.sessions) / $0.wallSeconds }, "%9.1f"))
        return lines.joined(separator: "\n")
    }
}

extension Model {
    /// Profiles decode steps of `counts` sessions (rising), each session on
    /// a text of its own: `prompts` (cut to `context` tokens; default:
    /// scattered token ids), continued with its own greedy tokens, so the
    /// sessions' tokens choose different experts as separate requests do.
    public func profileSessions(_ counts: [Int], context ctxLen: Int = 32, reps: Int = 7,
                                prompts: [[Int]]? = nil) throws -> SessionsProfile {
        precondition(plan.worldSize == 1, "profile on a single-node model")
        precondition(!counts.isEmpty && counts[0] >= 1 && zip(counts, counts.dropFirst()).allSatisfy { $0 < $1 },
                     "session counts must rise from 1 or more")
        precondition(ctxLen >= 1 && reps >= 1, "bad context or reps")
        let most = counts.last!, v = arch.vocabSize
        precondition(prompts.map { $0.count >= most && $0.allSatisfy { $0.count >= ctxLen } } ?? true, "too few prompt tokens")
        let maxContext = ctxLen + counts.count * (reps + 1) + 1
        let batch = try makeBatch(maxRows: max(most, min(ctxLen, 256)), maxContext: maxContext, maxWindow: 1)
        var next: [Int] = []
        let sessions = try (0..<most).map { i in
            let s = try makeSession(maxContext: maxContext, requestID: i, maxWindow: 1, speculative: false, batch: batch)
            let fill = prompts.map { Array($0[i].prefix(ctxLen)) }
                ?? (0..<ctxLen).map { 2 + ($0 * 7919 + i * 104_729) % max(v - 2, 1) }
            next.append(argmax(try s.forward(fill)))
            return s
        }
        /// The next step of the first `n` sessions, its inputs written.
        func entries(_ n: Int) -> [Batch.Entry] {
            (0..<n).map { i in
                sessions[i].writeInputs(slot: 0, row: i, tokens: [next[i]], startPosition: sessions[i].position)
                return sessions[i].stepEntry(row: i, tokens: 1, headRows: 1, logitRow: i, sample: nil)
            }
        }
        func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }

        let steps = try counts.map { n in
            var gpu: [Double] = [], wall: [Double] = []
            for rep in 0...reps {
                let t0 = Date()
                let s = try batch.encodeStep(entries(n), slot: 0)
                try batch.finish(s)
                if rep > 0 {   // the first is a warm-up
                    wall.append(Date().timeIntervalSince(t0))
                    gpu.append(s.buffers.reduce(0) { $0 + $1.gpuEndTime - $1.gpuStartTime })
                }
                let logits = batch.logits.contents().bindMemory(to: Float.self, capacity: n * v)
                for i in 0..<n { next[i] = argmax(Array(UnsafeBufferPointer(start: logits + i * v, count: v))) }
            }
            // The blocks of one more step (its sessions do not advance), in
            // step order for every count: which experts a layer's tokens
            // choose, and so how many they share, depends on its input.
            let e = try profileItems(batch.buildSegments(entries(n), slot: 0), tokens: n, stepOrder: true, reps: reps)
            return SessionsProfile.Step(sessions: n, gpuSeconds: median(gpu), wallSeconds: median(wall), entries: e)
        }
        return SessionsProfile(steps: steps, context: ctxLen)
    }
}
