import Foundation

/// A request's drafts whose tokens have not come yet, to be scored against
/// them, checked in a step or not.
struct PendingDrafts {
    /// The token's index, the draft, those it follows, and the head's probability.
    private var pending: [(index: Int, token: Int, after: ArraySlice<Int>, confidence: Double)] = []

    /// Drafts of the tokens after `out`.
    mutating func made(_ drafts: [Int], confidence: [Double], after out: Int) {
        for (j, (t, c)) in zip(drafts, confidence).enumerated() {
            pending.append((out + j, t, drafts[..<j], c))
        }
    }

    /// Calls `scored` for each draft whose token is in `out`, once, with how
    /// many drafts it follows: only where all of those were right.
    mutating func score(_ out: [Int], _ scored: (_ confidence: Double, _ right: Bool, _ depth: Int) -> Void) {
        for p in pending where p.index < out.count && out[(p.index - p.after.count)..<p.index] == p.after {
            scored(p.confidence, out[p.index] == p.token, p.after.count)
        }
        pending.removeAll { $0.index < out.count }
    }
}

/// The chance that a draft is right, from the head's probability for it. The
/// head is too sure of itself in the middle, more so the further it drafts, so
/// its numbers are corrected by how recent drafts of like probability did,
/// over all requests; greedy and sampled ones apart, and first, second and
/// later ones.
struct DraftConfidence {
    static let edges = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    private struct Bin { var right = 0.0, seen = 0.0 }
    private var bins = [Bin](repeating: Bin(), count: 6 * (edges.count + 1))

    /// `depth`: how many drafts it follows.
    private static func bin(_ p: Double, depth: Int, sampled: Bool) -> Int {
        (2 * min(depth, 2) + (sampled ? 1 : 0)) * (edges.count + 1) + (edges.firstIndex { p < $0 } ?? edges.count)
    }

    /// Given that those before it are right.
    func chance(_ p: Double, depth: Int, sampled: Bool) -> Double {
        let b = bins[Self.bin(p, depth: depth, sampled: sampled)]
        return min(0.99, max(0.01, (b.right + 4 * p) / (b.seen + 4)))   // the head's word counts as 4 drafts
    }

    mutating func add(_ p: Double, right: Bool, depth: Int, sampled: Bool) {
        let i = Self.bin(p, depth: depth, sampled: sampled)
        bins[i].right += right ? 1 : 0
        bins[i].seen += 1
        if bins[i].seen >= 400 { bins[i].right /= 2; bins[i].seen /= 2 }   // recent ones count more
    }

    /// The least probability from which a first draft is likely enough right
    /// (0.8) for a second to be worth making.
    func secondFrom(sampled: Bool) -> Double {
        ([0] + Self.edges).first { chance($0, depth: 0, sampled: sampled) >= 0.8 } ?? Self.edges.last!
    }
}

/// Which drafts to check in a step. A checked draft is one more row for every
/// request of the step to wait for, and a token more if it is right.
enum DraftPlanner {
    /// What checking each of a request's drafts adds to the log of its
    /// expected tokens per step, given the chance of each being right after
    /// right ones before it. Each adds less than the one before.
    static func gains(_ chances: [Double]) -> [Double] {
        var expected = 1.0, right = 1.0
        return chances.map {
            right *= $0
            defer { expected += right }
            return log(1 + right / expected)
        }
    }

    /// How many of the drafts with these `gains` (largest first) to check in
    /// a step of `rows` rows without them: the most of the sum, over
    /// `requests` requests, of the logs of their expected speeds. So a
    /// request made 20% slower weighs as much as another made 25% faster:
    /// no request is starved for a slightly better total. No `costs`: all.
    static func count(_ gains: [Double], rows: Int, requests: Int, costs: [Double]) -> Int {
        guard !costs.isEmpty else { return gains.count }
        func cost(_ r: Int) -> Double {
            r <= costs.count ? costs[r - 1] : costs.last! * Double(r) / Double(costs.count)
        }
        let plain = cost(max(1, rows))
        var best = 0, sum = 0.0, most = 1e-9
        for (k, g) in gains.enumerated() {
            sum += g
            let x = sum - Double(requests) * log(cost(rows + k + 1) / plain)
            if x > most { (best, most) = (k + 1, x) }
        }
        return best
    }
}

/// Step times by rows, for the loaded model on this machine: measured once
/// (`StepRunner.measureStepTimes`: rows are cheap within a block of the
/// kernels and dear past it, and where depends on the GPU, the model and its
/// format), then corrected by every decode step that runs.
struct StepCosts {
    private let measured: [Double]
    /// Recent over measured time, of all steps and by rows (nil: none yet).
    private var overall = 1.0
    private var ratio: [Double?]
    private var seen = 0
    /// Steps run much faster than the times said: they were measured while
    /// the machine was busy, and are not worth remembering.
    var measuredTooSlow: Bool { seen >= 50 && overall < 0.7 }

    init(_ measured: [Double]) {
        self.measured = measured
        ratio = Array(repeating: nil, count: measured.count)
    }

    /// Row counts not seen since follow the trend of the others.
    var values: [Double] { zip(measured, ratio).map { $0 * ($1 ?? overall) } }

    mutating func observe(rows: Int, time: Double) {
        guard rows >= 1, rows <= measured.count else { return }
        let x = time / measured[rows - 1], now = ratio[rows - 1] ?? overall
        guard x > 0, x < 3 * now else { return }          // paging, another program
        seen += 1
        overall += 0.1 * (x - overall)
        ratio[rows - 1] = now + 0.1 * (x - now)
    }
}
