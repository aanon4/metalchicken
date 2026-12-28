import Foundation

/// How often a request's drafts are right: running averages, of first drafts
/// and of second ones given a right first. Every draft made is scored against
/// the token that came, checked in a step or not, so a request whose drafts
/// were not worth checking can earn it back.
struct DraftHistory {
    private(set) var first = 0.7, second = 0.7
    /// Drafts whose tokens have not come yet: the token's index, the draft
    /// and, for a second one, the first it follows.
    private var pending: [(index: Int, token: Int, after: Int?)] = []

    /// Drafts of the tokens after `out`.
    mutating func made(_ drafts: [Int], after out: Int) {
        for (j, t) in drafts.enumerated() { pending.append((out + j, t, j == 0 ? nil : drafts[j - 1])) }
    }

    mutating func score(_ out: [Int]) {
        for p in pending where p.index < out.count {
            let x = out[p.index] == p.token ? 1.0 : 0
            if let after = p.after {
                if out[p.index - 1] == after { second += 0.1 * (x - second) }
            } else {
                first += 0.1 * (x - first)
            }
        }
        pending.removeAll { $0.index < out.count }
    }
}

/// Which drafts to check in a step. A checked draft is one more row for every
/// request of the step to wait for, and a token more if it is right.
enum DraftPlanner {
    /// What checking a request's first and second draft adds to the log of
    /// its expected tokens per step, given the chances of a right first
    /// draft and of a right second after it. The second always adds less.
    static func gains(first: Double, second: Double) -> [Double] {
        [log(1 + first), log(1 + first * second / (1 + first))]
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
        overall += 0.1 * (x - overall)
        ratio[rows - 1] = now + 0.1 * (x - now)
    }
}
