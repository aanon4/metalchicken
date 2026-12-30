import Foundation
import Testing
@testable import MetalChicken

/// The last layer's FFN runs only for the rows whose logits are asked for
/// (`Batch.headRuns`): with the kernels, so the bits, they get among all rows.
@Suite struct LastLayerTests {
    /// Row counts low enough that the fixtures' short chunks take the prompt kernels.
    static func load(_ m: ReferenceHarnessTests.Model, tensor: Bool) throws -> MetalChicken.Model {
        var t = tensor ? KernelTuning.builtIn(for: try MetalContext.accurate().info) : KernelTuning.defaults
        t.numerics.matmulMinRows = 9
        t.numerics.batchedExpertMinTokens = 9
        t.numerics.batchedExpertMinTokensFP4 = 9
        t.numerics.tensorLinearMinWork = 1024
        t.numerics.tensorLinearMinWorkWide = 1024
        return try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
    }

    /// Chunks without logits, one row's, several rows' and all rows', beside
    /// sessions that decode one or two tokens.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [false, true])
    func sameBits(_ m: ReferenceHarnessTests.Model, tensor: Bool) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.load(m, tensor: tensor)
        func logits(_ short: Bool) throws -> [[UInt32]] {
            let batch = try model.makeBatch(maxContext: 128)
            batch.shortensLastLayer = short
            let s = try (0..<4).map { try model.makeSession(maxContext: 128, requestID: $0, maxWindow: 1, speculative: false, batch: batch) }
            var out: [[UInt32]] = []
            func step(_ entries: [(Int, Int, StepManifest.Entry.Logits)]) throws {
                let rows = entries.map { e -> StepManifest.Entry in
                    let at = s[e.0].position, tokens = (0..<e.1).map { (at + $0) * 17 % 190 + e.0 + 2 }
                    return .init(requestID: e.0, tokens: tokens, startPosition: at, logits: e.2)
                }
                let manifest = StepManifest(step: out.count, entries: rows)
                out += try batch.run(manifest, sessions: entries.map { s[$0.0] }).map { $0.map(\.bitPattern) }
            }
            try step([(0, 20, .none)])
            try step([(0, 20, .last), (1, 3, .all), (2, 1, .last)])
            try step([(2, 2, .all), (0, 1, .last), (1, 25, .none), (3, 24, .last)])
            try step([(1, 1, .last), (3, 2, .last), (0, 33, .all)])
            try step([(0, 1, .last), (1, 1, .last), (2, 1, .last), (3, 1, .last)])
            return out
        }
        #expect(try logits(true) == logits(false), "\(m.name)")
    }

    /// Which rows are left, and that sessions with an MTP cache keep all.
    @Test func rowsLeft() throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == "synthetic-qwen4" }!
        let model = try Self.load(m, tensor: false), batch = try model.makeBatch(maxContext: 128)
        func rows(_ shape: [(tokens: Int, heads: Int)], speculative: Bool = false) throws -> [[Int]]? {
            var row = 0, logit = 0
            let es = try shape.map { s in
                defer { row += s.tokens; logit += s.heads }
                return Batch.Entry(session: try model.makeSession(maxContext: 128, maxWindow: 1, speculative: speculative, batch: batch), row: row,
                                   tokens: s.tokens, start: 0, headRows: s.heads, logitRow: logit, sample: nil, from: 0, to: 1, mid: nil)
            }
            return batch.headRuns(es, batch.runs(es))?.map { [$0.row0, $0.tokens] }
        }
        #expect(try rows([(1, 1), (2, 2)]) == nil)
        #expect(try rows([(20, 0)]) == [])
        #expect(try rows([(1, 1), (2, 2), (20, 1), (20, 0), (20, 20), (20, 2)]) == [[0, 3], [22, 1], [43, 20], [81, 2]])
        #expect(try rows([(20, 1)], speculative: true) == nil)
    }
}
