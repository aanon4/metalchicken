import Foundation
import Testing
@testable import MetalChicken

/// Sessions start small and grow with their requests: same tokens, and when
/// the Mac's memory runs out others are paused or waited for before a
/// request ends early.
@Suite struct GrowingSessionsTests {
    static let context = 256

    static func solo(_ model: MetalChicken.Model, _ prompt: [Int], _ n: Int, _ sampling: SamplingParams? = nil) throws -> [Int] {
        try model.makeSession(maxContext: context, maxChunk: 20)
            .generate(prompt: prompt, maxNewTokens: n, sampling: sampling, stopAtEOS: false)
    }

    /// Every model, two requests growing from 64 positions to 256 with drafts
    /// kept and dropped on the way, sessions reused (and filled with junk
    /// between requests): the tokens of a session of full size.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func sameTokens(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let prompts = [5, 70, 33].enumerated().map { SchedulerTests.prompt(ids, $0.offset, $0.element) }
        let news = [200, 150, 100]
        let truth = try prompts.indices.map { try Self.solo(model, prompts[$0], news[$0], SchedulerTests.sampling($0, true)) }
        var c = Scheduler.Config(maxContext: Self.context, chunkTokens: 20, maxSessions: 2, decodeStepCosts: [])
        c.growBy = 64
        let log = SchedulerTests.Log()
        let s = try Scheduler(model: model, config: c, onEvent: { log.record($0) }).scrubbing()
        s.runner.encodesAheadAlways = true
        s.draftOverride = { id, out in out.count % 4 != 0 && out.count < truth[id].count ? truth[id][out.count] : 1 }
        for i in prompts.indices {
            _ = try s.submit(prompt: prompts[i], maxNewTokens: news[i], sampling: SchedulerTests.sampling(i, true), stopAtEOS: false)
        }
        try s.step()
        #expect(s.runner.capacities == [128, 192], "\(s.runner.capacities)")
        try s.runUntilIdle()
        for i in prompts.indices { #expect(log.tokens[i] == truth[i], "\(m.name) request \(i)") }
        #expect(s.runner.grown >= 3 && s.runner.capacities.max() == 256)
    }

    static let gb = 1_000_000_000
    /// A scheduler on a Mac with `room` GB free, where a session takes 1 GB
    /// and 1 GB more per 64 positions.
    static func scheduler(_ model: MetalChicken.Model, room: Int, pausing: Bool, log: SchedulerTests.Log) throws -> Scheduler {
        var c = Scheduler.Config(maxContext: context, chunkTokens: 20, speculative: false, decodeStepCosts: [])
        c.growBy = 64
        if pausing { c.preemption = .init(timeSlice: nil, store: .init(memoryBytes: 1 << 30, directory: nil)) }
        c.memory = SystemMemory(physicalBytes: 100 * gb, wiredBytes: { 93_750_000_000 - room * gb })
        c.memory.ignoreBelow = 0
        c.sessionBytes = gb
        c.positionBytes = gb / 64
        return try Scheduler(model: model, config: c, onEvent: { log.record($0) }).scrubbing()
    }
    static func load() throws -> (MetalChicken.Model, [Int]) {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == "synthetic-qwen4" }!
        return (try SchedulerTests.model(m), try ReferenceFixture(m.name).inputIDs)
    }

    /// Room for 7 GB. Two that both grow to 5: the later one is paused. Without
    /// pausing, the first waits at 4 GB until a later one of 3 ends. All get
    /// all their tokens.
    @Test(arguments: [true, false]) func othersMakeRoom(pausing: Bool) throws {
        let (model, ids) = try Self.load()
        let prompts = (0..<2).map { SchedulerTests.prompt(ids, $0, 10 + $0) }
        let news = [230, pausing ? 230 : 100]
        let truth = try prompts.indices.map { try Self.solo(model, prompts[$0], news[$0]) }
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, room: 7, pausing: pausing, log: log)
        _ = try s.submit(prompt: prompts[0], maxNewTokens: news[0], stopAtEOS: false)
        if !pausing { for _ in 0..<120 { try s.step() } }
        _ = try s.submit(prompt: prompts[1], maxNewTokens: news[1], stopAtEOS: false)
        var alone = 0, both = 0
        while try s.step() {
            if s.lastStep.count == 2 { both += 1 } else if s.counts.running + s.counts.waiting == 2 { alone += 1 }
            #expect(s.runner.capacities.reduce(0) { $0 + 1 + $1 / 64 } <= 7)
        }
        #expect(both > 50 && alone > 20, "\(both) \(alone)")
        #expect((s.pauses > 0) == pausing)
        for i in prompts.indices {
            #expect(log.tokens[i] == truth[i], "request \(i)")
            #expect(log.finished[i] == .length)
        }
    }

    /// The better priority runs in every step, though the other needs memory first.
    @Test func betterPriorityGrows() throws {
        let (model, ids) = try Self.load()
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, room: 7, pausing: true, log: log)
        var order: [Int] = []
        for i in 0..<2 {
            _ = try s.submit(prompt: SchedulerTests.prompt(ids, i, 110 - 100 * i), maxNewTokens: 140, stopAtEOS: false, priority: 1 - i)
        }
        while try s.step() {
            if !order.contains(1) { #expect(s.lastStep.contains { $0.request == 1 }) }
            for i in 0..<2 where log.finished[i] != nil && !order.contains(i) { order.append(i) }
        }
        #expect(order == [1, 0] && log.tokens[0]?.count == 140 && log.tokens[1]?.count == 140)
    }

    /// No room even alone: it ends with what it has, one whose prompt does
    /// not fit ends at once, and the rest go on.
    @Test(arguments: [true, false]) func endsWithoutMemory(pausing: Bool) throws {
        let (model, ids) = try Self.load()
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, room: 3, pausing: pausing, log: log)
        let long = SchedulerTests.prompt(ids, 0, 10), short = SchedulerTests.prompt(ids, 1, 12)
        let a = try s.submit(prompt: long, maxNewTokens: 200, stopAtEOS: false)
        let b = try s.submit(prompt: SchedulerTests.prompt(ids, 2, 180), maxNewTokens: 5, stopAtEOS: false)
        let c = try s.submit(prompt: short, maxNewTokens: 20, stopAtEOS: false)
        try s.runUntilIdle()
        let truth = try Self.solo(model, long, 200), got = log.tokens[a] ?? []
        #expect(log.finished[a] == .outOfMemory && got.count > 100 && got.count < 128 && got == Array(truth.prefix(got.count)))
        #expect(log.finished[b] == .outOfMemory && log.tokens[b] == nil)
        #expect(try log.finished[c] == .length && log.tokens[c] == Self.solo(model, short, 20))
        #expect(s.counts == (0, 0))
    }

    /// Memory held by a session no request uses goes to those that need it.
    @Test func freeSessionsShrink() throws {
        let (model, ids) = try Self.load()
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, room: 6, pausing: false, log: log)
        _ = try s.submit(prompt: SchedulerTests.prompt(ids, 0, 10), maxNewTokens: 230, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.runner.capacities == [256])
        for i in 1...3 { _ = try s.submit(prompt: SchedulerTests.prompt(ids, i, 10), maxNewTokens: 30, stopAtEOS: false) }
        try s.step()
        #expect(s.counts.running == 3 && s.runner.capacities == [64, 64, 64])
        try s.runUntilIdle()
        #expect((0...3).allSatisfy { log.finished[$0] == .length })
    }

    /// Three free sessions hold 6 of 6 GB, 1 GB each whatever their size:
    /// they are let go for a request that needs 5 alone.
    @Test func freeSessionsAreLetGo() throws {
        let (model, ids) = try Self.load()
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, room: 6, pausing: false, log: log)
        for i in 0..<3 { _ = try s.submit(prompt: SchedulerTests.prompt(ids, i, 10), maxNewTokens: 30, stopAtEOS: false) }
        try s.runUntilIdle()
        #expect(s.runner.capacities == [64, 64, 64])
        let prompt = SchedulerTests.prompt(ids, 3, 10)
        let long = try s.submit(prompt: prompt, maxNewTokens: 230, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.runner.capacities == [256] && log.finished[long] == .length)
        #expect(try log.tokens[long] == Self.solo(model, prompt, 230))
    }

    /// Long conversations take longer turns.
    @Test func turnsFollowTheStateSize() {
        #expect(Scheduler.turn(slice: 2, stateBytes: 1_000_000) == 2)
        #expect(abs(Scheduler.turn(slice: 2, stateBytes: 600_000_000) - 8) < 1e-9)
    }

    /// A client is told: 503, or an error event once a stream has begun.
    @Test func serverSaysSo() async throws {
        let (model, ids) = try Self.load()
        let config = try Self.scheduler(model, room: 3, pausing: true, log: .init()).config
        let server = try CompletionServer(backend: { try Scheduler(model: model, config: config, onEvent: $0) },
                                          tokenizer: CompletionServerTests.ByteTokenizer(), chatTemplate: nil,
                                          config: .init(host: "127.0.0.1", port: 0, modelName: "m"))
        try server.start()
        let thread = Thread { try? server.run() }
        thread.start()
        defer { server.stop() }
        for stream in [false, true] {
            let (code, data) = try await CompletionServerTests.post("http://127.0.0.1:\(server.port)", [
                "prompt": SchedulerTests.prompt(ids, 0, 10), "max_tokens": 200, "ignore_eos": true, "stream": stream])
            #expect(code == (stream ? 200 : 503))
            #expect(String(decoding: data, as: UTF8.self).contains("not enough free memory on this Mac to continue after"))
        }
    }
}
