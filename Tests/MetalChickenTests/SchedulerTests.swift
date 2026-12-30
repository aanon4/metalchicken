import Foundation
import Testing
@testable import MetalChicken

/// The scheduler gives every request exactly its solo tokens (fixed chunk
/// boundaries + batched steps with solo bits), whatever arrives when.
@Suite struct SchedulerTests {
    static let chunk = 20, context = 64

    static func model(_ m: ReferenceHarnessTests.Model) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
    }

    static func prompt(_ ids: [Int], _ i: Int, _ length: Int) -> [Int] {
        (0..<length).map { ids[($0 * 7 + 3 * i) % ids.count] }
    }

    /// Solo generation on a fresh session cutting prompts at `chunk`.
    static func solo(_ model: MetalChicken.Model, _ prompt: [Int], _ maxNew: Int, sampling: SamplingParams? = nil,
                     stopAtEOS: Bool = true, stopTokens: Set<Int> = []) throws -> [Int] {
        let s = try model.makeSession(maxContext: context, maxChunk: chunk)
        return try s.generate(prompt: prompt, maxNewTokens: maxNew, sampling: sampling, stopAtEOS: stopAtEOS,
                              stopTokens: stopTokens)
    }

    /// Sampling settings for request i when sampling (odd requests stay greedy).
    static func sampling(_ i: Int, _ sampled: Bool) -> SamplingParams? {
        guard sampled, i % 2 == 0 else { return nil }
        return [SamplingParams(temperature: 1, seed: 7), .init(temperature: 0.8, topK: 20, seed: 8),
                .init(temperature: 1.2, topP: 0.9, seed: 9)][i / 2 % 3]
    }

    final class Log: @unchecked Sendable {
        var tokens: [Int: [Int]] = [:]
        var logprobs: [Int: [TokenLogprobs]] = [:]
        var finished: [Int: Scheduler.FinishReason] = [:]
        func record(_ e: Scheduler.Event) {
            switch e {
            case .token(let r, let t, let lp):
                tokens[r, default: []].append(t)
                if let lp { logprobs[r, default: []].append(lp) }
            case .finished(let r, let why):
                #expect(finished[r] == nil, "request \(r) finished twice")
                finished[r] = why
            }
        }
    }

    /// Requests arriving over time, more than there are sessions, prompts
    /// longer than a chunk, greedy or sampled: each gets its solo tokens;
    /// steps stay within their rows, prompt chunks start at multiples of the
    /// chunk size, and no more requests run than sessions.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [false, true])
    func arrivalsMatchSolo(_ m: ReferenceHarnessTests.Model, sampled: Bool) throws {
        let model = try Self.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let lengths = [45, 7, 30, 12, 21, 3], maxNew = [6, 9, 4, 8, 5, 7]
        let arrivals = [0, 0, 2, 2, 5, 5]   // step before which each is submitted
        let prompts = lengths.indices.map { Self.prompt(ids, $0, lengths[$0]) }
        let log = Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 24,
                                                maxSessions: 3),
                                  onEvent: log.record)
        var requestOf: [Int: Int] = [:]   // scheduler id -> index
        var fed = [Int](repeating: 0, count: prompts.count)
        var step = 0
        repeat {
            for i in prompts.indices where arrivals[i] == step {
                requestOf[try sched.submit(prompt: prompts[i], maxNewTokens: maxNew[i],
                                           sampling: Self.sampling(i, sampled))] = i
            }
            let worked = try sched.step()
            if worked {
                #expect(sched.lastStep.reduce(0) { $0 + $1.tokens } <= 24)
                #expect(sched.lastStep.count <= 3)
                for (id, n) in sched.lastStep {
                    let i = requestOf[id]!
                    guard fed[i] < prompts[i].count else { #expect(n == 1 || sched.runner.verifies && n <= sched.runner.maxVerifyTokens); continue }
                    #expect(fed[i] % Self.chunk == 0, "request \(i): chunk starts at \(fed[i])")
                    fed[i] += n
                }
            }
            step += 1
        } while sched.counts != (0, 0) || step <= arrivals.max()!
        for (id, i) in requestOf {
            let alone = try Self.solo(model, prompts[i], maxNew[i], sampling: Self.sampling(i, sampled))
            #expect(log.tokens[id] == alone, "\(m.name) request \(i)")
            let stopped = alone.count < maxNew[i] || Set(model.arch.eosTokenIDs).contains(alone.last!)
            #expect(log.finished[id] == (stopped ? .stop : .length), "\(m.name) request \(i)")
        }
    }

    /// Cancelling a running request frees its session for a waiting one
    /// (reset: it gets its solo tokens); cancelling a waiting request ends
    /// it at once; the others are unaffected.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func cancellation(_ m: ReferenceHarnessTests.Model) throws {
        let model = try Self.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let prompts = (0..<4).map { Self.prompt(ids, $0, 9 + 4 * $0) }
        let log = Log()
        let sched = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk,
                                                              maxSessions: 2),
                                  onEvent: log.record)
        let a = try sched.submit(prompt: prompts[0], maxNewTokens: 20, stopAtEOS: false)
        let b = try sched.submit(prompt: prompts[1], maxNewTokens: 10, stopAtEOS: false)
        let c = try sched.submit(prompt: prompts[2], maxNewTokens: 8, stopAtEOS: false)
        let d = try sched.submit(prompt: prompts[3], maxNewTokens: 8, stopAtEOS: false)
        for _ in 0..<3 { try sched.step() }
        #expect(sched.counts == (2, 2))
        sched.cancel(a)
        sched.cancel(d)
        try sched.runUntilIdle()
        #expect(log.finished[a] == .cancelled && log.finished[d] == .cancelled)
        #expect(log.tokens[d] == nil)
        let soloA = try Self.solo(model, prompts[0], 20, stopAtEOS: false)
        #expect(log.tokens[a] == Array(soloA.prefix(3)), "\(m.name) cancelled request's tokens")
        #expect(log.tokens[b] == (try Self.solo(model, prompts[1], 10, stopAtEOS: false)), "\(m.name) b")
        #expect(log.tokens[c] == (try Self.solo(model, prompts[2], 8, stopAtEOS: false)), "\(m.name) c")
        #expect(log.finished[b] == .length && log.finished[c] == .length)
    }

    /// Prompts arriving together may fill a step with more rows than one
    /// sequence's context (chunk + 32 > maxContext).
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func stepsLongerThanTheContext(_ m: ReferenceHarnessTests.Model) throws {
        let model = try Self.model(m), context = 24
        let ids = try ReferenceFixture(m.name).inputIDs
        let prompts = (0..<4).map { Self.prompt(ids, $0, 15) }
        let log = Log()
        let sched = try Scheduler(model: model, config: .init(maxContext: context, chunkTokens: Self.chunk, maxSessions: 4),
                                  onEvent: log.record)
        let requests = try prompts.map { try sched.submit(prompt: $0, maxNewTokens: 5) }
        #expect(try sched.step())
        #expect(sched.lastStep.reduce(0) { $0 + $1.tokens } > context, "the step must hold more rows than a context")
        try sched.runUntilIdle()
        for (r, p) in zip(requests, prompts) {
            let solo = try model.makeSession(maxContext: context, maxChunk: Self.chunk).generate(prompt: p, maxNewTokens: 5, sampling: nil)
            #expect(log.tokens[r] == solo)
        }
    }

    /// Requests submitted from another thread while steps run all finish
    /// with their solo tokens.
    @Test func submitWhileStepping() throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == Qwen4ReferenceTests.name }!
        let model = try Self.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let prompts = (0..<6).map { Self.prompt(ids, $0, 5 + 3 * $0) }
        let log = Log()
        let logLock = NSLock()
        let sched = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk,
                                                              maxSessions: 3),
                                  onEvent: { e in logLock.lock(); log.record(e); logLock.unlock() })
        final class IDs: @unchecked Sendable { var map: [Int: Int] = [:]; let lock = NSLock() }
        let got = IDs()
        let submitted = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            for (i, p) in prompts.enumerated() {
                let id = try! sched.submit(prompt: p, maxNewTokens: 6, stopAtEOS: false)
                got.lock.lock(); got.map[id] = i; got.lock.unlock()
                usleep(2000)
            }
            submitted.signal()
        }
        var done = false
        while !done {
            if try !sched.step() {
                if submitted.wait(timeout: .now()) == .success { done = sched.counts == (0, 0); submitted.signal() }
                else { usleep(500) }
            }
        }
        for (id, i) in got.map {
            #expect(log.tokens[id] == (try Self.solo(model, prompts[i], 6, stopAtEOS: false)), "request \(i)")
            #expect(log.finished[id] == .length)
        }
        #expect(got.map.count == prompts.count)
    }

    /// A request's own stop tokens end it after the first one (included).
    @Test func stopTokens() throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == Qwen4ReferenceTests.name }!
        let model = try Self.model(m)
        let p = Self.prompt(try ReferenceFixture(m.name).inputIDs, 1, 11)
        let free = try Self.solo(model, p, 12, stopAtEOS: false)
        let stop = free[4]
        let expected = Array(free.prefix(through: free.firstIndex(of: stop)!))
        let log = Log()
        let sched = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk),
                                  onEvent: log.record)
        let id = try sched.submit(prompt: p, maxNewTokens: 12, stopAtEOS: false, stopTokens: [stop])
        try sched.runUntilIdle()
        #expect(log.tokens[id] == expected)
        #expect(log.finished[id] == .stop)
        #expect(!(try sched.step()))
    }

    /// A request that cannot fit in a session is refused at submit.
    @Test func refusesTooLong() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try Self.model(m)
        let sched = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk),
                                  onEvent: { _ in })
        #expect(throws: EngineError.self) {
            _ = try sched.submit(prompt: [Int](repeating: 1, count: 60), maxNewTokens: 6)
        }
        _ = try sched.submit(prompt: [Int](repeating: 1, count: 60), maxNewTokens: 5)
    }

    /// Without a chunk size the chip's applies, never past the context.
    @Test func chunkDefaultsToTheChips() throws {
        var t = KernelTuning.defaults
        t.numerics.serveChunk = 24
        let model = try MetalChicken.Model(directory: TestPaths.syntheticModel, context: MetalContext(tuning: t))
        func chunk(_ n: Int?, context: Int) throws -> Int {
            try Scheduler(model: model, config: .init(maxContext: context, chunkTokens: n, maxSessions: 1)) { _ in }.chunkTokens
        }
        #expect(try chunk(nil, context: 64) == 24 && chunk(nil, context: 16) == 16 && chunk(8, context: 64) == 8)
    }
}
