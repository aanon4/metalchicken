import Foundation
import Testing
@testable import MetalChicken

/// Pausing and resuming requests: a paused request resumes with exactly
/// its solo tokens (wherever it was paused: prompt chunks, decode,
/// speculative verify steps; greedy, sampled, with logprobs), better
/// priorities pause worse ones at once, equal ones take turns by time
/// slice, nothing is paused when its state cannot be held, and cancelling
/// a paused request frees its state.
@Suite struct PreemptionTests {
    static let chunk = SchedulerTests.chunk, context = SchedulerTests.context

    static func scheduler(_ model: MetalChicken.Model, store: PrefixCache.Config = .init(memoryBytes: 1 << 30, directory: nil),
                          slice: Double? = nil, secondDrafts: Int? = nil, log: SchedulerTests.Log) throws -> Scheduler {
        try Scheduler(model: model,
                      config: .init(maxContext: context, chunkTokens: chunk, maxSessions: 1,
                                    preemption: .init(timeSlice: slice, store: store),
                                    secondDraftMaxDecoding: secondDrafts, decodeStepCosts: [], headDrafts: secondDrafts.map { $0 + 1 },
                                    thirdDraftMaxDecoding: 1),
                      onEvent: { log.record($0) }).scrubbing()
    }

    static let models: [String] = ReferenceHarnessTests.endToEndModels.map(\.name)

    /// One session: a long low-priority request, then after `k` steps a
    /// high-priority one arrives, pauses it, finishes, and the first
    /// resumes. Both get their solo tokens, for every k.
    @Test(arguments: models)
    func betterPriorityPausesAndResumesExactly(_ name: String) throws {
        let model = try PrefixCacheTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let long = SchedulerTests.prompt(ids, 0, 45), short = SchedulerTests.prompt(ids, 3, 7)
        for sampled in [false, true] {
            let params = sampled ? SamplingParams(temperature: 0.9, topK: 40, seed: 11) : nil
            let truthLong = try SchedulerTests.solo(model, long, 10, sampling: params, stopAtEOS: false)
            let truthShort = try SchedulerTests.solo(model, short, 5, sampling: params, stopAtEOS: false)
            // Steps 1-2: prompt chunks; 3-: decode.
            for k in [1, 2, 3, 5, 8] {
                let log = SchedulerTests.Log()
                let s = try Self.scheduler(model, log: log)
                let a = try s.submit(prompt: long, maxNewTokens: 10, sampling: params, stopAtEOS: false,
                                     logprobs: 2, priority: 5)
                for _ in 0..<k { try s.step() }
                let b = try s.submit(prompt: short, maxNewTokens: 5, sampling: params, stopAtEOS: false, priority: 0)
                try s.step()
                #expect(s.pauses == 1 && s.counts.running == 1 && s.lastStep.map(\.request) == [b])
                try s.runUntilIdle()
                #expect(log.tokens[a] == truthLong, "\(name) k \(k) sampled \(sampled)")
                #expect(log.tokens[b] == truthShort)
                #expect(log.finished[a] == .length && log.finished[b] == .length)
                #expect(s.runner.pausedCount == 0 && s.runner.store!.count == 0)
            }
        }
    }

    /// Logprobs of a resumed request are its solo ones.
    @Test func logprobsSurviveAPause() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let long = SchedulerTests.prompt(ids, 0, 30), short = SchedulerTests.prompt(ids, 3, 7)
        func run(pause: Bool) throws -> [[TokenLogprobs]] {
            let log = SchedulerTests.Log()
            let s = try Self.scheduler(model, log: log)
            let a = try s.submit(prompt: long, maxNewTokens: 8, stopAtEOS: false, logprobs: 3, priority: 5)
            for _ in 0..<4 { try s.step() }
            if pause { _ = try s.submit(prompt: short, maxNewTokens: 3, stopAtEOS: false, priority: 0) }
            try s.runUntilIdle()
            #expect(s.pauses == (pause ? 1 : 0))
            return [log.logprobs[a] ?? []]
        }
        #expect(try run(pause: true) == run(pause: false))
    }

    /// Speculative sessions paused around verify steps: same tokens, and
    /// the head's drafts after resuming are solo's (logits hashes).
    @Test(arguments: SchedulerSpeculativeTests.models, [0, 1, 3])
    func speculativePauses(_ name: String, secondDrafts: Int) throws {
        let model = try PrefixCacheTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let long = SchedulerTests.prompt(ids, 0, 25), short = SchedulerTests.prompt(ids, 3, 6)
        let truth = try SchedulerTests.solo(model, long, 14, stopAtEOS: false)
        var plainDrafts: [Int: DraftRecord] = [:]
        for k in [0, 3, 4, 5, 6] {
            let log = SchedulerTests.Log()
            let s = try Self.scheduler(model, secondDrafts: secondDrafts, log: log)
            #expect(s.speculative)
            s.recordDrafts = true
            // Right drafts half the time (accepts and rejects both happen).
            s.draftOverride = { id, out in id == 0 && out.count % (3 + secondDrafts) != 0 && out.count < truth.count ? truth[out.count] : 1 }
            let a = try s.submit(prompt: long, maxNewTokens: 14, stopAtEOS: false, priority: 5)
            if k > 0 {
                for _ in 0..<k { try s.step() }
                _ = try s.submit(prompt: short, maxNewTokens: 3, stopAtEOS: false, priority: 0)
            }
            try s.runUntilIdle()
            #expect(log.tokens[a] == truth, "\(name) k \(k)")
            #expect(s.pauses == (k > 0 ? 1 : 0))
            #expect(s.speculativeStats.accepted > 0 && s.speculativeStats.accepted < s.speculativeStats.drafted)
            #expect(s.verifyLog.contains { $0.drafts > 1 } == (secondDrafts > 0))
            let drafts = s.draftLog[a] ?? [:]
            if k == 0 { plainDrafts = drafts } else {
                // Drafts made after the resume match the unpaused run's.
                for (i, d) in drafts where plainDrafts[i] != nil { #expect(plainDrafts[i] == d, "\(name) k \(k) draft \(i)") }
            }
        }
        #expect(!plainDrafts.isEmpty)
    }

    /// Equal priorities take turns once one has waited a slice and the
    /// other has run one (a scripted clock: one second per step).
    @Test(arguments: models)
    func timeSlicesTakeTurns(_ name: String) throws {
        let model = try PrefixCacheTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let p = [SchedulerTests.prompt(ids, 0, 25), SchedulerTests.prompt(ids, 2, 13), SchedulerTests.prompt(ids, 4, 9)]
        let truth = try p.map { try SchedulerTests.solo(model, $0, 12, stopAtEOS: false) }
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, slice: 3, log: log)
        var clock = 0.0
        s.now = { clock }
        let rs = try p.map { try s.submit(prompt: $0, maxNewTokens: 12, stopAtEOS: false) }
        var order: [Int] = [], runs: [Int] = []
        while try s.step() {
            clock += 1
            if let r = s.lastStep.first?.request {
                if order.last != r { order.append(r); runs.append(0) }
                runs[runs.count - 1] += 1
            }
        }
        for (k, r) in rs.enumerated() { #expect(log.tokens[r] == truth[k], "\(name) request \(k)") }
        // Turns: 0, 1, 2, 0, 1, 2, ..., each a whole slice (3 steps) but
        // the last of each request.
        #expect(Array(order.prefix(4)) == [rs[0], rs[1], rs[2], rs[0]], "\(order)")
        for (k, n) in runs.enumerated() where order[(k + 1)...].contains(order[k]) {
            #expect(n == 3, "turn \(k) of \(order) ran \(n) steps: \(runs)")
        }
        #expect(s.pauses >= 3)
    }

    /// Two sessions: a better arrival pauses the worst running request (of
    /// equal worst ones, the latest arrival), not the better one.
    @Test func worstRunningIsPaused() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        for (pa, pb) in [(5, 3), (3, 5), (4, 4)] {
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, maxSessions: 2,
                                                preemption: .init(timeSlice: nil, store: .init(memoryBytes: 1 << 30, directory: nil))),
                                  onEvent: { log.record($0) }).scrubbing()
            let a = try s.submit(prompt: SchedulerTests.prompt(ids, 0, 20), maxNewTokens: 10, stopAtEOS: false, priority: pa)
            let b = try s.submit(prompt: SchedulerTests.prompt(ids, 1, 20), maxNewTokens: 10, stopAtEOS: false, priority: pb)
            try s.step()
            let c = try s.submit(prompt: SchedulerTests.prompt(ids, 2, 5), maxNewTokens: 3, stopAtEOS: false, priority: 0)
            try s.step()
            let expectPaused = pa > pb ? a : b      // ties: the later arrival
            #expect(s.pauses == 1 && Set(s.lastStep.map(\.request)) == Set([c, expectPaused == a ? b : a]), "\(pa) \(pb)")
            try s.runUntilIdle()
            #expect([a, b, c].allSatisfy { log.finished[$0] == .length })
        }
    }

    /// The store never drops a pinned (paused) state: unpinned entries go
    /// first in memory and on disk, and a pinned one with no disk room
    /// stays in memory over the budget.
    @Test func pinnedStatesAreNeverDropped() throws {
        let mem = try PrefixCache(config: .init(memoryBytes: 150, directory: nil), identity: "t")
        mem.insert(key: [-1, 1], data: Data(repeating: 1, count: 100), pinned: true)
        mem.insert(key: [5, 6], data: Data(repeating: 2, count: 100))
        #expect(mem.inMemory([-1, 1]) && !mem.contains([5, 6]))
        mem.insert(key: [-1, 2], data: Data(repeating: 3, count: 100), pinned: true)
        #expect(mem.inMemory([-1, 1]) && mem.inMemory([-1, 2]) && mem.memoryBytes == 200)
        let dir = PrefixCacheTests.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let disk = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 250), identity: "t")
        disk.insert(key: [-1, 1], data: Data(repeating: 1, count: 100), pinned: true)
        disk.insert(key: [5, 6], data: Data(repeating: 2, count: 100))
        disk.insert(key: [7, 8], data: Data(repeating: 3, count: 100))
        disk.flush()
        #expect(disk.onDisk([-1, 1]) && !disk.contains([5, 6]) && disk.onDisk([7, 8]))
        #expect(try disk.take([-1, 1])?.data == Data(repeating: 1, count: 100))
        // Not room for another pinned state on disk beside the first.
        #expect(disk.canPin(100) && !disk.canPin(200))
    }

    /// Paused states on disk (no memory budget): same tokens.
    @Test func pausedStatesOnDisk() throws {
        let m = ReferenceHarnessTests.endToEndModels.last!
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let dir = PrefixCacheTests.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let long = SchedulerTests.prompt(ids, 0, 45), short = SchedulerTests.prompt(ids, 3, 7)
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, store: .init(memoryBytes: 0, directory: dir, diskBytes: 1 << 30), log: log)
        let a = try s.submit(prompt: long, maxNewTokens: 10, stopAtEOS: false, priority: 1)
        for _ in 0..<4 { try s.step() }
        _ = try s.submit(prompt: short, maxNewTokens: 5, stopAtEOS: false)
        try s.step()
        #expect(s.runner.store!.diskEntryCount == 1)
        try s.runUntilIdle()
        #expect(try log.tokens[a] == SchedulerTests.solo(model, long, 10, stopAtEOS: false))
        #expect(s.pauses == 1 && s.runner.store!.count == 0)
        // A restart does not pick up paused states of an earlier process.
        s.runner.store!.insert(key: [-1, 99], data: Data(repeating: 1, count: 64), pinned: true)
        s.runner.store!.flush()
        let again = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1 << 30),
                                    identity: s.runner.store!.identity)
        #expect(again.count == 0)
    }

    /// No room for the state (no memory budget, no disk): nothing is
    /// paused; the better request waits.
    @Test func noRoomNoPause() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, store: .init(memoryBytes: 0, directory: nil), log: log)
        let a = try s.submit(prompt: SchedulerTests.prompt(ids, 0, 20), maxNewTokens: 6, stopAtEOS: false, priority: 3)
        try s.step()
        let b = try s.submit(prompt: SchedulerTests.prompt(ids, 1, 5), maxNewTokens: 3, stopAtEOS: false)
        try s.step()
        #expect(s.pauses == 0 && s.lastStep.map(\.request) == [a])
        try s.runUntilIdle()
        #expect(log.finished[a] == .length && log.finished[b] == .length)
    }

    /// Cancelling a paused request frees its saved state.
    @Test func cancelWhilePaused() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, log: log)
        let a = try s.submit(prompt: SchedulerTests.prompt(ids, 0, 30), maxNewTokens: 8, stopAtEOS: false, priority: 2)
        try s.step()
        let b = try s.submit(prompt: SchedulerTests.prompt(ids, 1, 5), maxNewTokens: 4, stopAtEOS: false)
        try s.step()
        #expect(s.runner.pausedCount == 1)
        s.cancel(a)
        try s.runUntilIdle()
        #expect(log.finished[a] == .cancelled && log.finished[b] == .length)
        #expect(s.runner.pausedCount == 0 && s.runner.store!.count == 0)
    }

    /// The runner refuses misused pauses and resumes.
    @Test func runnerRefusals() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let r = try StepRunner(model: model, config: .init(maxContext: Self.context, maxRows: 40, maxSessions: 1,
                                                          speculative: false, chunkTokens: Self.chunk,
                                                          pauseStore: .init(memoryBytes: 1 << 20, directory: nil)))
        func refused(_ manifest: StepManifest, _ fragment: String) {
            do { _ = try r.run(manifest); Issue.record("accepted \(manifest)") } catch {
                #expect("\(error)".contains(fragment), "\(error)")
            }
        }
        #expect(try r.reserve())
        refused(StepManifest(step: 0, entries: [], pauses: [1]), "not running")
        _ = try r.run(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3, 4], startPosition: 0, sample: .init())],
                                   starts: [1]))
        refused(StepManifest(step: 1, entries: [], starts: [.init(requestID: 1, resume: true)]), "not paused")
        refused(StepManifest(step: 1, entries: [.init(requestID: 1, tokens: [5], startPosition: 2, sample: .init())],
                             pauses: [1]), "not running")
        // Pause and resume in one manifest (the paused session is reused).
        _ = try r.run(StepManifest(step: 1, entries: [], pauses: [1]))
        #expect(r.pausedCount == 1 && r.running == 0)
        #expect(try r.reserve())   // the freed session, for the resume
        refused(StepManifest(step: 2, entries: [], starts: [1]), "started twice")
        refused(StepManifest(step: 2, entries: [.init(requestID: 1, tokens: [5], startPosition: 2, sample: .init())],
                             starts: [.init(requestID: 1, resume: true)]), "later manifest")
        _ = try r.run(StepManifest(step: 2, entries: [], starts: [.init(requestID: 1, resume: true)]))
        #expect(r.position(of: 1) == 2 && r.pausedCount == 0)
        _ = try r.run(StepManifest(step: 3, entries: [.init(requestID: 1, tokens: [5], startPosition: 2, sample: .init())]))
    }
}
