import Foundation
import Testing
@testable import MetalChicken

/// Models are refused when the whole Mac is short of memory: at load, while
/// locking, and when a server that went idle would lock its weights again.
@Suite(.serialized) struct SystemMemoryTests {
    typealias S = CompletionServerTests

    /// A Mac of 100 GB with `gb` wired.
    final class Fake: @unchecked Sendable {
        private let lock = NSLock()
        private var wired: Int, reads = 0
        /// Wired bytes from read number `after` on.
        private var later: (after: Int, bytes: Int)?
        init(_ gb: Int, then: (after: Int, gb: Int)? = nil) {
            wired = gb * 1_000_000_000
            later = then.map { ($0.after, $0.gb * 1_000_000_000) }
        }
        var count: Int { lock.withLock { reads } }
        func set(_ gb: Int) { lock.withLock { wired = gb * 1_000_000_000; later = nil } }
        func read() -> Int {
            lock.withLock {
                reads += 1
                if let l = later, reads > l.after { return l.bytes }
                return wired
            }
        }
        /// Counts even the tiny test models.
        var memory: SystemMemory {
            var m = SystemMemory(physicalBytes: 100_000_000_000, wiredBytes: { self.read() })
            m.ignoreBelow = 0
            return m
        }
    }

    static let model = TestPaths.fixtures.appendingPathComponent("models/synthetic-mla")

    @Test func limits() throws {
        var m = Fake(60).memory
        // 6.25 GB (1/16) stay free.
        #expect(m.shortage(adding: 33_750_000_000) == nil)
        let why = try #require(m.shortage(adding: 33_750_000_001))
        #expect(why.contains("33.8 GB more") && why.contains("60.0 GB of this Mac's 100.0 GB"))
        m.ignoreBelow = 40_000_000_000
        #expect(m.shortage(adding: 39_000_000_000) == nil)
        #expect(SystemMemory(physicalBytes: 38_654_705_664, wiredBytes: { nil }).reservedBytes == 6_000_000_000)
        #expect(SystemMemory(physicalBytes: 1, wiredBytes: { nil }).shortage(adding: 1 << 40) == nil)
        // The panic of 2026-12-28: Qwen4 beside the app's copy; alone it fits.
        let mac = { (w: Int) in SystemMemory(physicalBytes: 38_654_705_664, wiredBytes: { w }) }
        #expect(mac(23_800_000_000).shortage(adding: 21_600_000_000) != nil)
        #expect(mac(1_600_000_000).shortage(adding: 24_400_000_000) == nil)
    }

    @Test func waitsForMemoryToBeReleased() {
        #expect(Fake(99, then: (after: 3, gb: 10)).memory.shortage(adding: 1_000_000_000, waiting: 5) == nil)
        #expect(Fake(99).memory.shortage(adding: 1_000_000_000, waiting: 0.2) != nil)
    }

    @Test func readsThisMac() throws {
        let w = try #require(SystemMemory.current.wiredBytes())
        #expect(w > 100_000_000 && w < SystemMemory.current.physicalBytes)
    }

    @Test func loadIsRefused() throws {
        #expect(throws: MetalChickenError.self) {
            _ = try MetalChicken.Model(directory: Self.model, context: MetalContext(), memory: Fake(99).memory)
        }
        _ = try MetalChicken.Model(directory: Self.model, context: MetalContext(), memory: Fake(10).memory)
    }

    /// Memory taken between the check at load and the lock.
    @Test func lockingStops() throws {
        let fake = Fake(10)
        let m = try MetalChicken.Model(directory: Self.model, context: MetalContext(), memory: fake.memory)
        fake.set(99)
        let r = m.weights.lockGPUFiles()
        #expect(r.locked == 0 && r.refused > 0 && r.shortage != nil && m.weights.lockedBytes == 0)
        fake.set(10)
        let again = m.weights.lockGPUFiles()
        #expect(again.locked == r.refused && again.refused == 0 && again.shortage == nil)
        m.weights.unlockGPUFiles()
    }

    @Test func serviceLoadFails() throws {
        for fake in [Fake(99), Fake(10, then: (after: 1, gb: 99))] {   // at load; while locking
            let service = ModelService(config: ModelServiceTests.config(idle: nil))
            service.memory = fake.memory
            #expect(throws: MetalChickenError.self) {
                try service.load(directory: Self.model, tokenizer: S.ByteTokenizer())
            }
            #expect(service.status.phase == .failed && service.status.error?.contains("not enough free memory") == true)
            #expect(service.loaded == nil)
        }
    }

    /// Sessions beyond the first are made only while the Mac has room, counting
    /// those made but not yet used; the other requests wait their turn and get
    /// the same tokens. Without room for the first, nothing is made.
    @Test func sessionsWaitForMemory() throws {
        let model = try MetalChicken.Model(directory: Self.model, context: MetalContext())
        let ids = try ReferenceFixture("synthetic-mla").inputIDs
        let prompts = (0..<5).map { SchedulerTests.prompt(ids, $0, 9 + $0) }
        let truth = try prompts.map { try SchedulerTests.solo(model, $0, 12, stopAtEOS: false) }
        let gb = 1_000_000_000
        /// Most requests at once, with `room` bytes free.
        /// `wires`: used sessions show as wired. `others`: wired by another program after the first session.
        func most(room: Int, fails: Bool = false, wires: Bool = false, others: Int = 0) throws -> Int {
            final class Used: @unchecked Sendable { private(set) var bytes = 0; func set(_ b: Int) { bytes = b } }
            let used = Used()
            var c = Scheduler.Config(maxContext: 64, chunkTokens: 8, stepTokens: 40)
            c.speculative = false
            c.memory = SystemMemory(physicalBytes: 100_000_000_000, wiredBytes: { 93_750_000_000 - room + used.bytes })
            c.memory.ignoreBelow = 0
            c.sessionBytes = gb
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model, config: c, onEvent: { log.record($0) })
            if fails {
                #expect(throws: MetalChickenError.self) { try s.makeFirstSession() }
                #expect(throws: MetalChickenError.self) { _ = try s.runner.reserve() }
                return 0
            }
            try s.makeFirstSession()
            for p in prompts { _ = try s.submit(prompt: p, maxNewTokens: 12, stopAtEOS: false) }
            used.set(others)
            var n = 0
            while try s.step() {
                n = max(n, s.counts.running)
                if wires { used.set(s.runner.usedSessions * gb + others) }
            }
            for i in prompts.indices { #expect(log.tokens[i] == truth[i], "request \(i)") }
            return n
        }
        #expect(try most(room: 50 * gb) == 5)
        #expect(try most(room: gb - 1, fails: true) == 0)
        #expect(try most(room: gb) == 1)
        // Whether or not macOS shows our sessions as wired.
        #expect(try most(room: 3 * gb) == 3)
        #expect(try most(room: 3 * gb, wires: true) == 3)
        // Something else takes 2 GB once we run.
        #expect(try most(room: 4 * gb, wires: true, others: 2 * gb) == 2)
    }

    /// The first session is made at load: no room for it fails the load.
    @Test func serviceLoadCountsTheFirstSession() throws {
        func load(_ fake: Fake) throws -> ModelService {
            var config = ModelServiceTests.config(idle: nil)
            config.scheduler.speculative = false    // no steps timed (they read it too)
            let service = ModelService(config: config)
            service.memory = fake.memory
            defer { service.unload() }
            try service.load(directory: Self.model, tokenizer: S.ByteTokenizer())
            return service
        }
        let roomy = Fake(10)
        _ = try load(roomy)
        // The last check of a load is the session's.
        #expect(throws: MetalChickenError.self) { _ = try load(Fake(10, then: (after: roomy.count - 1, gb: 99))) }
        _ = try load(Fake(10, then: (after: roomy.count, gb: 99)))
    }

    /// Idle weights are not locked again beside another program's model: the
    /// request gets a 503, nothing is generated, and later ones work.
    @Test func relockIsRefused() async throws {
        let fake = Fake(10)
        let service = ModelService(config: ModelServiceTests.config(idle: nil))
        service.memory = fake.memory
        try service.load(directory: Self.model, tokenizer: S.ByteTokenizer())
        let first = try await ModelServiceTests.complete(service)
        #expect(await ModelServiceTests.waitFor(service) { $0.phase == .ready })
        #expect(service.freeMemory())
        fake.set(99)
        let port = try #require(service.status.port)
        for stream in [false, true] {
            let (code, data) = try await S.post("http://127.0.0.1:\(port)", ["prompt": "Once", "max_tokens": 8, "stream": stream])
            #expect(code == (stream ? 200 : 503))   // a stream's head is already sent
            #expect(String(decoding: data, as: UTF8.self).contains("not enough free memory"))
        }
        #expect(await ModelServiceTests.waitFor(service) { $0.running == 0 && $0.waiting == 0 })
        let s = service.status
        #expect(s.phase == .unlocked && s.error != nil && s.lockedBytes == 0 && s.tokensGenerated == 8 && s.idleSeconds != nil)
        #expect(service.loaded?.model.weights.lockedBytes == 0)
        fake.set(10)
        #expect(try await ModelServiceTests.complete(service) == first)
        #expect(service.status.error == nil && service.status.lockedBytes > 0)
        service.unload()
    }
}
