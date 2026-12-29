import Foundation
import Testing
@testable import MetalChicken

/// Prefix caching: a request restored from a saved prefix (in memory or
/// on disk, also after a restart) gets exactly its solo tokens; the tiers
/// evict least-recently-used entries; files from another configuration
/// or damaged ones are never used.
@Suite struct PrefixCacheTests {
    static let chunk = SchedulerTests.chunk, context = SchedulerTests.context

    static func tempDir() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("prefix-\(UUID().uuidString)", isDirectory: true)
    }

    /// Prompts: `a` of 47 tokens (saved at its last boundary, 40, after
    /// two chunks, keyed by 41 tokens); `b` shares a's first 41 tokens then
    /// differs; `c` shares only 30 (no saved prefix fits). `odd`: a of 27
    /// tokens (saved at 20, after one chunk: the other recurrent slot).
    static func prompts(_ ids: [Int], odd: Bool = false) -> (a: [Int], b: [Int], c: [Int]) {
        let n = odd ? 27 : 47, p = odd ? 20 : 40
        let a = SchedulerTests.prompt(ids, 0, n)
        let other = SchedulerTests.prompt(ids, 5, 47)
        return (a, Array(a[0...p]) + Array(other[0..<9]), Array(a[0..<(p - 10)]) + Array(other[0..<15]))
    }

    static func scheduler(_ model: MetalChicken.Model, _ dir: URL?, memory: Int? = nil, chunk: Int = chunk,
                          log: SchedulerTests.Log) throws -> Scheduler {
        try Scheduler(model: model,
                      config: .init(maxContext: context, chunkTokens: chunk, maxSessions: 2,
                                    prefixCache: .init(memoryBytes: memory ?? (1 << 30), directory: dir,
                                                       diskBytes: 1 << 30)),
                      onEvent: { log.record($0) }).scrubbing()
    }

    static func run(_ s: Scheduler, _ log: SchedulerTests.Log, _ prompt: [Int], _ n: Int,
                    sampling: SamplingParams? = nil) throws -> [Int] {
        let id = try s.submit(prompt: prompt, maxNewTokens: n, sampling: sampling, stopAtEOS: false)
        try s.runUntilIdle()
        return log.tokens[id] ?? []
    }

    static let allModels: [String] = ReferenceHarnessTests.endToEndModels.map(\.name)

    static func load(_ name: String) throws -> MetalChicken.Model {
        if let m = ReferenceHarnessTests.endToEndModels.first(where: { $0.name == name }) { return try SchedulerTests.model(m) }
        return try SchedulerSpeculativeTests.load(name)
    }

    /// In memory: b restores a's prefix and gets its solo tokens, greedy
    /// and sampled; c finds nothing and is also right. (Released sessions
    /// are scrubbed, so b's session holds nothing of a's but the restore.)
    @Test(arguments: allModels)
    func memoryHitsGiveSoloTokens(_ name: String) throws {
        let model = try Self.load(name)
        for odd in [false, true] {
        let (a, b, c) = Self.prompts(try ReferenceFixture(name).inputIDs, odd: odd)
        for sampling in [nil, SamplingParams(temperature: 0.9, topK: 30, seed: 4)] {
            let log = SchedulerTests.Log()
            let s = try Self.scheduler(model, nil, log: log)
            #expect(try Self.run(s, log, a, 6, sampling: sampling)
                    == SchedulerTests.solo(model, a, 6, sampling: sampling, stopAtEOS: false))
            #expect(s.prefixCacheStats?.stored == 1)
            #expect(try Self.run(s, log, b, 8, sampling: sampling)
                    == SchedulerTests.solo(model, b, 8, sampling: sampling, stopAtEOS: false), "\(name)")
            #expect(s.prefixCacheStats?.hits == 1 && s.prefixCacheStats?.tokensReused == (odd ? 20 : 40))
            #expect(try Self.run(s, log, c, 8, sampling: sampling)
                    == SchedulerTests.solo(model, c, 8, sampling: sampling, stopAtEOS: false))
            #expect(s.prefixCacheStats?.hits == 1)
        }
        }
    }

    /// BF16 attention caches are saved and restored as stored (half the
    /// bytes): hits give solo tokens, greedy and sampled.
    @Test(arguments: ["synthetic-llama", "synthetic-gpt-oss", "synthetic-qwen4"])
    func bf16CacheHitsGiveSoloTokens(_ name: String) throws {
        var t = KernelTuning.defaults
        t.numerics.kvCacheBF16 = true
        let model = try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"),
                                           context: MetalContext(tuning: t))
        let (a, b, _) = Self.prompts(try ReferenceFixture(name).inputIDs)
        for sampling in [nil, SamplingParams(temperature: 0.9, topK: 30, seed: 4)] {
            for dir in [nil, Self.tempDir()] as [URL?] {
                let log = SchedulerTests.Log()
                let s = try Self.scheduler(model, dir, memory: dir == nil ? nil : 0, log: log)
                _ = try Self.run(s, log, a, 6, sampling: sampling)
                #expect(try Self.run(s, log, b, 8, sampling: sampling)
                        == SchedulerTests.solo(model, b, 8, sampling: sampling, stopAtEOS: false), "\(name)")
                #expect(s.prefixCacheStats?.hits == 1)
            }
        }
    }

    /// Speculative sessions: the head's cache is restored too (draft
    /// logits are solo's: hashes compared with an uncached run). With step
    /// times measured (`costs` nil on some chips) which drafts are checked, and
    /// so which tokens get one, varies from run to run: only those of both runs
    /// are compared.
    @Test(arguments: SchedulerSpeculativeTests.models)
    func speculativeDraftsAfterRestore(_ name: String) throws {
        let model = try Self.load(name)
        for odd in [false, true] { for costs in [[], nil] as [[Double]?] {
        let (a, b, _) = Self.prompts(try ReferenceFixture(name).inputIDs, odd: odd)
        func drafts(cached: Bool) throws -> ([Int], [Int: DraftRecord]) {
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, maxSessions: 2,
                                                prefixCache: cached ? .init(memoryBytes: 1 << 30, directory: nil) : nil,
                                                decodeStepCosts: costs),
                                  onEvent: { log.record($0) }).scrubbing()
            #expect(s.speculative)
            s.recordDrafts = true
            _ = try Self.run(s, log, a, 4)
            let out = try Self.run(s, log, b, 10)
            #expect((s.prefixCacheStats?.hits ?? 0) == (cached ? 1 : 0))
            return (out, s.draftLog[1] ?? [:])
        }
        let plain = try drafts(cached: false), cached = try drafts(cached: true)
        #expect(cached.0 == plain.0 && !plain.1.isEmpty, "\(name) odd \(odd)")
        let both = Set(plain.1.keys).intersection(cached.1.keys)
        #expect(!both.isEmpty && both.allSatisfy { cached.1[$0] == plain.1[$0] }, "\(name) odd \(odd)")
        if costs != nil { #expect(cached.1.count == plain.1.count && both.count == plain.1.count, "\(name) odd \(odd)") }
        } }
    }

    /// On disk: with no memory budget the snapshot goes to disk at once;
    /// b reads it back, and a new scheduler (a restart) finds it there.
    /// Another chunk size (other bits) never sees it.
    @Test(arguments: allModels)
    func diskHitsAndRestarts(_ name: String) throws {
        let model = try Self.load(name)
        let (a, b, _) = Self.prompts(try ReferenceFixture(name).inputIDs)
        let dir = Self.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let truth = try SchedulerTests.solo(model, b, 8, stopAtEOS: false)
        do {
            let log = SchedulerTests.Log()
            let s = try Self.scheduler(model, dir, memory: 0, log: log)
            _ = try Self.run(s, log, a, 3)
            #expect(s.prefixCacheStats?.writtenToDisk == 1)
            s.runner.prefixCache!.flush()
            #expect(try Self.run(s, log, b, 8) == truth)
            #expect(s.prefixCacheStats?.diskHits == 1)
            s.runner.prefixCache!.flush()
        }
        let log = SchedulerTests.Log()
        let restarted = try Self.scheduler(model, dir, memory: 0, log: log)
        #expect(restarted.runner.prefixCache!.count == 1)
        #expect(try Self.run(restarted, log, b, 8) == truth, "\(name)")
        #expect(restarted.prefixCacheStats?.diskHits == 1)
        let other = try Self.scheduler(model, dir, memory: 0, chunk: 10, log: SchedulerTests.Log())
        #expect(other.runner.prefixCache!.count == 0)
        // The files are the owner's only.
        let sub = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        for d in sub {
            let attrs = try FileManager.default.attributesOfItem(atPath: d.path)
            #expect((attrs[.posixPermissions] as? NSNumber)?.intValue == 0o700)
            for f in try FileManager.default.contentsOfDirectory(at: d, includingPropertiesForKeys: nil) {
                let fa = try FileManager.default.attributesOfItem(atPath: f.path)
                #expect((fa[.posixPermissions] as? NSNumber)?.intValue == 0o600)
            }
        }
    }

    /// A damaged file is a miss (and removed); the request still runs from
    /// the start with its solo tokens.
    @Test func damagedFileIsAMiss() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let (a, b, _) = Self.prompts(try ReferenceFixture(m.name).inputIDs)
        let dir = Self.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, dir, memory: 0, log: log)
        _ = try Self.run(s, log, a, 3)
        s.runner.prefixCache!.flush()
        let sub = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)[0]
        let file = try FileManager.default.contentsOfDirectory(at: sub, includingPropertiesForKeys: nil)[0]
        let h = try FileHandle(forWritingTo: file)
        try h.truncate(atOffset: 100)
        try h.close()
        #expect(try Self.run(s, log, b, 8) == SchedulerTests.solo(model, b, 8, stopAtEOS: false))
        #expect(s.prefixCacheStats?.hits == 0 && s.prefixCacheStats?.misses == 1)
    }

    /// The tiers alone: memory keeps the most recent entries, older ones
    /// go to disk, the oldest on disk are deleted; a disk hit comes back
    /// into memory.
    @Test func leastRecentlyUsedTiers() throws {
        let dir = Self.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = try PrefixCache(config: .init(memoryBytes: 250, directory: dir, diskBytes: 250), identity: "test")
        func key(_ i: Int) -> [Int] { [i, i, i] }
        func data(_ i: Int) -> Data { Data(repeating: UInt8(i), count: 100) }
        for i in 0..<5 { c.insert(key: key(i), data: data(i)) }
        c.flush()
        // Memory: 3 and 4; disk: 1 and 2; 0 deleted.
        #expect(c.inMemory(key(4)) && c.inMemory(key(3)) && !c.inMemory(key(2)))
        #expect(c.onDisk(key(2)) && c.onDisk(key(1)) && !c.contains(key(0)))
        #expect(c.memoryBytes == 200 && c.diskBytes == 200 && c.stats.dropped == 0)
        // A disk hit returns into memory; the oldest in memory (3) moves out.
        #expect(try c.take(key(1)) == data(1))
        #expect(c.inMemory(key(1)) && !c.inMemory(key(3)) && c.contains(key(3)))
        #expect(c.stats.diskHits == 1)
        // A memory hit makes an entry the most recent: 1 stays, 4 moves out.
        #expect(try c.take(key(1)) == data(1))
        c.insert(key: key(5), data: data(5))
        #expect(c.inMemory(key(1)) && c.inMemory(key(5)) && !c.inMemory(key(4)))
        // Lookups: the longest key that the prompt starts with.
        c.insert(key: [7, 8], data: data(7))
        c.insert(key: [7, 8, 9, 10], data: data(8))
        #expect(c.longestKey(in: [7, 8, 9, 10, 11], maxLength: 4) == [7, 8, 9, 10])
        #expect(c.longestKey(in: [7, 8, 9, 10, 11], maxLength: 2) == [7, 8])
        #expect(c.longestKey(in: [7, 8, 9, 10], maxLength: 3) == [7, 8, 9, 10])
        #expect(c.longestKey(in: [7, 9], maxLength: 3) == nil)
        c.flush()
        // Another identity in the same directory sees nothing.
        let other = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1000), identity: "other")
        #expect(other.count == 0)
        let again = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1000), identity: "test")
        #expect(again.count == c.diskEntryCount && again.count > 0)
    }

    /// States beyond the memory budget leave memory: read back or written, on
    /// a thread without an autorelease pool (as the stepping thread). 2 GB
    /// pass through; the limit leaves room for tests running beside this one.
    @Test func nothingIsKeptBeyondTheBudget() throws {
        let dir = Self.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let c = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1 << 30), identity: "test")
        final class Growth: @unchecked Sendable { var writes = 0, reads = 0, failed = false }
        let g = Growth(), done = DispatchSemaphore(value: 0)
        Thread {
            let bytes = 128 << 20, start = Self.footprint()
            for i in 0..<8 {
                c.insert(key: [i, i], data: Data(repeating: UInt8(i + 1), count: bytes))
                g.writes = max(g.writes, Self.footprint() - start)
            }
            for i in 0..<8 where (try? c.take([i, i]))?.count != bytes { g.failed = true }
            c.flush()
            g.reads = Self.footprint() - start
            done.signal()
        }.start()
        done.wait()
        #expect(!g.failed)
        #expect(g.writes < 600 << 20, "\(g.writes >> 20) MB while writing")
        #expect(g.reads < 600 << 20, "\(g.reads >> 20) MB kept after reading")
    }

    private static func footprint() -> Int {
        var info = rusage_info_v2()
        _ = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V2, $0) }
        }
        return Int(info.ri_phys_footprint)
    }

    /// A boundary inside an indexer compression group (chunks of 10, ratio
    /// 4: saved at 30, mid-group): the group's raw index keys come back too.
    @Test(arguments: SchedulerSpeculativeTests.models)
    func boundaryInsideCompressionGroup(_ name: String) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let a = SchedulerTests.prompt(ids, 0, 37), other = SchedulerTests.prompt(ids, 5, 20)
        let b = Array(a[0...30]) + Array(other[0..<12])
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, nil, chunk: 10, log: log)
        _ = try Self.run(s, log, a, 3)
        let out = try Self.run(s, log, b, 8)
        #expect(s.prefixCacheStats?.hits == 1 && s.prefixCacheStats?.tokensReused == 30)
        let solo = try model.makeSession(maxContext: Self.context, maxChunk: 10)
            .generate(prompt: b, maxNewTokens: 8, sampling: nil, stopAtEOS: false)
        #expect(out == solo, "\(name)")
    }

    /// Identities sharing a directory (same first 32 characters) still
    /// never see each other's files.
    @Test func identityIsCheckedInFiles() throws {
        let dir = Self.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let base = String(repeating: "x", count: 32)
        let a = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1000), identity: base + "a")
        a.insert(key: [1, 2, 3], data: Data(repeating: 1, count: 10))
        a.flush()
        #expect(a.diskEntryCount == 1)
        let b = try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1000), identity: base + "b")
        #expect(b.count == 0)
    }

    /// The runner refuses misused snapshots and restores.
    @Test func runnerRefusals() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let r = try StepRunner(model: model, config: .init(maxContext: Self.context, maxRows: 40, speculative: false,
                                                          prefixCache: .init(memoryBytes: 1 << 20, directory: nil),
                                                          chunkTokens: Self.chunk))
        #expect(try r.reserve())
        func refused(_ manifest: StepManifest, _ fragment: String) {
            do { _ = try r.run(manifest); Issue.record("accepted") } catch {
                #expect("\(error)".contains(fragment), "\(error)")
            }
        }
        let ten = Array(repeating: 3, count: 10)
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: ten, startPosition: 0, logits: .none,
                                                      next: 4, snapshot: true)], starts: [1]), "chunk boundary")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: ten + ten, startPosition: 0, logits: .none,
                                                      snapshot: true)], starts: [1]), "chunk boundary")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 5, sample: .init())],
                             starts: [.init(requestID: 1, prefix: [1, 2, 3, 4, 5, 6])]), "later manifest")
        // An unknown prefix starts empty.
        _ = try r.run(StepManifest(step: 0, entries: [], starts: [.init(requestID: 1, prefix: [1, 2, 3])]))
        #expect(r.position(of: 1) == 0)
    }
}

extension Scheduler {
    /// Tests: scrub released sessions (see `Session.scrub`).
    func scrubbing() -> Scheduler { runner.scrubReleased = true; return self }
}
