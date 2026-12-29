import Foundation
import Testing
@testable import MetalChicken

/// The model service: load, idle unlock and relock (same tokens), freeing
/// memory on request, switching models (the old one is freed), unload and
/// failed loads.
@Suite(.serialized) struct ModelServiceTests {
    typealias S = CompletionServerTests

    static func model(_ name: String) -> URL {
        TestPaths.fixtures.appendingPathComponent("models/\(name)")
    }

    static func config(idle: TimeInterval?) -> ModelService.Config {
        .init(port: 0, scheduler: .init(maxContext: 64, chunkTokens: 16, maxSessions: 2),
              lockWeights: true, idleUnlockAfter: idle)
    }

    /// Phases seen through onChange.
    final class Phases: @unchecked Sendable {
        private let lock = NSLock()
        private var seen: [ModelService.Phase] = []
        func add(_ p: ModelService.Phase) { lock.withLock { if seen.last != p { seen.append(p) } } }
        var all: [ModelService.Phase] { lock.withLock { seen } }
    }

    static func complete(_ service: ModelService, _ prompt: String = "Once upon") async throws -> String {
        let port = try #require(service.status.port)
        let (code, data) = try await S.post("http://127.0.0.1:\(port)",
                                            ["prompt": prompt, "max_tokens": 8, "temperature": 0])
        #expect(code == 200, "\(String(decoding: data, as: UTF8.self))")
        return S.choice(S.object(data))["text"] as? String ?? "<none>"
    }

    /// Waits up to `seconds` for a condition on the status.
    static func waitFor(_ service: ModelService, seconds: Double = 10,
                        _ cond: (ModelService.Status) -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(seconds)
        while Date() < end {
            if cond(service.status) { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return cond(service.status)
    }

    @Test func idleUnlockAndRelock() async throws {
        let service = ModelService(config: Self.config(idle: 0.5))
        let phases = Phases()
        service.onChange = { phases.add($0.phase) }
        try service.load(directory: Self.model("synthetic-mla"), name: "mla", tokenizer: S.ByteTokenizer())
        #expect(service.status.phase == .ready && service.status.lockedBytes > 0 && service.status.model == "mla")
        let first = try await Self.complete(service)
        #expect(service.status.tokensGenerated == 8)

        #expect(await Self.waitFor(service) { $0.phase == .unlocked })
        #expect(service.status.lockedBytes == 0)
        #expect(service.loaded?.model.weights.lockedBytes == 0)
        let second = try await Self.complete(service)
        #expect(second == first)
        // Locked again before that request's first step.
        #expect(phases.all.contains(.warming))
        let warm = try #require(phases.all.lastIndex(of: .warming))
        #expect(phases.all[(warm + 1)...].contains(.busy))
        #expect(await Self.waitFor(service) { $0.running == 0 && $0.idleSeconds != nil })
        #expect(service.status.tokensGenerated == 16)
        service.unload()
    }

    @Test func freeMemoryOnRequest() async throws {
        let service = ModelService(config: Self.config(idle: nil))
        try service.load(directory: Self.model("synthetic-mla"), tokenizer: S.ByteTokenizer())
        let first = try await Self.complete(service)
        #expect(await Self.waitFor(service) { $0.phase == .ready })
        let locked = service.status.lockedBytes
        #expect(locked > 0)
        #expect(service.freeMemory())
        #expect(service.status.phase == .unlocked && service.status.lockedBytes == 0)
        #expect(!service.freeMemory())          // nothing locked
        #expect(try await Self.complete(service) == first)
        #expect(await Self.waitFor(service) { $0.phase == .ready })
        #expect(service.status.lockedBytes == locked)
        // Without an idle timeout it stays locked.
        try await Task.sleep(nanoseconds: 300_000_000)
        #expect(service.status.phase == .ready)
        service.unload()
    }

    /// Not while a request runs: its steps would lose the lock mid-stream.
    @Test func noFreeingWhileBusy() async throws {
        let service = ModelService(config: .init(port: 0, scheduler: .init(maxContext: 512, chunkTokens: 16, maxSessions: 1),
                                                 lockWeights: true, idleUnlockAfter: nil))
        try service.load(directory: Self.model("synthetic-qwen4"), tokenizer: S.ByteTokenizer())
        let port = try #require(service.status.port)
        let long = Task {
            try await S.post("http://127.0.0.1:\(port)", ["prompt": "A", "max_tokens": 500, "temperature": 0,
                                                          "ignore_eos": true])
        }
        #expect(await Self.waitFor(service) { $0.phase == .busy && $0.running == 1 })
        #expect(!service.freeMemory())
        #expect(service.status.lockedBytes > 0)
        #expect(try await long.value.0 == 200)
        #expect(await Self.waitFor(service) { $0.phase == .ready })
        #expect(service.freeMemory())
        service.unload()
    }

    @Test func switchAndUnloadFreeTheModel() async throws {
        let service = ModelService(config: Self.config(idle: nil))
        weak var firstModel: MetalChicken.Model?
        try service.load(directory: Self.model("synthetic-mla"), name: "mla", tokenizer: S.ByteTokenizer())
        firstModel = service.loaded?.model
        #expect(firstModel != nil)
        let oldPort = try #require(service.status.port)
        _ = try await Self.complete(service)

        try service.load(directory: Self.model("synthetic-qwen4"), name: "qwen4", tokenizer: S.ByteTokenizer())
        #expect(firstModel == nil, "the replaced model is still alive")
        #expect(service.status.model == "qwen4" && service.status.tokensGenerated == 0)
        let port = try #require(service.status.port)
        let (code, data) = try await S.post("http://127.0.0.1:\(port)", ["prompt": "Hi", "max_tokens": 4, "temperature": 0])
        #expect(code == 200 && S.object(data)["model"] as? String == "qwen4")
        if port != oldPort {
            await #expect(throws: (any Error).self) {
                _ = try await S.post("http://127.0.0.1:\(oldPort)", ["prompt": "Hi", "max_tokens": 1])
            }
        }

        weak let second = service.loaded?.model
        service.unload()
        #expect(second == nil)
        #expect(service.status == ModelService.Status())
        await #expect(throws: (any Error).self) {
            _ = try await S.post("http://127.0.0.1:\(port)", ["prompt": "Hi", "max_tokens": 1])
        }
        service.unload()                         // twice is harmless
    }

    @Test func failedLoadLeavesNoModel() async throws {
        let service = ModelService(config: Self.config(idle: nil))
        try service.load(directory: Self.model("synthetic-mla"), tokenizer: S.ByteTokenizer())
        let missing = TestPaths.fixtures.appendingPathComponent("models/absent")
        #expect(throws: (any Error).self) { try service.load(directory: missing) }
        let s = service.status
        #expect(s.phase == .failed && s.error != nil && s.port == nil && service.loaded == nil)
        // Loads again after a failure.
        try service.load(directory: Self.model("synthetic-mla"), tokenizer: S.ByteTokenizer())
        #expect(service.status.phase == .ready && service.status.error == nil)
        _ = try await Self.complete(service)
        service.unload()
    }

    /// The context asked for is cut to the model's own maximum.
    @Test func contextIsAtMostTheModels() throws {
        let dir = TestPaths.fixtures.appendingPathComponent("models/synthetic-mla")
        let most = try ModelArchitecture.load(directory: dir).maxPositionEmbeddings
        for (asked, got) in [(1 << 20, most), (48, 48)] {
            var c = Self.config(idle: nil)
            c.scheduler.maxContext = asked
            let service = ModelService(config: c)
            try service.load(directory: dir, tokenizer: CompletionServerTests.ByteTokenizer())
            #expect(service.loaded?.scheduler.maxContext == got)
            service.unload()
        }
    }
}
