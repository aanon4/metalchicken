import Foundation
import Testing
@testable import MetalChicken

/// The helper's host: select by catalog id, saved settings (and the model
/// loaded again at start), settings changes that reload or do not,
/// unload, refusals.
@Suite(.serialized) struct ModelHostTests {
    typealias S = CompletionServerTests

    final class Setup {
        let root = PrefixCacheTests.tempDir()
        var models: URL { root.appendingPathComponent("Models") }
        var settingsFile: URL { root.appendingPathComponent("settings.json") }
        deinit { try? FileManager.default.removeItem(at: root) }

        init() throws {
            let fm = FileManager.default
            try fm.createDirectory(at: models, withIntermediateDirectories: true)
            for (name, fixture, tokenizer) in [("mla", "synthetic-mla", true), ("qwen4", "synthetic-qwen4", true),
                                               ("notok", "synthetic-mla", false)] {
                let d = models.appendingPathComponent(name)
                try fm.copyItem(at: TestPaths.fixtures.appendingPathComponent("models/\(fixture)"), to: d)
                if tokenizer { try Data("{}".utf8).write(to: d.appendingPathComponent("tokenizer.json")) }
            }
            // Fast tests: no prefix cache or pause store on disk.
            var s = ModelHost.Settings()
            s.port = 0
            s.context = 64
            s.chunk = 16
            s.sessions = 2
            s.prefixCache = false
            s.preemption = false
            try JSONEncoder().encode(s).write(to: settingsFile)
        }

        func host() -> ModelHost {
            let models = self.models
            return ModelHost(settingsFile: settingsFile,
                             catalog: { ModelCatalog(huggingFaceCache: nil, modelsDirectories: [models], gpuBudget: 64 << 30) },
                             tokenizer: { _ in S.ByteTokenizer() })
        }

        func id(_ name: String) -> String { models.appendingPathComponent(name).standardizedFileURL.path }
    }

    static func complete(_ host: ModelHost) async throws -> String {
        let endpoint = try #require(host.snapshot().endpoint)
        let (code, data) = try await S.post(String(endpoint.dropLast(3)), ["prompt": "Once", "max_tokens": 6, "temperature": 0])
        #expect(code == 200, "\(String(decoding: data, as: UTF8.self))")
        return S.choice(S.object(data))["text"] as? String ?? "<none>"
    }

    @Test func selectSavesAndStartReloads() async throws {
        let t = try Setup()
        let host = t.host()
        #expect(host.snapshot().status.phase == .stopped && host.snapshot().modelID == nil)
        try host.select("mla")
        host.waitForLoads()
        let snap = host.snapshot()
        #expect(snap.status.phase == .ready && snap.modelID == t.id("mla") && !snap.pending)
        #expect(snap.status.model == "mla")
        let text = try await Self.complete(host)
        host.unloadForTest()

        // A new host from the same settings loads the model at start.
        let again = t.host()
        #expect(again.snapshot().settings.model == t.id("mla"))
        again.start()
        again.waitForLoads()
        #expect(again.snapshot().status.phase == .ready)
        #expect(try await Self.complete(again) == text)

        // Unload: not loaded at the next start.
        again.unload()
        again.waitForLoads()
        #expect(again.snapshot().status.phase == .stopped && again.snapshot().settings.model == nil)
        let third = t.host()
        third.start()
        third.waitForLoads()
        #expect(third.snapshot().status.phase == .stopped)
    }

    @Test func refusals() throws {
        let t = try Setup()
        let host = t.host()
        #expect(throws: ModelHost.HostError.unknownModel("nothing")) { try host.select("nothing") }
        #expect {
            try host.select("notok")
        } throws: { e in
            guard case ModelHost.HostError.unsupported(_, let why) = e else { return false }
            return why.contains("no tokenizer")
        }
        var bad = host.snapshot().settings
        bad.context = 4
        bad.chunk = 0
        #expect(throws: ModelHost.HostError.self) { try host.update(bad) }
        #expect(host.snapshot().settings.context == 64)
        #expect(host.snapshot().status.phase == .stopped)
    }

    @Test func settingsChanges() async throws {
        let t = try Setup()
        let host = t.host()
        try host.select("mla")
        host.waitForLoads()
        _ = try await Self.complete(host)
        #expect(host.snapshot().status.tokensGenerated == 6)

        // Not a serving setting: the same service keeps running.
        var s = host.snapshot().settings
        s.loadAtStart = false
        s.model = "ignored"
        try host.update(s)
        host.waitForLoads()
        #expect(host.snapshot().status.tokensGenerated == 6 && host.snapshot().settings.model == t.id("mla"))
        #expect(host.snapshot().settings.loadAtStart == false)

        // A serving setting: reloaded with it.
        s.context = 128
        s.idleUnlockMinutes = 0
        try host.update(s)
        host.waitForLoads()
        let snap = host.snapshot()
        #expect(snap.status.phase == .ready && snap.status.tokensGenerated == 0 && snap.settings.context == 128)
        _ = try await Self.complete(host)
        // Saved.
        let saved = try JSONDecoder().decode(ModelHost.Settings.self, from: Data(contentsOf: t.settingsFile))
        #expect(saved.context == 128 && saved.idleUnlockMinutes == 0 && !saved.loadAtStart && saved.model == t.id("mla"))

        // Switching models.
        try host.select("qwen4")
        host.waitForLoads()
        #expect(host.snapshot().status.model == "qwen4" && host.snapshot().modelID == t.id("qwen4"))
        _ = try await Self.complete(host)
        host.unloadForTest()
    }

    /// Old settings files (missing keys) and unknown keys still load.
    @Test func settingsDecodeLeniently() throws {
        let s = try JSONDecoder().decode(ModelHost.Settings.self, from: Data(#"{"port": 9000, "future": 1}"#.utf8))
        var expected = ModelHost.Settings()
        expected.port = 9000
        #expect(s == expected)
    }
}

extension ModelHost {
    /// Unloads without changing the saved model (tests).
    func unloadForTest() {
        let saved = snapshot().settings.model
        unload()
        waitForLoads()
        if let saved {
            var s = (try? JSONDecoder().decode(Settings.self, from: Data(contentsOf: settingsFile))) ?? Settings()
            s.model = saved
            try? JSONEncoder().encode(s).write(to: settingsFile)
        }
    }
}
