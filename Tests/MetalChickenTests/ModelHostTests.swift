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
        let book: InstanceBook
        /// Serves synthetic-llama (plus a tokenizer.json) as the repo test/llama (downloads).
        let hub: FakeHub
        deinit { try? FileManager.default.removeItem(at: root) }

        init() throws {
            let fm = FileManager.default
            let rev = ModelCatalogTests.revA
            func inst(_ repo: String, _ recipe: String) -> String {
                ModelCatalogTests.instance(repo, rev, recipe: recipe, formats: #"{"bf16": {}}"#, verified: ["bf16"])
            }
            book = try ModelCatalogTests.book(["mla": inst("test/mla", "deepseek_v3"), "qwen4": inst("test/qwen4", "qwen4_moe_text"),
                                               "notok": inst("test/notok", "deepseek_v3"), "llama": inst("test/llama", "llama"),
                                               "dory": inst("test/dory", "dory2")])
            let served = root.appendingPathComponent("hub-llama")
            try fm.createDirectory(at: root, withIntermediateDirectories: true)
            try fm.copyItem(at: TestPaths.fixtures.appendingPathComponent("models/synthetic-llama"), to: served)
            try Data("{}".utf8).write(to: served.appendingPathComponent("tokenizer.json"))
            hub = FakeHub(root: served)
            try fm.createDirectory(at: models, withIntermediateDirectories: true)
            for (name, fixture, tokenizer) in [("mla", "synthetic-mla", true), ("qwen4", "synthetic-qwen4", true),
                                               ("notok", "synthetic-mla", false), ("dory", "synthetic-dory2", true)] {
                let d = models.appendingPathComponent("\(name)/bf16")
                try fm.createDirectory(at: d.deletingLastPathComponent(), withIntermediateDirectories: true)
                try fm.copyItem(at: TestPaths.fixtures.appendingPathComponent("models/\(fixture)"), to: d)
                if tokenizer { try Data("{}".utf8).write(to: d.appendingPathComponent("tokenizer.json")) }
                try JSONEncoder().encode(ModelCatalog.ConvertedInfo(source: "test/\(name)", revision: rev, format: "bf16"))
                    .write(to: d.appendingPathComponent(ModelCatalog.convertedInfoFile))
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
            let (models, book, hub) = (self.models, self.book, self.hub)
            return ModelHost(settingsFile: settingsFile, stepTimes: nil,
                             catalog: { ModelCatalog(instances: book, modelsDirectories: [models], gpuBudget: 64 << 30) },
                             tokenizer: { _ in S.ByteTokenizer() },
                             instances: { book },
                             fetcher: { try ModelFetcher(instance: $0, format: $1, modelsDirectory: models, hub: hub, hubCache: nil) })
        }

        func id(_ name: String) -> String { "\(name):bf16" }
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
        try host.select(t.id("mla"))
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
            try host.select(t.id("notok"))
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
        try host.select(t.id("mla"))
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
        try host.select(t.id("qwen4"))
        host.waitForLoads()
        #expect(host.snapshot().status.model == "qwen4" && host.snapshot().modelID == t.id("qwen4"))
        _ = try await Self.complete(host)
        host.unloadForTest()
    }

    /// A model's options: in the catalog as its recipe declares them, saved
    /// per instance, the served model reloaded with them; refused when it
    /// has no such option; the settings window's copy never changes them.
    @Test func modelOptions() async throws {
        let t = try Setup()
        let host = t.host(), key = "n_recurrent_loops"
        let copy = try #require(host.catalog().resolve(t.id("dory")))
        #expect(copy.options.map(\.id) == [key] && copy.options[0].title == "Loops")
        #expect(copy.options[0].kind == .int(min: 1, max: 4) && copy.options[0].defaultValue == .int(3))
        #expect(host.catalog().resolve(t.id("mla"))?.options == [])
        #expect(try JSONDecoder().decode(ModelCatalog.Copy.self, from: JSONEncoder().encode(copy)) == copy)
        func loops() -> Int? { host.waitForLoads(); return host.service.loaded?.model.arch.loop?.count }

        // Before it is served: saved only.
        let stale = host.snapshot().settings
        try host.setOptions(t.id("dory"), [key: .int(1)])
        #expect(host.snapshot().modelID == nil && !host.snapshot().pending)
        try host.select(t.id("dory"))
        #expect(loops() == 1)
        _ = try await Self.complete(host)
        // Served: reloaded; the same again is not.
        try host.setOptions(t.id("dory"), [key: .int(2)])
        #expect(loops() == 2 && host.snapshot().status.phase == .ready)
        _ = try await Self.complete(host)
        try host.setOptions(t.id("dory"), [key: .int(2)])
        host.waitForLoads()
        #expect(host.snapshot().status.tokensGenerated == 6)
        // Another model's options do not touch it.
        #expect(throws: ModelHost.HostError.badOption("mla:bf16", "\(key) = 2")) { try host.setOptions(t.id("mla"), [key: .int(2)]) }
        for bad: ModelOption.Value in [.int(0), .int(5), .text("2"), .bool(true)] {
            #expect(throws: ModelHost.HostError.self) { try host.setOptions(t.id("dory"), [key: bad]) }
        }
        #expect(throws: ModelHost.HostError.unknownModel("nothing")) { try host.setOptions("nothing", [:]) }
        // Settings from before keep the choice, through a reload.
        var s = stale
        s.context = 128
        try host.update(s)
        #expect(loops() == 2 && host.snapshot().settings.modelOptions == ["dory": [key: .int(2)]])
        host.unloadForTest()
        // Saved, and read at the next start.
        let again = t.host()
        again.start()
        again.waitForLoads()
        #expect(again.service.loaded?.model.arch.loop?.count == 2)
        // Its default is no choice.
        try again.setOptions(t.id("dory"), [key: .int(3)])
        again.waitForLoads()
        #expect(again.service.loaded?.model.arch.loop?.count == 3 && again.snapshot().settings.modelOptions.isEmpty)
        again.unloadForTest()
    }

    /// A saved choice the model no longer allows: its default, not a failure.
    @Test func staleOptionsFallBack() throws {
        let t = try Setup()
        var s = try JSONDecoder().decode(ModelHost.Settings.self, from: Data(contentsOf: t.settingsFile))
        s.modelOptions = ["dory": ["n_recurrent_loops": .int(9), "gone": .bool(true)]]
        try JSONEncoder().encode(s).write(to: t.settingsFile)
        let host = t.host()
        try host.select(t.id("dory"))
        host.waitForLoads()
        #expect(host.snapshot().status.phase == .ready && host.service.loaded?.model.arch.loop?.count == 3)
        host.unloadForTest()
    }

    /// Downloads: queued, made by the fetcher into the models folder, then
    /// in the catalog and servable; refused when not offered; a failed one
    /// kept with its error and retried; a served copy is not deleted.
    @Test func downloadsAndDeletes() async throws {
        let t = try Setup()
        let host = t.host()
        #expect(throws: ModelHost.HostError.notOffered("llama:int4")) { try host.download("llama:int4") }
        #expect(throws: ModelHost.HostError.notOffered("nothing:bf16")) { try host.download("nothing:bf16") }

        t.hub.corrupt = ["model.safetensors"]
        try host.download(t.id("llama"))
        host.waitForDownloads()
        let failed = try #require(host.snapshot().downloads.first)
        #expect(failed.id == "llama:bf16" && failed.state == .failed && failed.error?.contains("model.safetensors") == true)
        #expect(host.catalog().resolve("llama:bf16") == nil)

        t.hub.corrupt = []
        try host.download(t.id("llama"))
        host.waitForDownloads()
        #expect(host.snapshot().downloads.isEmpty)
        let copy = try #require(host.catalog().resolve("llama:bf16"))
        #expect(copy.directory.standardizedFileURL == t.models.appendingPathComponent("llama/bf16").standardizedFileURL)
        #expect(copy.support == .supported && copy.verified)
        #expect(throws: ModelHost.HostError.alreadyHere("llama:bf16")) { try host.download(t.id("llama")) }

        try host.select(t.id("llama"))
        host.waitForLoads()
        #expect(host.snapshot().status.phase == .ready && host.snapshot().status.model == "llama")
        _ = try await Self.complete(host)
        #expect(throws: ModelHost.HostError.inUse("llama:bf16")) { try host.delete("llama:bf16") }
        host.unload()
        host.waitForLoads()
        try host.delete("llama:bf16")
        #expect(host.catalog().resolve("llama:bf16") == nil)
        #expect(!FileManager.default.fileExists(atPath: t.models.appendingPathComponent("llama").path))
        #expect(throws: ModelHost.HostError.unknownModel("llama:bf16")) { try host.delete("llama:bf16") }

        // Cancelled while queued: never run.
        let slow = t.host()
        try slow.download(t.id("llama"))
        slow.cancelDownload(t.id("llama"))
        slow.waitForDownloads()
        #expect(slow.snapshot().downloads.isEmpty)
    }

    /// The catalog version changes when a watched folder's contents do
    /// (sub-folders too), not for a download's partial work; downloads
    /// and deletes change it themselves.
    @Test func catalogVersionFollowsTheFolders() async throws {
        let t = try Setup()
        let host = t.host()
        let instances = t.root.appendingPathComponent("Instances")
        host.watchCatalog([t.models, instances])
        func version() -> Int { host.snapshot().catalogVersion }
        func changes(within seconds: Double, from v0: Int) async throws -> Bool {
            let end = Date().addingTimeInterval(seconds)
            while Date() < end {
                if version() != v0 { return true }
                try await Task.sleep(for: .milliseconds(100))
            }
            return false
        }
        try await Task.sleep(for: .milliseconds(500))      // events from setting up the tree
        var v = version()
        #expect(FileManager.default.fileExists(atPath: instances.path))     // made to be watched
        try Data("{}".utf8).write(to: instances.appendingPathComponent("new.json"))
        #expect(try await changes(within: 5, from: v))

        // The instance folder a download starts in is a change of its own.
        try FileManager.default.createDirectory(at: t.models.appendingPathComponent("llama"), withIntermediateDirectories: true)
        try await Task.sleep(for: .milliseconds(1500))
        v = version()
        let partial = t.models.appendingPathComponent("llama/bf16.partial/out")
        try FileManager.default.createDirectory(at: partial, withIntermediateDirectories: true)
        try Data("x".utf8).write(to: partial.appendingPathComponent("model.safetensors.part"))
        #expect(try await !changes(within: 2.5, from: v))

        try Data("{}".utf8).write(to: t.models.appendingPathComponent("mla/bf16/extra.json"))
        #expect(try await changes(within: 5, from: v))

        // Without a watcher: downloads and deletes still count.
        let quiet = t.host()
        v = quiet.snapshot().catalogVersion
        try FileManager.default.removeItem(at: t.models.appendingPathComponent("llama"))
        try quiet.download(t.id("llama"))
        quiet.waitForDownloads()
        #expect(quiet.snapshot().catalogVersion == v + 1)
        try quiet.delete(t.id("llama"))
        #expect(quiet.snapshot().catalogVersion == v + 2)
    }

    /// Every change `snapshot()` shows is followed by `onChange`: after
    /// each action settles, the snapshot taken at the last notification is
    /// the host's state (what a front end that only listens would show).
    @Test func onChangeReportsEveryChange() async throws {
        final class Recorder: @unchecked Sendable {
            let lock = NSLock()
            var last: ModelHost.Snapshot?
            var count = 0
            var all: [ModelHost.Snapshot] = []
        }
        let t = try Setup()
        let host = t.host()
        let rec = Recorder()
        host.onChange = { [weak host] in
            guard let snap = host?.snapshot() else { return }
            rec.lock.withLock { rec.last = snap; rec.count += 1; rec.all.append(snap) }
        }
        // Idle time and token counts move without notifications (by design).
        func shown(_ s: ModelHost.Snapshot?) -> ModelHost.Snapshot? {
            guard var s else { return nil }
            s.status.idleSeconds = nil
            s.status.tokensGenerated = 0
            return s
        }
        func settled(_ what: String, _ loc: SourceLocation = #_sourceLocation) async throws {
            host.waitForLoads()
            host.waitForDownloads()
            try await Task.sleep(for: .milliseconds(200))     // the service's own thread
            let (last, n) = rec.lock.withLock { (rec.last, rec.count) }
            #expect(n > 0, "\(what): no notification", sourceLocation: loc)
            #expect(shown(last) == shown(host.snapshot()), "\(what)", sourceLocation: loc)
            rec.lock.withLock { rec.count = 0 }
        }

        // What the call itself changed is reported before it returns.
        func now() -> ModelHost.Snapshot? { rec.lock.withLock { rec.last } }
        try host.select(t.id("mla"))
        #expect(now()?.modelID == t.id("mla") && now()?.settings.model == t.id("mla"))
        try await settled("select")
        #expect(host.snapshot().status.phase == .ready)
        _ = try await Self.complete(host)
        try await settled("request")
        var s = host.snapshot().settings
        s.context = 128
        try host.update(s)
        try await settled("serving setting")
        _ = try await Self.complete(host)       // the new service's status changes
        try await settled("request after reload")
        s.loadAtStart = false
        try host.update(s)
        try await settled("plain setting")
        try host.select(t.id("dory"))
        try await settled("another model")
        try host.setOptions(t.id("dory"), ["n_recurrent_loops": .int(1)])
        #expect(now()?.settings.modelOptions["dory"] == ["n_recurrent_loops": .int(1)])
        try await settled("options")
        host.unload()
        #expect(now()?.modelID == nil)
        try await settled("unload")

        try host.download(t.id("llama"))
        #expect(now()?.downloads.first?.id == "llama:bf16")
        try await settled("download")
        #expect(rec.lock.withLock { rec.all.contains { $0.downloads.first?.progress != nil } })
        try host.delete(t.id("llama"))
        try await settled("delete")
        t.hub.corrupt = ["model.safetensors"]
        try host.download(t.id("llama"))
        try await settled("failed download")
        host.cancelDownload(t.id("llama"))
        try await settled("forget failed download")
        host.catalogChanged()
        try await settled("catalog")
    }

    /// Old settings files (missing keys) and unknown keys still load.
    @Test func settingsDecodeLeniently() throws {
        let s = try JSONDecoder().decode(ModelHost.Settings.self, from: Data(#"{"port": 9000, "future": 1}"#.utf8))
        var expected = ModelHost.Settings()
        expected.port = 9000
        #expect(s == expected)
        // A saved chunk stays; none means the chip's.
        #expect(s.chunk == nil && s.serviceConfig().scheduler.chunkTokens == nil)
        let saved = try JSONDecoder().decode(ModelHost.Settings.self, from: Data(#"{"chunk": 256}"#.utf8))
        #expect(saved.chunk == 256 && saved.serviceConfig().scheduler.chunkTokens == 256)
        #expect(try JSONDecoder().decode(ModelHost.Settings.self, from: JSONEncoder().encode(s)) == s)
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
