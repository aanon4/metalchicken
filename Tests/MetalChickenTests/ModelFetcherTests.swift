import Foundation
import Testing
@testable import MetalChicken

/// A hub serving a local folder (as the Hugging Face API lists files:
/// LFS SHA-256 for .safetensors, git ids for the rest), counting requests.
final class FakeHub: HubSource, @unchecked Sendable {
    let root: URL
    let lock = NSLock()
    var requested: [String] = []
    var offsets: [String: Int64] = [:]
    var corrupt: Set<String> = []
    var extra: [HubFile] = []

    init(root: URL) { self.root = root }

    func files(repo: String, revision: String) throws -> [HubFile] {
        let names = try FileManager.default.contentsOfDirectory(atPath: root.path).sorted()
        return try names.map { n in
            let u = root.appendingPathComponent(n)
            let size = (try FileManager.default.attributesOfItem(atPath: u.path)[.size] as! NSNumber).int64Value
            return n.hasSuffix(".safetensors")
                ? HubFile(path: n, size: size, gitOID: "0000", sha256: try FileHash.sha256(u))
                : HubFile(path: n, size: size, gitOID: try FileHash.gitOID(u), sha256: nil)
        } + extra
    }

    func download(repo: String, revision: String, file: HubFile, to: URL, from offset: Int64,
                  progress: @escaping @Sendable (Int64) -> Void, cancelled: @escaping @Sendable () -> Bool) throws {
        lock.withLock { requested.append(file.path); offsets[file.path] = offset }
        if cancelled() { throw HubError.cancelled }
        var data = try Data(contentsOf: root.appendingPathComponent(file.path))
        if corrupt.contains(file.path) { data[data.count / 2] ^= 0xFF }
        if !FileManager.default.fileExists(atPath: to.path) { FileManager.default.createFile(atPath: to.path, contents: nil) }
        let fh = try FileHandle(forWritingTo: to)
        defer { try? fh.close() }
        try fh.seek(toOffset: UInt64(offset))
        try fh.write(contentsOf: data[Int(offset)...])
        progress(Int64(data.count))
    }
}

@Suite struct ModelFetcherTests {
    static let revision = String(repeating: "ab12", count: 10)

    static func instance(_ formats: String, chatTemplate: String? = nil, recipe: String = "llama") throws -> ModelInstance {
        let t = chatTemplate.map { #", "chatTemplate": "\#($0)""# } ?? ""
        return try ModelInstance(name: "test-model", json: Data(#"""
            {"instance": 1, "repo": "test/model", "revision": "\#(revision)", "recipe": "\#(recipe)", "formats": \#(formats)\#(t)}
            """#.utf8))
    }

    static func temp() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("fetch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    static func fixture(_ p: String) -> URL { TestPaths.fixtures.appendingPathComponent(p) }

    /// Every file of `want` but metalchicken.json, byte for byte.
    static func sameFiles(_ got: URL, _ want: URL) throws {
        let names = { (d: URL) in try FileManager.default.contentsOfDirectory(atPath: d.path).filter { $0 != "metalchicken.json" }.sorted() }
        #expect(try names(got) == names(want))
        for f in try names(want) {
            #expect(try Data(contentsOf: got.appendingPathComponent(f)) == Data(contentsOf: want.appendingPathComponent(f)), "\(f)")
        }
    }

    @Test func convertsAsThePythonTool() throws {
        let models = try Self.temp()
        defer { try? FileManager.default.removeItem(at: models) }
        let hub = FakeHub(root: Self.fixture("models/synthetic-llama"))
        hub.extra = [HubFile(path: "modeling_evil.py", size: 10, gitOID: "1", sha256: nil)]
        let f = try ModelFetcher(instance: Self.instance(#"{"int4": {"linears": true, "head": true}}"#), format: "int4",
                                 modelsDirectory: models, hub: hub, hubCache: nil)
        let dst = try f.run()
        #expect(dst == models.appendingPathComponent("test-model/int4"))
        try Self.sameFiles(dst, Self.fixture("models/synthetic-llama-int4"))
        #expect(!hub.requested.contains { $0.hasSuffix(".py") })
        #expect(!FileManager.default.fileExists(atPath: models.appendingPathComponent("test-model/int4.partial").path))
        let info = try JSONDecoder().decode(ModelCatalog.ConvertedInfo.self, from: Data(contentsOf: dst.appendingPathComponent("metalchicken.json")))
        #expect(info == .init(source: "test/model", revision: Self.revision, format: "int4", int4: "experts+linears+head",
                              instance: "test-model"))
        #expect(try InstanceBook(directories: []).instance(for: dst) == nil)
        #expect(ModelSource.of(directory: dst) == ModelSource(repo: "test/model", revision: Self.revision))
    }

    @Test func plainAndF16Formats() throws {
        let models = try Self.temp()
        defer { try? FileManager.default.removeItem(at: models) }
        // Published BF16: copied as is.
        let plain = try ModelFetcher(instance: Self.instance(#"{"bf16": {}}"#), format: "bf16", modelsDirectory: models,
                                     hub: FakeHub(root: Self.fixture("models/synthetic-llama")), hubCache: nil).run()
        try Self.sameFiles(plain, Self.fixture("models/synthetic-llama"))
        // Published F16: written BF16, as quantize_int4.py --bf16.
        try FileManager.default.removeItem(at: plain)
        let f16 = try ModelFetcher(instance: Self.instance(#"{"bf16": {}}"#), format: "bf16", modelsDirectory: models,
                                   hub: FakeHub(root: Self.fixture("convert/llama-f16")), hubCache: nil).run()
        try Self.sameFiles(f16, Self.fixture("convert/llama-f16-bf16"))
        // A bundled chat template for a source without one.
        let q = try ModelFetcher(instance: Self.instance(#"{"int4": {}}"#, chatTemplate: "qwen4", recipe: "qwen4_moe_text"), format: "int4",
                                 modelsDirectory: models, hub: FakeHub(root: Self.fixture("models/synthetic-qwen4")), hubCache: nil)
        let qd = try q.run()
        try Self.sameFiles(qd, Self.fixture("models/synthetic-qwen4-int4"))
        #expect(throws: ModelFetcher.FetchError.self) {
            try ModelFetcher(instance: Self.instance(#"{"bf16": {}}"#), format: "int4", modelsDirectory: models,
                             hub: FakeHub(root: Self.fixture("models/synthetic-llama")), hubCache: nil)
        }
    }

    /// Files the Hugging Face cache holds are cloned, not downloaded; a
    /// damaged cache entry is downloaded instead.
    @Test func clonesFromTheHubCache() throws {
        let root = try Self.temp()
        defer { try? FileManager.default.removeItem(at: root) }
        let src = Self.fixture("models/synthetic-llama")
        let blobs = root.appendingPathComponent("cache/models--test--model/blobs")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        let weights = src.appendingPathComponent("model.safetensors")
        // The blob a link to the bytes elsewhere (as some caches hold them).
        let elsewhere = root.appendingPathComponent("cache/models--test--model/blobs/f0/real")
        try FileManager.default.createDirectory(at: elsewhere.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: weights, to: elsewhere)
        try FileManager.default.createSymbolicLink(atPath: blobs.appendingPathComponent(try FileHash.sha256(weights)).path,
                                                   withDestinationPath: "f0/real")
        let cfg = src.appendingPathComponent("config.json")
        var bad = try Data(contentsOf: cfg)
        bad[10] ^= 1
        try bad.write(to: blobs.appendingPathComponent(try FileHash.gitOID(cfg)))
        let hub = FakeHub(root: src)
        let dst = try ModelFetcher(instance: Self.instance(#"{"bf16": {}}"#), format: "bf16",
                                   modelsDirectory: root.appendingPathComponent("models"), hub: hub,
                                   hubCache: root.appendingPathComponent("cache")).run()
        try Self.sameFiles(dst, src)
        #expect(!hub.requested.contains("model.safetensors"))
        #expect(hub.requested.contains("config.json"))
    }

    /// A partial download resumes where it stopped; a cancelled fetch
    /// leaves its work and a second run finishes it; a file whose bytes do
    /// not match its hash fails the fetch.
    @Test func resumesCancelsAndChecks() throws {
        let models = try Self.temp()
        defer { try? FileManager.default.removeItem(at: models) }
        let src = Self.fixture("models/synthetic-llama")
        let inst = try Self.instance(#"{"int4": {"linears": true, "head": true}}"#)
        let hub = FakeHub(root: src)
        let f = try ModelFetcher(instance: inst, format: "int4", modelsDirectory: models, hub: hub, hubCache: nil)
        let part = f.staging.appendingPathComponent("source/model.safetensors.part")
        try FileManager.default.createDirectory(at: part.deletingLastPathComponent(), withIntermediateDirectories: true)
        let bytes = try Data(contentsOf: src.appendingPathComponent("model.safetensors"))
        try bytes.prefix(1000).write(to: part)
        #expect(throws: HubError.cancelled) { try f.run(cancelled: { true }) }
        #expect(!FileManager.default.fileExists(atPath: f.destination.path))
        try f.run()
        #expect(hub.offsets["model.safetensors"] == 1000)
        try Self.sameFiles(f.destination, Self.fixture("models/synthetic-llama-int4"))

        let bad = FakeHub(root: src)
        bad.corrupt = ["model.safetensors"]
        let g = try ModelFetcher(instance: inst, format: "int4", modelsDirectory: try Self.temp(), hub: bad, hubCache: nil)
        #expect(throws: ModelFetcher.FetchError.hashMismatch("model.safetensors")) { try g.run() }
        #expect(!FileManager.default.fileExists(atPath: g.destination.path))
    }

    /// A converted shard's source is deleted at once (a large model never
    /// needs its whole download on disk), and a run stopped after it does
    /// not fetch it again.
    @Test func convertedShardsLeaveNoSource() throws {
        let models = try Self.temp()
        defer { try? FileManager.default.removeItem(at: models) }
        let hub = FakeHub(root: Self.fixture("models/synthetic-llama"))
        let f = try ModelFetcher(instance: Self.instance(#"{"int4": {"linears": true, "head": true}}"#), format: "int4",
                                 modelsDirectory: models, hub: hub, hubCache: nil)
        final class Flag: @unchecked Sendable { var on = false }
        let converted = Flag()
        #expect(throws: HubError.cancelled) {
            try f.run(progress: { if $0.phase == .converting { converted.on = true } }, cancelled: { converted.on })
        }
        #expect(!FileManager.default.fileExists(atPath: f.staging.appendingPathComponent("source/model.safetensors").path))
        #expect(FileManager.default.fileExists(atPath: f.staging.appendingPathComponent("out/model.safetensors").path))
        hub.requested = []
        try f.run()
        #expect(!hub.requested.contains("model.safetensors"))
        try Self.sameFiles(f.destination, Self.fixture("models/synthetic-llama-int4"))
    }

    /// The token goes to the hub's own host only, and comes off a
    /// redirect to any other host (the file CDN's links are signed).
    @Test func tokenGoesOnlyToTheHub() throws {
        let c = HubClient(endpoint: URL(string: "https://huggingface.co")!, token: "secret")
        #expect(c.request(URL(string: "https://huggingface.co/a/b/resolve/x/config.json")!)
            .value(forHTTPHeaderField: "Authorization") == "Bearer secret")
        #expect(c.request(URL(string: "https://cdn-lfs.hf.co/x")!).value(forHTTPHeaderField: "Authorization") == nil)
        #expect(c.request(URL(string: "https://huggingface.co/x")!).value(forHTTPHeaderField: "User-Agent") == "metalchicken/1")
        #expect(c.request(URL(string: "https://huggingface.co/x")!, range: 100).value(forHTTPHeaderField: "Range") == "bytes=100-")
        let d = HubClient.Delegate(hubHost: "huggingface.co")
        let session = URLSession(configuration: .ephemeral)
        let task = session.dataTask(with: URL(string: "https://huggingface.co/x")!)
        let response = HTTPURLResponse(url: URL(string: "https://huggingface.co/x")!, statusCode: 302, httpVersion: nil, headerFields: nil)!
        for (target, kept) in [("https://cas-bridge.xethub.hf.co/blob", false), ("https://huggingface.co/api/x", true)] {
            var r = URLRequest(url: URL(string: target)!)
            r.setValue("Bearer secret", forHTTPHeaderField: "Authorization")
            var out: URLRequest?
            d.urlSession(session, task: task, willPerformHTTPRedirection: response, newRequest: r) { out = $0 }
            #expect((out?.value(forHTTPHeaderField: "Authorization") != nil) == kept, "\(target)")
        }
        // File paths are percent-encoded segment by segment.
        #expect(HubClient.encoded("dir/a b#c.json") == "dir/a%20b%23c.json")
    }
}
