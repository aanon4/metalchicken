import Foundation
import Testing
@testable import MetalChicken

/// Draft models as files: what their config.json may say, converting, downloading beside
/// the model, and finding the installed one.
@Suite struct InstalledDraftTests {
    static let rev = ModelFetcherTests.revision, draftRev = String(repeating: "cd34", count: 10)

    static func config(_ name: String) throws -> JSONObject {
        try JSONObject.parse(Data(contentsOf: BlockDraftTests.directory(name).appendingPathComponent("config.json"))) as! JSONObject
    }

    static func object(_ text: String) throws -> JSONObject { try JSONObject.parse(Data(text.utf8)) as! JSONObject }

    static func json(draft: Bool = true, config: String = "") -> String {
        let d = draft ? #", "draft": {"repo": "test/draft", "revision": "\#(draftRev)"\#(config)}"# : ""
        return #"{"instance": 1, "repo": "test/model", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}\#(d)}"#
    }

    static func instance(draft: Bool = true, config: String = "") throws -> ModelInstance {
        try ModelInstance(name: "test-model", json: Data(json(draft: draft, config: config).utf8))
    }

    @Test func readsAndRefusesConfigs() throws {
        let arch = try ModelArchitecture.load(directory: TestPaths.fixtures.appendingPathComponent("models/synthetic-llama"))
        let hyper = try ModelArchitecture.load(directory: TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4"))
        func parse(_ c: JSONObject, _ a: ModelArchitecture) throws -> BlockDraftSpec {
            try BlockDraftSpec.parse(json: Data(JSONText.pretty(c).utf8), for: a)
        }
        let c = try Self.config("llama"), s = try parse(c, arch)
        #expect(s.blockSize == 6 && s.guesses == 5 && !s.causal && s.convTaps == 2 && s.selectorTopK == 6 && s.maskToken == 255)
        #expect(s.reads == [.init(source: .residual, layer: 1), .init(source: .residual, layer: 2)])
        #expect(try parse(Self.config("qwen4"), hyper).reads.allSatisfy { $0.source == .mixerInput })
        let f = c["dflash_config"] as! JSONObject
        let bad: [(String, JSONObject)] = [
            ("hidden size", c.setting("hidden_size", 32)), ("vocabulary", c.setting("vocab_size", 128)),
            ("draft_vocab_size", c.setting("draft_vocab_size", 100)), ("hidden_act", c.setting("hidden_act", "gelu")),
            ("sliding_window", c.setting("sliding_window", NSNull()).setting("layer_types", ["sliding_attention"])), ("sliding_window", c.setting("sliding_window", 0)),
            ("layer_types", c.setting("layer_types", ["other_attention"])), ("not a DFlash draft", c.setting("architectures", ["LlamaForCausalLM"])),
            ("rope_type", c.setting("rope_scaling", try Self.object(#"{"rope_type": "linear", "factor": 2}"#))), ("partial_rotary", c.setting("partial_rotary_factor", 0.5)),
            ("new_key", c.setting("dflash_config", f.setting("new_key", 1))), ("projector_type", c.setting("dflash_config", f.setting("projector_type", "mlp"))),
            ("no such row", c.setting("dflash_config", f.setting("target_layer_ids", [0, 40]))),
            ("sizes", c.setting("dflash_config", f.setting("block_size", 1))), ("sizes", c.setting("dflash_config", f.setting("selector_top_k", 0))),
            ("target_hidden_reduction", c.setting("dflash_config", f.setting("target_hidden_reduction", "sum"))),
        ]
        for (word, x) in bad {
            #expect(throws: ConfigError.self, "\(word)") { try parse(x, arch) }
            do { _ = try parse(x, arch) } catch { #expect("\(error)".contains(word), "\(word): \(error)") }
        }
        // The first DFlash drafts: biases, YaRN, the block's size outside, and the whole conversation, of which a part must do.
        let first = try parse(Self.config("llama-first-wide"), arch)
        #expect(first.attention.qkvBias && first.attention.outputBias && first.blockSize == 8 && !first.causal && first.convTaps == 0 && first.selectorRank == 0)
        #expect(first.window == BlockDraftSpec.fullWindow && first.attention.rope!.attentionFactor > 1.3)
        #expect(!s.attention.qkvBias && s.window == 2048)
        let kinds = ["full_attention", "sliding_attention"]
        #expect(try parse(c.setting("layer_types", kinds), arch).window == 2048)
        #expect(try parse(c.setting("use_sliding_window", false), arch).window == BlockDraftSpec.fullWindow)
        #expect(try parse(c.setting("sliding_window", NSNull()), arch).window == BlockDraftSpec.fullWindow)
        // Several streams: how a layer's row is made of them has to be said.
        #expect(throws: ConfigError.self) { try parse(try Self.config("qwen4").setting("dflash_config",
            (try Self.config("qwen4")["dflash_config"] as! JSONObject).setting("target_hidden_reduction", NSNull())), hyper) }
    }

    @Test func instancesNameTheirDraft() throws {
        let i = try Self.instance(config: #", "config": {"dflash_config": {"target_hidden_reduction": "next_layer_mix"}}"#)
        #expect(i.draft?.repo == "test/draft" && i.draft?.revision == Self.draftRev && i.draft?.config != nil)
        #expect(try Self.instance(draft: false).draft == nil)
        for d in [#"{"repo": "x/y"}"#, #"{"repo": "x/y", "revision": "main"}"#, #"{"repo": "x/y", "revision": "\#(Self.draftRev)", "other": 1}"#] {
            #expect(throws: (any Error).self, "\(d)") {
                try ModelInstance(name: "t", json: Data(#"{"instance": 1, "repo": "a/b", "revision": "\#(Self.rev)", "recipe": "llama", "formats": {"bf16": {}}, "draft": \#(d)}"#.utf8))
            }
        }
        for n in ["qwen4-35b-a3b", "gpt-oss-20b"] { #expect(try InstanceBook.bundled.get().instance(named: n)?.draft != nil) }
    }

    /// Matrices int4, everything else bit for bit; the settings of the instance written in; it runs, and
    /// guesses mostly as the BF16 one.
    @Test(arguments: BlockDraftTests.names) func converts(name: String) throws {
        let dir = try ModelFetcherTests.temp()
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = BlockDraftTests.directory(name), dst = dir.appendingPathComponent("draft")
        let c = try BlockDraftConverter(settings: try Self.object(#"{"dflash_config": {"mask_token_id": 7}}"#))
        #expect(BlockDraftConverter.isDraft(config: try Data(contentsOf: src.appendingPathComponent("config.json"))))
        try c.convertAll(source: src, into: dst, info: .init(source: "test/draft", revision: Self.draftRev, instance: "test-model"))
        let info = try JSONDecoder().decode(ModelCatalog.ConvertedInfo.self, from: Data(contentsOf: dst.appendingPathComponent("metalchicken.json")))
        #expect(info == .init(source: "test/draft", revision: Self.draftRev, format: "int4", int4: "draft+fitted", instance: "test-model"))
        let a = try SafeTensorsFile(url: src.appendingPathComponent("model.safetensors")), b = try SafeTensorsFile(url: dst.appendingPathComponent("model.safetensors"))
        var packed = 0
        for (n, t) in a.tensors {
            if b.tensors[n] != nil { #expect(try a.bytes(n).elementsEqual(b.bytes(n)), "\(n)"); continue }
            packed += 1
            #expect(t.shape.count == 2 && n.hasSuffix(".weight") && b.tensors[n + "_packed"] != nil && b.tensors[n + "_scale"] != nil, "\(n)")
        }
        #expect(packed > 10 && b.tensors["candidate_selector.predecessor_codebook"]?.shape == a.tensors["candidate_selector.predecessor_codebook"]?.shape)
        let s = try BlockDraftTests.Setup(name)
        let spec = try BlockDraftSpec.load(directory: dst, for: s.model.arch)
        #expect(spec.maskToken == 7 && spec.reads == s.draft.spec.reads && spec.quantization != nil)
        _ = try BlockDraft(directory: dst, for: s.model.arch, context: s.ctx)
    }

    /// A model folder and its draft, as `metalchicken get` leaves them.
    static func models(_ root: URL, _ inst: ModelInstance) throws -> URL {
        let hub = FakeHub(root: ModelFetcherTests.fixture("models/synthetic-llama")), drafts = FakeHub(root: BlockDraftTests.directory("llama"))
        #expect(!ModelFetcher.hasDraft(inst, in: root))
        let dir = try ModelFetcher(instance: inst, format: "bf16", modelsDirectory: root, hub: hub, hubCache: nil).run()
        let f = try #require(ModelFetcher(draftOf: inst, modelsDirectory: root, hub: drafts, hubCache: nil))
        let at = try f.run()
        #expect(at == root.appendingPathComponent("test-model/draft") && ModelFetcher.hasDraft(inst, in: root))
        #expect(try FileManager.default.contentsOfDirectory(atPath: at.deletingLastPathComponent().path).sorted() == ["bf16", "draft"])
        return dir
    }

    @Test func fetchedAndFound() throws {
        let root = try ModelFetcherTests.temp()
        defer { try? FileManager.default.removeItem(at: root) }
        let inst = try Self.instance(), book = try ModelCatalogTests.book(["test-model": Self.json()]), fm = FileManager.default
        #expect(ModelFetcher(draftOf: try Self.instance(draft: false), modelsDirectory: root) == nil)
        let dir = try Self.models(root, inst), at = root.appendingPathComponent("test-model/draft")
        #expect(BlockDraft.installed(for: dir, instances: book)?.standardizedFileURL == at.standardizedFileURL)
        // Through a link to the model's folder too.
        let link = root.appendingPathComponent("link")
        try fm.createSymbolicLink(at: link, withDestinationURL: dir)
        #expect(BlockDraft.installed(for: link, instances: book) != nil)
        #expect(BlockDraft.installed(for: dir, instances: try ModelCatalogTests.book(["test-model": Self.json(draft: false)])) == nil)

        let ctx = try MetalContext.accurate()
        var notes: [String] = []
        func load(_ d: DraftChoice, _ m: SystemMemory = .current) throws -> MetalChicken.Model {
            try .load(directory: dir, draft: d, context: ctx, memory: m, instances: book) { notes.append($0) }
        }
        let m = try load(.installed)
        #expect(m.blockDraft?.source == ModelSource(repo: "test/draft", revision: Self.draftRev))
        #expect(try load(.none).blockDraft == nil && load(.folder(at)).blockDraft != nil && notes.isEmpty)
        #expect(try MetalChicken.Model(directory: dir, context: ctx).blockDraft == nil)
        // Locked with the model.
        let r = m.lockWeights()
        #expect(r.locked == m.weights.lockedBytes + m.blockDraft!.weights.lockedBytes && m.blockDraft!.weights.lockedBytes > 0 && r.shortage == nil)
        m.unlockWeights()
        #expect(m.weights.lockedBytes == 0 && m.blockDraft!.weights.lockedBytes == 0)
        // Of another revision: not this model's. Damaged: left out, with a word.
        let info = at.appendingPathComponent("metalchicken.json"), good = try Data(contentsOf: info)
        try ModelCatalog.ConvertedInfo(source: "test/draft", revision: Self.rev).write(to: at)
        #expect(BlockDraft.installed(for: dir, instances: book) == nil && !ModelFetcher.hasDraft(inst, in: root))
        try good.write(to: info)
        try Data("{}".utf8).write(to: at.appendingPathComponent("config.json"))
        #expect(try load(.installed).blockDraft == nil && notes.count == 1)
        #expect(throws: (any Error).self) { try load(.folder(at)) }
    }

    /// The app: the draft model follows the model's download, is served with it, and goes with its last copy.
    @Test func hostFetchesItToo() async throws {
        let t = try ModelHostTests.Setup(), fm = FileManager.default
        let book = try ModelCatalogTests.book(["llama": #"""
            {"instance": 1, "repo": "test/llama", "revision": "\#(ModelCatalogTests.revA)", "recipe": "llama", "formats": {"bf16": {}},
             "verified": [{"format": "bf16", "against": "x", "date": "2026-12-30"}], "draft": {"repo": "test/draft", "revision": "\#(Self.draftRev)"}}
            """#])
        let models = t.models, hub = t.hub, drafts = FakeHub(root: BlockDraftTests.directory("llama"))
        let host = ModelHost(settingsFile: t.settingsFile, stepTimes: nil,
                             catalog: { ModelCatalog(instances: book, modelsDirectories: [models], gpuBudget: 64 << 30) },
                             tokenizer: { _ in CompletionServerTests.ByteTokenizer() }, instances: { book },
                             fetcher: { i, f in
                                 f == BlockDraft.folder ? ModelFetcher(draftOf: i, modelsDirectory: models, hub: drafts, hubCache: nil)!
                                     : try ModelFetcher(instance: i, format: f, modelsDirectory: models, hub: hub, hubCache: nil)
                             })
        #expect(host.catalog().entry("llama")?.draft == .init(repo: "test/draft", directory: nil))
        drafts.corrupt = ["model.safetensors"]
        try host.download("llama:bf16")
        host.waitForDownloads(); host.waitForDownloads()
        // The model is here whatever became of the draft; that is tried again.
        #expect(host.catalog().resolve("llama:bf16") != nil && host.snapshot().downloads.map(\.id) == ["llama:draft"])
        #expect(host.snapshot().downloads.first?.state == .failed)
        drafts.corrupt = []
        try host.download("llama:draft")
        host.waitForDownloads()
        let at = models.appendingPathComponent("llama/draft")
        #expect(host.snapshot().downloads.isEmpty && host.catalog().entry("llama")?.draft?.directory?.standardizedFileURL == at.standardizedFileURL)
        #expect(host.catalog().entry("llama")?.copies.count == 1)
        #expect(throws: ModelHost.HostError.alreadyHere("llama:draft")) { try host.download("llama:draft") }
        #expect(throws: ModelHost.HostError.notOffered("mla:draft")) { try host.download("mla:draft") }
        try host.delete("llama:bf16")
        #expect(!fm.fileExists(atPath: models.appendingPathComponent("llama").path))
    }
}
