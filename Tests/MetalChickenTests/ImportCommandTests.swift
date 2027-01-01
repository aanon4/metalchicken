import Foundation
import Testing
@testable import MetalChicken

/// `metalchicken import` on a model that is not downloaded (ImportCommand,
/// WeightImport): headers from a stand-in hub, recipes fitted to the tensors,
/// with and without transformers' probe.
@Suite(.serialized) struct ImportCommandTests {
    static let models = TestPaths.fixtures.appendingPathComponent("models")

    /// A folder as a hub repo; counts the bytes read.
    final class FolderHub: HubHeaders, @unchecked Sendable {
        let dir: URL
        let lock = NSLock()
        var read = 0
        init(_ dir: URL) { self.dir = dir }
        func commit(repo: String, revision: String) throws -> String { String(repeating: "a", count: 40) }
        func files(repo: String, revision: String) throws -> [HubFile] {
            try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted().map { n in
                let size = try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(n).path)[.size] as! NSNumber
                return HubFile(path: n, size: size.int64Value, gitOID: nil, sha256: nil)
            }
        }
        func bytes(repo: String, revision: String, path: String, offset: Int, count: Int) throws -> Data {
            let d = try Data(contentsOf: dir.appendingPathComponent(path)).dropFirst(offset).prefix(count)
            lock.withLock { read += d.count }
            return Data(d)
        }
    }

    static func temp() throws -> URL {
        let u = FileManager.default.temporaryDirectory.appendingPathComponent("draft-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    /// A copy of a fixture model with its config changed.
    static func copy(_ name: String, _ change: (inout [String: Any]) -> Void) throws -> URL {
        let to = try temp().appendingPathComponent("model")
        try FileManager.default.copyItem(at: models.appendingPathComponent(name), to: to)
        let c = to.appendingPathComponent("config.json")
        var o = try JSONSerialization.jsonObject(with: Data(contentsOf: c)) as! [String: Any]
        change(&o)
        try JSONSerialization.data(withJSONObject: o).write(to: c)
        return to
    }

    static func run(_ dir: URL, probe: ((URL, URL, String?, String?) throws -> Void)? = nil, hide: Set<String> = [])
        throws -> (outcome: ImportCommand.Outcome, out: URL, log: [String]) {
        var c = ImportCommand(source: "org/Some-Model")
        c.hub = FolderHub(dir)
        c.check = probe != nil
        c.probe = probe
        c.hide = hide
        let out = try temp()
        c.output = out
        nonisolated(unsafe) var lines: [String] = []
        let r = try c.run { lines.append($0) }
        return (r, out, lines)
    }

    /// Every fixture's own recipe gives every tensor a place, and the sparse
    /// files say what the real ones do.
    @Test func recipesFitTheirWeights() throws {
        let ctx = try MetalContext.accurate(), fm = FileManager.default
        var n = 0
        for name in try fm.contentsOfDirectory(atPath: Self.models.path).sorted() {
            let dir = Self.models.appendingPathComponent(name)
            guard fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) else { continue }
            let hub = FolderHub(dir), to = try Self.temp()
            defer { try? fm.removeItem(at: to) }
            let files = try hub.files(repo: "", revision: "").filter { $0.path.hasSuffix(".safetensors") }
            try WeightHeaders.fetch(files, repo: "", revision: "", hub: hub, to: to, first: 100)   // in two reads
            let real = try WeightStore(directory: dir), sparse = try WeightStore(directory: to)
            #expect(real.tensorNames == sparse.tensorNames)
            for t in real.tensorNames { #expect(try real.info(t).shape == sparse.info(t).shape) }
            #expect(hub.read < files.reduce(0) { $0 + Int($1.size) })
            let fit = WeightFit(try ModelArchitecture.load(directory: dir).jsonValue, store: sparse, context: ctx)
            #expect(fit.fits, "\(name): \(fit)")
            n += 1
        }
        #expect(n > 20)
    }

    /// F16 reads as the BF16 the converter makes.
    @Test func halfHeadersReadAsBF16() throws {
        let dir = try Self.temp()
        let json = Data(#"{"a.weight":{"dtype": "F16","shape":[4,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[16,20]}}"#.utf8)
        let header = withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json
        try WeightHeaders.write(header, size: header.count + 20, to: dir.appendingPathComponent("x.safetensors"))
        let s = try WeightStore(directory: dir)
        #expect(try s.info("a.weight").dtype == .bf16 && s.info("a.weight").shape == [4, 2] && s.info("b").dtype == .f32)
        #expect(throws: ImportError.self) { try WeightHeaders.write(header.dropLast(), size: 200, to: dir.appendingPathComponent("y.safetensors")) }
    }

    /// gpt-oss's class saves fused, transposed experts: split without
    /// quantising (also `metalchicken convert --floats`), value for value.
    @Test func fusedExpertsAreSplit() throws {
        let src = TestPaths.fixtures.appendingPathComponent("convert/gpt-oss-float")
        let tiny = try Self.temp().appendingPathComponent("tiny")
        try FileManager.default.copyItem(at: src, to: tiny)
        try ImportCommand.splitExperts(in: tiny)
        let was = try WeightStore(directory: src), now = try WeightStore(directory: tiny)
        #expect(!now.tensorNames.contains(where: ImportCommand.isFused))
        let p = "model.layers.0.mlp.experts."
        let s = try was.info(p + "gate_up_proj").shape, (h, w) = (s[1], s[2])       // [E, H, 2I]
        let fused = try was.floats(p + "gate_up_proj"), gate = try now.floats(p + "1.gate_proj.weight"), up = try now.floats(p + "1.up_proj.weight")
        #expect(try now.info(p + "1.up_proj.weight").shape == [w / 2, h])
        for r in 0..<w / 2 { for c in 0..<h where gate[r * h + c] != fused[(h + c) * w + 2 * r] || up[r * h + c] != fused[(h + c) * w + 2 * r + 1] {
            Issue.record("(\(r), \(c))"); return
        } }
        let down = try was.floats(p + "down_proj"), i = try was.info(p + "down_proj").shape[1]   // [E, I, H]
        let d1 = try now.floats(p + "1.down_proj.weight")
        #expect((0..<h).allSatisfy { r in (0..<i).allSatisfy { d1[r * i + $0] == down[(i + $0) * h + r] } })
        let fit = WeightFit(try ModelArchitecture.load(directory: tiny).jsonValue, store: now, context: try MetalContext.accurate())
        #expect(fit.fits, "\(fit)")
    }

    /// A causal model wrapped whole ("language_model.model.",
    /// "language_model.lm_head": Kimi K2.6, Mistral Small 4) runs as the
    /// same weights without the wrapper, converted with an int4 head too.
    @Test func wrappedDecoderNames() throws {
        let plain = Self.models.appendingPathComponent("synthetic-mla")
        let wrapped = try Self.copy("synthetic-mla") { _ in }
        for f in try FileManager.default.contentsOfDirectory(atPath: wrapped.path) where f.hasSuffix(".safetensors") {
            let u = wrapped.appendingPathComponent(f), d = try Data(contentsOf: u)
            let n = Int(d.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
            var h = String(decoding: d[8..<8 + n], as: UTF8.self)
            h = h.replacingOccurrences(of: "\"model.", with: "\"language_model.model.")
                .replacingOccurrences(of: "\"lm_head", with: "\"language_model.lm_head")
            while h.utf8.count % 8 != 0 { h += " " }
            var size = UInt64(h.utf8.count)
            try (Data(bytes: &size, count: 8) + Data(h.utf8) + d[(8 + n)...]).write(to: u)
        }
        #expect(try WeightStore(directory: wrapped).tensorNames.contains("language_model.lm_head.weight"))
        let ctx = try MetalContext.accurate(), prompt = [1, 7, 42, 9, 100, 3]
        func text(_ dir: URL) throws -> [Int] {
            let m = try Model(directory: dir, context: ctx)
            return try m.makeSession(maxContext: 64).generateGreedy(prompt: prompt, maxNewTokens: 20, stopAtEOS: false)
        }
        #expect(try text(wrapped) == text(plain))
        func int4(_ src: URL) throws -> URL {
            let to = try Self.temp().appendingPathComponent("int4")
            let c = try Converter(config: Data(contentsOf: src.appendingPathComponent("config.json")), options: .init(head: true))
            _ = try c.convertAll(source: src, into: to, info: .init(), chatTemplate: nil) { _, _, _ in }
            return to
        }
        let q = try int4(wrapped)
        #expect(try WeightStore(directory: q).tensorNames.contains("language_model.lm_head.weight_packed"))
        #expect(try text(q) == text(int4(plain)))
    }

    /// Layers whose routers differ are refused, not run as the first one.
    @Test func differingExpertBlocksAreRefused() throws {
        let a = try ModelArchitecture.load(directory: Self.models.appendingPathComponent("synthetic-mla"))
        #expect(a.unsupportedFeatures.isEmpty)
        var layers = try a.jsonValue.layerList
        let i = try #require(layers.lastIndex { !$0.at(["ffn", "moe"]).isNull })
        let path = ["ffn", "moe", "router", "routedScalingFactor"]
        #expect(layers[i].at(path) != .num(7))
        layers[i] = layers[i].setting(path, .num(7))
        let b = try ModelArchitecture.fromJSON(Data(try a.jsonValue.settingLayers(layers).canonical.utf8))
        #expect(b.unsupportedFeatures == ["expert blocks that differ between layers"])
    }

    /// Mistral 4's growing queries: the context ends where they start.
    @Test func positionScaleLimitsTheContext() throws {
        func positions(_ beta: Double?, original: Int) throws -> Int {
            let dir = try Self.copy("synthetic-mla") { c in
                var r: [String: Any] = ["rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": original]
                r["llama_4_scaling_beta"] = beta
                c["rope_scaling"] = nil
                c["rope_parameters"] = r
                c["max_position_embeddings"] = 256
            }
            return try ModelArchitecture.load(directory: dir).maxPositionEmbeddings
        }
        #expect(try positions(0.1, original: 64) == 64)
        #expect(try positions(0.1, original: 512) == 256)
        #expect(try positions(0, original: 64) == 256)
        #expect(try positions(nil, original: 64) == 256)
    }

    /// Weights nothing reads, and weights that are missing, are named.
    @Test func misfitsAreNamed() throws {
        let ctx = try MetalContext.accurate()
        let glm4 = Self.models.appendingPathComponent("synthetic-glm4"), store = try WeightStore(directory: glm4)
        let arch = try ModelArchitecture.load(directory: glm4).jsonValue
        let pre = WeightFit(arch.setting(["norm", "placement"], .null), store: store, context: ctx)
        #expect(!pre.fits && pre.error == nil && pre.unused.keys.sorted()
                == ["model.layers.N.post_mlp_layernorm.weight", "model.layers.N.post_self_attn_layernorm.weight"])
        let biased = WeightFit(arch.setting(["mlpBias"], .bool(true)), store: store, context: ctx)
        #expect(biased.error?.contains("bias") == true)
        #expect(WeightFit.pattern("model.layers.12.experts.3.w1.weight") == "model.layers.N.experts.N.w1.weight")
    }

    /// A model type nobody knows: the recipe that fits is drafted, marked
    /// unverified, and reads the config as the recipe it came from.
    @Test(arguments: ["synthetic-qwen3", "synthetic-olmo2"])
    func unknownTypeIsDraftedUnverified(_ name: String) throws {
        let dir = try Self.copy(name) { $0["model_type"] = "newcomer"; $0["mystery"] = 3 }
        let r = try Self.run(dir) { _, _, _, _ in throw ReferencePython.Unsupported(why: "no such class") }
        #expect(r.outcome == .unverified)
        #expect(r.log.contains { $0.hasPrefix("UNVERIFIED") && $0.contains("no such class") })
        #expect(r.log.contains { $0.contains("config keys nothing reads") && $0.contains("mystery") })
        let inst = try ModelInstance(name: "some-model", json: Data(contentsOf: r.out.appendingPathComponent("Instances/some-model.json")))
        #expect(inst.description?.hasPrefix("UNVERIFIED") == true && inst.repo == "org/Some-Model")
        var files = try RecipeBook.bundled.get().files
        files["newcomer"] = try Recipe.File(name: "newcomer", json: Data(contentsOf: r.out.appendingPathComponent("Recipes/newcomer.json")))
        let got = try ModelArchitecture.parse(json: Data(contentsOf: dir.appendingPathComponent("config.json")), recipes: RecipeBook(files: files), instance: inst)
        let want = try ModelArchitecture.load(directory: Self.models.appendingPathComponent(name)).jsonValue
        func plain(_ a: RValue) -> RValue { a.setting(["family"], .null).setting(["modelType"], .null) }
        #expect(plain(try got.jsonValue).firstDifference(plain(want)) == nil)
    }

    /// Nothing fits, or the logits disagree: nothing is written.
    @Test func misfitsWriteNothing() throws {
        let dir = try Self.copy("synthetic-qwen3") { $0["model_type"] = "newcomer"; $0["hidden_size"] = 48 }
        let r = try Self.run(dir)
        #expect(r.outcome == .failed)
        #expect(try FileManager.default.contentsOfDirectory(atPath: r.out.path).isEmpty)
        // It says what there is instead.
        #expect(r.log.contains { $0.contains("layers.N for N = 0-") && $0.contains("self_attn.q_proj.weight [") })
        // transformers agrees with a recipe the weights do not fit.
        let probe = TestPaths.fixtures.appendingPathComponent("probes/smollm3")
        let r2 = try Self.run(Self.models.appendingPathComponent("synthetic-qwen3")) { _, out, _, _ in
            try? FileManager.default.removeItem(at: out)
            try FileManager.default.copyItem(at: probe, to: out)
        }
        #expect(r2.outcome == .failed && r2.log.contains { $0.contains("not with the weights") })
        #expect(!FileManager.default.fileExists(atPath: r2.out.appendingPathComponent("Instances").path))
    }

    /// Layers of one kind together, and the config keys no recipe names.
    @Test func contentsAreListedByKindOfLayer() throws {
        let store = try WeightStore(directory: Self.models.appendingPathComponent("synthetic-dory2"))
        let lines = WeightContents(store).lines
        #expect(lines.contains { $0.hasPrefix("model.layers.N for N = 0: ") && $0.contains("mixer.A_log [4]") })
        #expect(lines.contains { $0.contains("N = 2, 5: ") && $0.contains("loop_conditioning.down_proj.weight [12, 64]") })
        #expect(lines.last?.hasPrefix("outside the layers: ") == true && lines.last!.contains("model.state_update.proj.weight [64, 64]"))
        #expect(WeightContents.ranges([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8")
        let book = try RecipeBook.bundled.get()
        #expect(book.unknownKeys(["n_recurrent_loops": .num(2), "mystery": .num(1), "use_cache": .bool(true)]) == ["mystery"])
    }

    @Test func sources() throws {
        #expect(ImportCommand.parse("org/Na.me-1")! == ("org/Na.me-1", "main"))
        #expect(ImportCommand.parse("https://huggingface.co/org/name@v1")! == ("org/name", "v1"))
        for bad in ["name", "a/b/c", "../x", "a/..", "a/b@", "a/b@../c", "a/b?x", "/a/b", "a/b c"] { #expect(ImportCommand.parse(bad) == nil, "\(bad)") }
        let dir = try Self.temp()
        try Data("{}".utf8).write(to: dir.appendingPathComponent("params.json"))
        #expect { try Self.run(dir) } throws: { "\($0)".contains("params.json") }
    }

    /// The program runner: output lines, status, only the given environment.
    @Test func programsRun() throws {
        nonisolated(unsafe) var lines: [String] = []
        let (status, tail) = try ReferencePython.run(URL(fileURLWithPath: "/bin/sh"), ["-c", "echo one; echo two >&2; printf $X$USER; exit 3"],
                                                     environment: ["X": "three"]) { lines.append($0) }
        #expect(status == 3 && tail == ["one", "two", "three"] && lines == tail)
        let env = ReferencePython(directory: URL(fileURLWithPath: "/x"), log: { _ in }).environment
        #expect(env["HF_TOKEN"] == nil && env["HF_HUB_OFFLINE"] == "1" && env["UV_CACHE_DIR"] == "/x/cache")
        let lock = try String(contentsOf: ReferencePython.resources.appendingPathComponent("requirements.lock"), encoding: .utf8)
        for l in lock.split(separator: "\n") where l.contains("==") { #expect(l.hasSuffix("\\"), "no hash: \(l)") }
        #expect(lock.contains("transformers==") && lock.contains("torch=="))
    }
}
