import Foundation
import Testing
@testable import MetalChicken

/// `metalchicken import` (Import/): the search over the engine's switches and the
/// recipe and instance it writes, on committed probes of three real
/// checkpoints (Fixtures/probes, made by Reference/import_probe.py:
/// transformers' own class on a tiny random model of the checkpoint's
/// config, with the logits of each layer prefix).
@Suite(.serialized) struct ImportTests {
    static func probe(_ name: String) throws -> ImportProbe {
        try ImportProbe(directory: TestPaths.fixtures.appendingPathComponent("probes/\(name)"))
    }

    static func draft(_ name: String, hide: Set<String> = []) throws -> (ImportProbe, Importer, Importer.Result, Importer.Proposal) {
        let p = try probe(name)
        let d = try Importer(probe: p, recipes: RecipeBook.bundled.get(), hide: hide, context: MetalContext.accurate())
        let r = try d.run()
        #expect(r.failingLayers == nil, "\(name): \(r.notes)")
        return (p, d, r, try d.emit(r))
    }

    /// The bundled recipes plus the drafted one.
    static func book(with draft: Importer.Proposal) throws -> RecipeBook {
        var files = try RecipeBook.bundled.get().files
        if let name = draft.recipeName, let data = draft.recipe { files[name] = try Recipe.File(name: name, json: data) }
        return try RecipeBook(files: files)
    }

    static func rawConfig(_ p: ImportProbe) throws -> Data {
        try JSONSerialization.data(withJSONObject: RValue.obj(p.rawConfig).json)
    }

    static func instance(_ draft: Importer.Proposal) throws -> ModelInstance {
        try ModelInstance(name: draft.instanceName, json: draft.instance)
    }

    static func allChecksPass(_ draft: Importer.Proposal) {
        #expect(draft.gaps.isEmpty)
        #expect(draft.recipeGeneral)
        // (Defaults matched by a let are fine; a default that differs is not.)
        for c in draft.checks {
            #expect(!c.contains("DIFFER") && !c.contains("disagree") && !c.contains("differs"), "\(c)")
        }
    }

    /// The drafted and the bundled recipe read the real config alike
    /// (family aside: a draft names the class).
    static func sameAsBundled(_ p: ImportProbe, _ d: Importer.Proposal) throws {
        let raw = try rawConfig(p)
        let drafted = try ModelArchitecture.parse(json: raw, recipes: book(with: d)).jsonValue
        let bundled = try ModelArchitecture.parse(json: raw, recipes: RecipeBook.bundled.get()).jsonValue
        #expect(drafted.setting(["family"], .null) == bundled.setting(["family"], .null))
    }

    /// Each probe's bundled recipe claims it and needs no change.
    @Test(arguments: ["qwen3_5", "smollm3", "granite"])
    func bundledRecipesMatchTheProbes(_ name: String) throws {
        let p = try Self.probe(name)
        let d = try Importer(probe: p, recipes: RecipeBook.bundled.get(), context: MetalContext.accurate())
        let r = try d.run()
        #expect(r.base.claimsType && r.changes.isEmpty && r.failingLayers == nil, "\(name): \(r.changeDescriptions)")
        // Its defaults are the config class's: a config.json leaving out
        // any key it reads reads as transformers fills it in.
        let draft = try d.emit(r)
        #expect(draft.recipeName == nil)
        #expect(draft.gaps.isEmpty)
        for c in draft.checks { #expect(!c.contains("DIFFER") && !c.contains("disagree"), "\(name): \(c)") }
    }

    /// Qwen3.5's recipes hidden: from the qwen-hybrid piece (its FFN let
    /// supplied) the search finds the SiLU-gated DeltaNet output, and the
    /// drafted recipe reads the real config exactly as the bundled one.
    @Test func rediscoversQwen35() throws {
        let (p, _, r, d) = try Self.draft("qwen3_5", hide: ["qwen3_5_text", "qwen3_5_moe_text"])
        #expect(r.base.recipe == "qwen-hybrid")
        #expect(r.changeDescriptions == ["layers[*].mixer.gatedDeltaNet.outputGate = \"silu\""])
        Self.allChecksPass(d)
        #expect(d.recipeName == "qwen3_5_text")
        try Self.sameAsBundled(p, d)
        #expect(try Self.instance(d).recipe == "qwen3_5_text")
        // Defaults as Qwen3_5TextConfig's: rope on a quarter of each head
        // (an object default, matched by one of its fields) and 256-wide
        // heads; drafted and bundled read a config without them alike.
        #expect(d.checks.contains { $0.hasPrefix("recipe default of rope_parameters set") && $0.hasSuffix("let partialDefault = 0.25)") })
        #expect(d.checks.contains("recipe default of head_dim set to the class's (256, let headDimDefault = 256)"))
        var bare = p.rawConfig, text = p.rawConfig["text_config"]?.members ?? [:]
        text["rope_parameters"] = nil
        text["head_dim"] = nil
        bare["text_config"] = .obj(text)
        let json = try JSONSerialization.data(withJSONObject: RValue.obj(bare).json)
        let drafted = try ModelArchitecture.parse(json: json, recipes: Self.book(with: d))
        let bundled = try ModelArchitecture.parse(json: json, recipes: RecipeBook.bundled.get())
        let dj = try drafted.jsonValue.setting(["family"], .null), bj = try bundled.jsonValue.setting(["family"], .null)
        #expect(dj == bj)
        if case .attention(let s) = drafted.layers.first(where: { if case .attention = $0.mixer { true } else { false } })?.mixer {
            #expect(s.headDim == 256 && s.rope?.dim == 64 && s.rope?.theta == 10000)
        } else { Issue.record("no attention layer") }
    }

    /// With its recipe present nothing changes: no recipe is written and
    /// the instance names the claiming recipe.
    @Test func claimedTypeNeedsNoRecipe() throws {
        let (_, _, r, d) = try Self.draft("qwen3_5")
        #expect(r.base.recipe == "qwen3_5_text" && r.base.claimsType)
        #expect(r.changes.isEmpty)
        #expect(d.recipeName == nil && d.recipe == nil)
        let i = try Self.instance(d)
        #expect(i.recipe == "qwen3_5_text" && i.repo == "Qwen/Qwen3.5-0.8B")
        #expect(i.revision == "2fc06364715b967f1860aea9cf38778875588b17")
    }

    /// SmolLM3: Llama with rope off on every fourth layer (no_rope_layers,
    /// derived from no_rope_layer_interval when absent); layer_types,
    /// unread, is pinned to the probed values.
    @Test func draftsSmolLM3() throws {
        let (p, _, r, d) = try Self.draft("smollm3", hide: ["smollm3"])
        #expect(r.base.recipe == "llama")
        #expect(r.changeDescriptions == ["layers[i].mixer.attention.rope = null where no_rope_layers[i] == 0"])
        Self.allChecksPass(d)
        try Self.sameAsBundled(p, d)
        let book = try Self.book(with: d)
        // Defaults as SmolLM3Config's, not Llama's: a config without
        // tie_word_embeddings is tied.
        #expect(d.checks.contains("recipe default of tie_word_embeddings set to the class's (true, let tieDefault = true)"))
        #expect(d.checks.contains("recipe default of num_key_value_heads set to the class's (4, let kvHeadsDefault = 4)"))
        var untied = p.rawConfig
        untied["tie_word_embeddings"] = nil
        #expect(try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: RValue.obj(untied).json),
                                            recipes: book).tieWordEmbeddings)
        let a = try ModelArchitecture.parse(json: Self.rawConfig(p), recipes: book)
        let noRope = a.layers.indices.filter { i in
            if case .attention(let s) = a.layers[i].mixer { return s.rope == nil }
            return false
        }
        #expect(noRope == Array(stride(from: 3, to: a.layers.count, by: 4)))
        // Without no_rope_layers the derivation gives the same layers.
        var cfg = p.rawConfig
        cfg["no_rope_layers"] = nil
        let derived = try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: RValue.obj(cfg).json), recipes: book)
        #expect(try derived.jsonValue == a.jsonValue)
        // ... and follows no_rope_layer_interval (not the class default's list).
        cfg["no_rope_layer_interval"] = .num(3)
        let every3 = try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: RValue.obj(cfg).json), recipes: book)
        let noRope3 = every3.layers.indices.filter { i in
            if case .attention(let s) = every3.layers[i].mixer { return s.rope == nil }
            return false
        }
        #expect(noRope3 == Array(stride(from: 2, to: a.layers.count, by: 3)))
        // A sliding layer was never probed: refused.
        cfg = p.rawConfig
        var types = cfg["layer_types"]!.items!
        types[1] = .str("sliding_attention")
        cfg["layer_types"] = .list(types)
        #expect(throws: (any Error).self) {
            try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: RValue.obj(cfg).json), recipes: book)
        }
    }

    /// Granite 4.1 (dense): four scalars wrong at once (embedding, residual
    /// and logit multipliers, attention scale), found by the scalar descent.
    @Test func draftsGranite() throws {
        let (p, _, r, d) = try Self.draft("granite", hide: ["granite"])
        #expect(r.base.recipe == "llama")
        #expect(Set(r.changeDescriptions) == [
            "embeddingScale = identity(embedding_multiplier)", "residualScale = identity(residual_multiplier)",
            "logitScale = reciprocal(logits_scaling)",
            "layers[*].mixer.attention.softmaxScale = identity(attention_multiplier)",
        ])
        Self.allChecksPass(d)
        try Self.sameAsBundled(p, d)
        let a = try ModelArchitecture.parse(json: Self.rawConfig(p), recipes: Self.book(with: d))
        #expect(a.embeddingScale == 12 && a.residualScale == 0.22 && a.logitScale == 0.1)
        if case .attention(let s) = a.layers[0].mixer { #expect(s.softmaxScale == 0.015625) } else { Issue.record("no attention") }
    }

    /// The search notices a wrong reference: perturbed layer-1 logits leave
    /// layer 1 failing with nothing to explain it.
    @Test func reportsWhatItCannotExplain() throws {
        let p = try Self.probe("granite")
        let bad = p.withReference(p.reference.map { $0.enumerated().map { i, v in i % 7 == 0 ? v + 0.5 : v } })
        let r = try Importer(probe: bad, recipes: RecipeBook.bundled.get(), context: MetalContext.accurate()).run()
        #expect(r.failingLayers == 1)
        #expect(!r.notes.isEmpty)
    }
}
