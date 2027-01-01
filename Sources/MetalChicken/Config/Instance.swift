import Foundation

// Model instances: one JSON file per published model (a Hugging Face repo
// at a revision) saying which recipe reads it, what to change for this
// model only (overrides, merged onto the recipe as an extending recipe
// would be), how to get it, and what it was checked against. A model
// folder is matched to its instance by its source: the hub cache's
// models--ORG--NAME/snapshots/REVISION path, or metalchicken.json for a
// converted model. Without an instance a model is read by the recipe for
// its model_type, as before.
//
// File (Instances/<name>.json; unknown keys are errors):
//   instance     1 (the format)
//   repo         "org/name"
//   revision     the commit (40 hex digits)
//   recipe       the recipe that reads it, by name (the file name in
//                Recipes/ without .json)
//   description, license (strings), gated (bool: the repo needs an
//                accepted licence to download)
//   formats      what can be made of it here, by format: {"bf16" | "f32":
//                {} (the published floats; F16 is written BF16), "int4":
//                {"linears", "head", "fitted": bool} (routed experts int4,
//                and with those the plain linears / lm_head; fitted: scales
//                of the least rounding error), "mxfp4": {} (its
//                MXFP4 experts rewritten)}; further int4 conversions are
//                named "int4-VARIANT" (lower case letters, digits, "-":
//                Qwen4's "int4-linears"), each with its own options, no
//                two int4 formats alike: `metalchicken get` and the menu app
//                download and convert it so (into <instance>/<format>);
//                every verified format must be one
//   chatTemplate a bundled chat template (ChatTemplates/NAME.jinja)
//                written into a converted folder whose source has none
//   thinking     how much the model may think, for chat front ends: [{"name",
//                "set": {chat template variable: value}}], least first
//                (Off, Low, Medium, High, whatever the
//                template calls them; Off, On for a switch); the one without "set" is what
//                it does by default; only modes its own template has
//   draft        {"repo", "revision", "config"}: a small model that guesses
//                tokens for this one (`BlockDraftSpec`), downloaded with it;
//                "config" is merged over the draft's own config.json: what
//                its producer left out (how it reads this model's layers)
//   config       values merged over config.json (its text config when
//                nested) before the recipe reads it: what transformers'
//                config class derives that the file leaves out (written
//                by `metalchicken import`)
//   overrides    {"let", "checks", "architecture"} as in a recipe
//   verified     [{format, against, date, test, logits {prompt: max abs
//                error}, greedyTokens, tokenizer, notes}]

/// One of the choices a model's chat template gives about thinking.
public struct ThinkingMode: Sendable, Hashable, Codable {
    /// "Off", "Low", "Medium", "High", ...
    public let name: String
    /// Template variables (`chat_template_kwargs`) that choose it; empty: the default.
    public let set: [String: ModelOption.Value]
    public init(name: String, set: [String: ModelOption.Value] = [:]) { self.name = name; self.set = set }
}

/// A check of an instance against a reference.
public struct InstanceVerification: Sendable, Equatable {
    /// Weights checked: "bf16", "f32", "int4", "mxfp4".
    public let format: String
    /// What it was compared with.
    public let against: String
    public let date: String?
    /// The test that repeats it.
    public let test: String?
    /// Max abs error of the last token's logits, by prompt ("short",
    /// "long", "cross").
    public let logits: [String: Double]
    /// Greedy tokens that matched.
    public let greedyTokens: Int?
    /// Tokenizer cases matched.
    public let tokenizer: Bool
    public let notes: String?
}

/// The draft model that belongs to a model.
public struct DraftSource: Sendable {
    public let repo: String
    public let revision: String
    /// Merged over its config.json (nil: nothing).
    let config: JSONObject?
}

/// One published model and how this engine reads it.
public struct ModelInstance: Sendable {
    public static let format = 1

    /// The file's name (without .json).
    public let name: String
    public let repo: String
    public let revision: String
    /// The recipe that reads it, by name.
    public let recipe: String
    public let description: String?
    public let license: String?
    public let gated: Bool
    /// How each format is made (`ConversionOptions` per format name).
    public let formats: [String: ConversionOptions]
    /// A bundled chat template for a source without one.
    public let chatTemplate: String?
    /// Least first; the default is the one that sets nothing. Empty: nothing to choose.
    public let thinking: [ThinkingMode]
    public let verified: [InstanceVerification]
    public let draft: DraftSource?
    /// Changes for this model only, as an extending recipe (nil: none).
    let overrides: Recipe.File?
    /// Values merged over config.json's (text) config before reading it.
    let config: [String: RValue]

    public var hasOverrides: Bool { overrides != nil }

    /// The format names a conversion can take (and "int4-VARIANT").
    public static let formatNames: Set<String> = ["bf16", "f32", "int4", "mxfp4"]

    /// Whether `f` names an int4 conversion: "int4" or "int4-VARIANT".
    public static func isInt4(_ f: String) -> Bool {
        f == "int4" || (f.hasPrefix("int4-") && f.count > 5 && !f.hasSuffix("-")
                        && f.dropFirst(5).allSatisfy { ("a"..."z").contains($0) || ("0"..."9").contains($0) || $0 == "-" })
    }

    /// The format name of a copy here: its recorded format ("int4", "bf16",
    /// ...) and, for int4, the instance's int4 format whose options give the
    /// recorded scope ("experts+linears+head"); else the recorded format.
    public func formatName(recorded: String, int4 scope: String?) -> String {
        let f = recorded.lowercased()
        guard f == "int4", let scope else { return f }
        return formats.filter { Self.isInt4($0.key) && $0.value.scope == scope }.keys.sorted().first ?? f
    }

    /// The command that downloads and converts it.
    public var howToGet: String { "metalchicken get \(name)" + (formats.count > 1 ? " --format \(formats.keys.sorted().joined(separator: "|"))" : "") }

    /// The formats offered for download: those with a verified entry.
    public var offeredFormats: [String] { formats.keys.filter { isVerified(format: $0) }.sorted() }

    /// Whether a model in `format` ("BF16", "int4", ... as the catalog
    /// names it) was verified.
    public func isVerified(format f: String) -> Bool {
        verified.contains { $0.format.caseInsensitiveCompare(f) == .orderedSame }
    }

    init(name: String, json data: Data) throws {
        func bad(_ m: String) -> InstanceError { InstanceError(instance: name, message: m) }
        let parsed: Any
        do { parsed = try JSONSerialization.jsonObject(with: data) } catch {
            throw bad("not valid JSON: \((error as NSError).userInfo[NSDebugDescriptionErrorKey] ?? error)")
        }
        guard let top = parsed as? [String: Any] else { throw bad("not a JSON object") }
        func only(_ o: [String: Any], _ keys: Set<String>, _ at: String) throws {
            if let extra = o.keys.sorted().first(where: { !keys.contains($0) }) { throw bad("unknown key '\(at)\(extra)'") }
        }
        try only(top, ["instance", "repo", "revision", "recipe", "description", "license", "gated", "formats",
                       "chatTemplate", "thinking", "draft", "config", "overrides", "verified"], "")
        guard top["instance"] as? Int == Self.format else { throw bad("\"instance\" must be \(Self.format)") }
        func string(_ o: [String: Any], _ k: String, required: Bool = false) throws -> String? {
            guard let v = o[k] else {
                if required { throw bad("\(k) is required") }
                return nil
            }
            guard let s = v as? String, !s.isEmpty else { throw bad("\(k): a non-empty string") }
            return s
        }
        self.name = name
        repo = try string(top, "repo", required: true)!
        revision = try string(top, "revision", required: true)!
        func check(_ repo: String, _ revision: String, _ at: String = "") throws {
            guard repo.split(separator: "/").count == 2 else { throw bad("\(at)repo: \"org/name\"") }
            guard revision.count == 40, revision.allSatisfy(\.isHexDigit) else { throw bad("\(at)revision: a 40-digit commit") }
        }
        try check(repo, revision)
        if let d = top["draft"] {
            guard let d = d as? [String: Any] else { throw bad("draft: an object") }
            try only(d, ["repo", "revision", "config"], "draft.")
            let r = try string(d, "repo", required: true)!, v = try string(d, "revision", required: true)!
            try check(r, v, "draft.")
            // Read again with the order of its keys kept.
            let kept = ((try JSONObject.parse(data) as? JSONObject)?["draft"] as? JSONObject)?["config"]
            guard kept == nil || kept is JSONObject else { throw bad("draft.config: an object") }
            draft = DraftSource(repo: r, revision: v, config: kept as? JSONObject)
        } else {
            draft = nil
        }
        recipe = try string(top, "recipe", required: true)!
        description = try string(top, "description")
        license = try string(top, "license")
        chatTemplate = try string(top, "chatTemplate")
        guard top["thinking"] == nil || top["thinking"] is [[String: Any]] else { throw bad("thinking: a list of objects") }
        thinking = try (top["thinking"] as? [[String: Any]] ?? []).map { m in
            try only(m, ["name", "set"], "thinking.")
            let name = try string(m, "name", required: true)!
            guard m["set"] == nil || m["set"] is [String: Any] else { throw bad("thinking.set: an object") }
            let set = try (m["set"] as? [String: Any] ?? [:]).mapValues { v in
                guard let value = ModelOption.Value(RValue(v)) else { throw bad("thinking.set: true, false, integers or strings") }
                return value
            }
            return ThinkingMode(name: name, set: set)
        }
        guard thinking.isEmpty || thinking.filter(\.set.isEmpty).count == 1 else {
            throw bad("thinking: one mode, the default, has no \"set\"")
        }
        guard thinking.count != 1, Set(thinking.map(\.name)).count == thinking.count else {
            throw bad("thinking: two or more, with names of their own")
        }
        guard let fs = top["formats"] as? [String: Any], !fs.isEmpty else { throw bad("formats: an object naming at least one format") }
        var formats: [String: ConversionOptions] = [:]
        for (f, v) in fs {
            guard Self.formatNames.contains(f) || Self.isInt4(f) else {
                throw bad("formats: unknown format '\(f)' (\(Self.formatNames.sorted().joined(separator: ", ")), int4-VARIANT)")
            }
            guard let o = v as? [String: Any] else { throw bad("formats.\(f): an object") }
            try only(o, Self.isInt4(f) ? ["linears", "head", "fitted"] : [], "formats.\(f).")
            for (k, v) in o where !((v as? NSNumber).map { CFGetTypeID($0) == CFBooleanGetTypeID() } ?? false) {
                throw bad("formats.\(f).\(k): true or false")
            }
            formats[f] = ConversionOptions(experts: Self.isInt4(f) || f == "mxfp4", linears: o["linears"] as? Bool ?? false,
                                           head: o["head"] as? Bool ?? false, fitted: o["fitted"] as? Bool ?? false)
        }
        // A copy's int4 format is told by its scope, so no two may share one.
        let scopes = formats.filter { Self.isInt4($0.key) }.map(\.value.scope)
        guard Set(scopes).count == scopes.count else { throw bad("formats: two int4 formats with the same options") }
        self.formats = formats
        guard top["gated"] == nil || top["gated"] is Bool else { throw bad("gated: true or false") }
        gated = top["gated"] as? Bool ?? false
        if let c = top["config"] {
            guard let o = RValue(c).members else { throw bad("config: an object") }
            config = o
        } else {
            config = [:]
        }
        if let o = top["overrides"] {
            guard let o = o as? [String: Any] else { throw bad("overrides: an object") }
            try only(o, ["let", "checks", "architecture"], "overrides.")
            var file: [String: Any] = ["recipe": Recipe.format]
            for (k, v) in o { file[k] = v }
            overrides = try Recipe.File(name: "instance \(name)", json: JSONSerialization.data(withJSONObject: file))
        } else {
            overrides = nil
        }
        guard top["verified"] == nil || top["verified"] is [[String: Any]] else { throw bad("verified: a list of objects") }
        verified = try (top["verified"] as? [[String: Any]] ?? []).map { v in
            try only(v, ["format", "against", "date", "test", "logits", "greedyTokens", "tokenizer", "notes"], "verified.")
            guard v["logits"] == nil || v["logits"] is [String: Double] else { throw bad("verified.logits: {prompt: error}") }
            guard v["greedyTokens"] == nil || v["greedyTokens"] is Int else { throw bad("verified.greedyTokens: a count") }
            guard v["tokenizer"] == nil || v["tokenizer"] is Bool else { throw bad("verified.tokenizer: true or false") }
            return InstanceVerification(
                format: try string(v, "format", required: true)!, against: try string(v, "against", required: true)!,
                date: try string(v, "date"), test: try string(v, "test"), logits: v["logits"] as? [String: Double] ?? [:],
                greedyTokens: v["greedyTokens"] as? Int, tokenizer: v["tokenizer"] as? Bool ?? false,
                notes: try string(v, "notes"))
        }
        for v in verified where formats[v.format.lowercased()] == nil {
            throw bad("verified format '\(v.format)' is not one of its formats")
        }
    }

    /// The recipe that reads this model, with the overrides on top.
    func recipe(in book: RecipeBook) throws -> Recipe {
        guard let base = book.recipe(named: recipe) else {
            throw InstanceError(instance: name, message: "names recipe '\(recipe)', which does not exist")
        }
        guard var o = overrides else { return base }
        o.extends = [base.name]
        return try Recipe(o, files: book.files)
    }
}

/// A mistake in an instance file.
public struct InstanceError: Error, CustomStringConvertible, Equatable {
    public let instance: String
    public let message: String
    public var description: String { "instance \(instance): \(message)" }
}

/// Where a model folder came from: its hub repo and revision.
public struct ModelSource: Sendable, Equatable {
    public let repo: String
    public let revision: String?

    /// The hub cache's models--ORG--NAME/snapshots/REVISION, else the
    /// folder's metalchicken.json (written by quantize_int4.py --source).
    public static func of(directory: URL) -> ModelSource? {
        let parts = directory.standardizedFileURL.pathComponents
        if parts.count >= 3, parts[parts.count - 2] == "snapshots", parts[parts.count - 3].hasPrefix("models--") {
            let repo = parts[parts.count - 3].dropFirst("models--".count).components(separatedBy: "--").joined(separator: "/")
            return ModelSource(repo: repo, revision: parts[parts.count - 1])
        }
        let info = directory.appendingPathComponent(ModelCatalog.convertedInfoFile)
        guard let data = try? Data(contentsOf: info),
              let c = try? JSONDecoder().decode(ModelCatalog.ConvertedInfo.self, from: data),
              let repo = c.source else { return nil }
        return ModelSource(repo: repo, revision: c.revision)
    }
}

/// The instances a model can be matched with.
public struct InstanceBook: Sendable {
    public let instances: [ModelInstance]

    /// Every instance in `directories` (later directories may add, not
    /// replace; one instance per repo and revision).
    public init(directories: [URL]) throws {
        var all: [ModelInstance] = []
        var names: Set<String> = [], sources: [String: String] = [:]
        for dir in directories {
            let items = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
            for url in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where url.pathExtension == "json" {
                let name = url.deletingPathExtension().lastPathComponent
                guard names.insert(name).inserted else { throw InstanceError(instance: name, message: "defined twice") }
                let i = try ModelInstance(name: name, json: Data(contentsOf: url))
                let key = i.repo.lowercased() + "@" + i.revision
                if let o = sources[key] { throw InstanceError(instance: name, message: "\(key) is also \(o)'s") }
                sources[key] = name
                all.append(i)
            }
        }
        instances = all
    }

    /// The instance for `repo` at `revision` (repos compare as the hub
    /// does, ignoring case; revisions exactly).
    public func instance(repo: String, revision: String?) -> ModelInstance? {
        guard let revision else { return nil }
        return instances.first { $0.repo.caseInsensitiveCompare(repo) == .orderedSame && $0.revision == revision }
    }

    public func instance(named name: String) -> ModelInstance? { instances.first { $0.name == name } }

    /// The instance a model folder came from, if any.
    public func instance(for directory: URL) -> ModelInstance? {
        ModelSource.of(directory: directory).flatMap { instance(repo: $0.repo, revision: $0.revision) }
    }

    /// The library's instances.
    public static let bundled: Result<InstanceBook, Error> = Result {
        try InstanceBook(directories: [Bundle.module.resourceURL!.appendingPathComponent("Instances", isDirectory: true)])
    }

    /// The library's instances and the user's ($METALCHICKEN_INSTANCES, else
    /// ~/Library/Application Support/MetalChicken/Instances), read now.
    public static var userDirectory: URL { MetalChicken.userDirectory(env: "METALCHICKEN_INSTANCES", folder: "Instances") }

    public static func standard() throws -> InstanceBook {
        let user = userDirectory
        let items = (try? FileManager.default.contentsOfDirectory(atPath: user.path)) ?? []
        guard items.contains(where: { $0.hasSuffix(".json") }) else { return try bundled.get() }
        return try InstanceBook(directories: [Bundle.module.resourceURL!.appendingPathComponent("Instances", isDirectory: true),
                                              user])
    }
}

/// $env if set, else ~/Library/Application Support/MetalChicken/<folder>.
func userDirectory(env: String, folder: String) -> URL {
    if let p = ProcessInfo.processInfo.environment[env], !p.isEmpty { return URL(fileURLWithPath: p, isDirectory: true) }
    return (FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support"))
        .appendingPathComponent("MetalChicken/\(folder)", isDirectory: true)
}
