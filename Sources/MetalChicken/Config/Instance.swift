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
//   fetch        how to get it, when not a plain hub download (a command)
//   config       values merged over config.json (its text config when
//                nested) before the recipe reads it: what transformers'
//                config class derives that the file leaves out (written
//                by `chicken draft`)
//   overrides    {"let", "checks", "architecture"} as in a recipe
//   verified     [{format, against, date, test, logits {prompt: max abs
//                error}, greedyTokens, tokenizer, notes}]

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
    public let fetch: String?
    public let verified: [InstanceVerification]
    /// Changes for this model only, as an extending recipe (nil: none).
    let overrides: Recipe.File?
    /// Values merged over config.json's (text) config before reading it.
    let config: [String: RValue]

    public var hasOverrides: Bool { overrides != nil }

    /// The command that downloads it from the hub (as this project does:
    /// no Python files), or `fetch`.
    public var howToGet: String {
        fetch ?? "hf download \(repo) --revision \(revision) --exclude \"*.py\""
    }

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
        try only(top, ["instance", "repo", "revision", "recipe", "description", "license", "gated", "fetch",
                       "config", "overrides", "verified"], "")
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
        guard repo.split(separator: "/").count == 2 else { throw bad("repo: \"org/name\"") }
        revision = try string(top, "revision", required: true)!
        guard revision.count == 40, revision.allSatisfy(\.isHexDigit) else { throw bad("revision: a 40-digit commit") }
        recipe = try string(top, "recipe", required: true)!
        description = try string(top, "description")
        license = try string(top, "license")
        fetch = try string(top, "fetch")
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
    public static func standard() throws -> InstanceBook {
        let user = userDirectory(env: "METALCHICKEN_INSTANCES", folder: "Instances")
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
