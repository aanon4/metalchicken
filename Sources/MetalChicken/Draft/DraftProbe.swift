import Foundation

// Drafting a description for a model family (`metalchicken draft`): the probe
// that Reference/draft_probe.py writes from transformers' own
// classes. A tiny random model of the checkpoint's class (OUT/tiny), the
// logits of its first K layers for K = 1 ... layers (OUT/probe.safetensors),
// and what the class makes of the real config (OUT/probe.json: raw,
// resolved, the class's defaults, and recipe expressions for the per-layer
// lists it derives when config.json leaves them out).

public struct DraftProbe: Sendable {
    public let directory: URL
    public var tiny: URL { directory.appendingPathComponent("tiny") }
    public let modelType: String
    public let wrapperModelType: String?
    /// transformers' causal-LM class ("SmolLM3ForCausalLM").
    public let className: String
    public let transformersVersion: String
    public let tokens: [Int]
    public let layers: Int
    /// The probed checkpoint (nil when not from the hub cache or converted).
    public let repo: String?
    public let revision: String?
    /// The checkpoint's config.json as written (a wrapper's whole file).
    let rawConfig: [String: RValue]
    /// Its text config as transformers' class resolves it.
    let resolvedConfig: [String: RValue]
    /// The class's defaults.
    let defaults: [String: RValue]
    /// Recipe expressions for lists the class derives (key -> expression).
    let derived: [String: RValue]
    /// Scalar keys that change the tiny model's logits when changed alone.
    let sensitive: [String]
    /// The tiny model's config.json.
    let tinyConfig: [String: RValue]
    /// logits of the first K layers at [K - 1]: [tokens * vocab].
    public internal(set) var reference: [[Float]]

    public init(directory: URL) throws {
        self.directory = directory
        let data = try Data(contentsOf: directory.appendingPathComponent("probe.json"))
        guard let p = RValue(try JSONSerialization.jsonObject(with: data)).members, p["probe"] == .num(1) else {
            throw DraftError("probe.json: not a probe (format 1)")
        }
        func str(_ k: String) throws -> String {
            guard let s = p[k]?.string else { throw DraftError("probe.json: \(k) missing") }
            return s
        }
        modelType = try str("modelType")
        wrapperModelType = p["wrapperModelType"]?.string
        className = try str("class")
        transformersVersion = try str("transformers")
        repo = p["repo"]?.string
        revision = p["revision"]?.string
        guard let t = p["tokens"]?.items?.compactMap(\.int), let l = p["layers"]?.int, l > 0 else {
            throw DraftError("probe.json: tokens / layers missing")
        }
        tokens = t
        layers = l
        rawConfig = p["rawConfig"]?.members ?? [:]
        resolvedConfig = p["resolvedConfig"]?.members ?? [:]
        defaults = p["defaults"]?.members ?? [:]
        derived = p["derived"]?.members ?? [:]
        sensitive = p["sensitive"]?.items?.compactMap(\.string) ?? []
        let tc = try Data(contentsOf: directory.appendingPathComponent("tiny/config.json"))
        // A wrapper class's tiny config (a multimodal probe): its text part.
        let tiny = RValue(try JSONSerialization.jsonObject(with: tc)).members ?? [:]
        tinyConfig = tiny["text_config"]?.members ?? tiny
        let st = try SafeTensorsFile(url: directory.appendingPathComponent("probe.safetensors"))
        reference = try (1...l).map { try st.floats("logits.\($0)") }
    }

    /// Without transformers: the config as written, no reference logits and
    /// no class defaults (`WeightDraft`).
    init(config: [String: RValue], repo: String?, revision: String?) throws {
        directory = URL(fileURLWithPath: "/nonexistent")
        rawConfig = config
        let text = config["text_config"]?.members ?? config
        guard let type = text["model_type"]?.string ?? config["model_type"]?.string else { throw DraftError("config.json: no model_type") }
        modelType = type
        wrapperModelType = config["text_config"] == nil ? nil : config["model_type"]?.string
        className = config["architectures"]?.items?.first?.string ?? type
        transformersVersion = ""
        self.repo = repo
        self.revision = revision
        tokens = []
        layers = text["num_hidden_layers"]?.int ?? 0
        resolvedConfig = text
        defaults = [:]
        derived = [:]
        sensitive = []
        tinyConfig = text
        reference = []
    }

    /// Whether there are transformers' logits to check against.
    var hasReference: Bool { !reference.isEmpty }

    /// The same probe with other reference logits (tests).
    func withReference(_ r: [[Float]]) -> DraftProbe {
        var p = self
        p.reference = r
        return p
    }

    /// The real config's text part, raw (a wrapper's text_config).
    var rawText: [String: RValue] { rawConfig["text_config"]?.members ?? rawConfig }
}

public struct DraftError: Error, CustomStringConvertible {
    public let description: String
    init(_ m: String) { description = m }
}

// MARK: - JSON paths

extension RValue {
    /// The value at a path of object keys (null where absent).
    func at(_ path: [String]) -> RValue {
        var v = self
        for k in path { v = v.members?[k] ?? .null }
        return v
    }

    /// This value with `path` set (objects made along the way).
    func setting(_ path: [String], _ value: RValue) -> RValue {
        guard let k = path.first else { return value }
        var o = members ?? [:]
        o[k] = (o[k] ?? .null).setting(Array(path.dropFirst()), value)
        return .obj(o)
    }

    var layerList: [RValue] { members?["layers"]?.items ?? [] }

    func settingLayers(_ layers: [RValue]) -> RValue {
        guard case .obj(var o) = self else { return self }
        o["layers"] = .list(layers)
        return .obj(o)
    }

    var isScalar: Bool {
        switch self { case .num, .str, .bool: true; default: false }
    }

    func sameKind(_ o: RValue) -> Bool {
        switch (self, o) { case (.num, .num), (.str, .str), (.bool, .bool): true; default: false }
    }

    /// The first path where two values differ (nil: equal).
    func firstDifference(_ other: RValue, at path: String = "") -> String? {
        if canonical == other.canonical { return nil }
        if let a = members, let b = other.members {
            for k in Set(a.keys).union(b.keys).sorted() {
                if let d = (a[k] ?? .null).firstDifference(b[k] ?? .null, at: path + "." + k) { return d }
            }
        }
        if let a = items, let b = other.items, a.count == b.count {
            for i in a.indices { if let d = a[i].firstDifference(b[i], at: path + "[\(i)]") { return d } }
        }
        return "\(path.isEmpty ? "." : path): \(canonical.prefix(120)) vs \(other.canonical.prefix(120))"
    }

    /// Canonical JSON text (sorted keys): for caches and equality.
    var canonical: String {
        let d = (try? JSONSerialization.data(withJSONObject: json, options: [.sortedKeys, .fragmentsAllowed])) ?? Data()
        return String(decoding: d, as: UTF8.self)
    }
}

extension ModelArchitecture {
    /// The description as JSON values.
    var jsonValue: RValue {
        get throws { RValue(try JSONSerialization.jsonObject(with: try jsonData())) }
    }

    static func from(_ v: RValue) throws -> ModelArchitecture {
        try fromJSON(try JSONSerialization.data(withJSONObject: v.json))
    }
}
