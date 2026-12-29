import Foundation

// Turns a Hugging Face config.json into the architecture description
// (`Architecture.swift`) through the recipe for its model_type
// (`Recipe.swift`, `Recipes/*.json`). Nothing downstream reads
// config.json directly.

public enum ConfigError: Error, CustomStringConvertible, Equatable {
    case notAnObject
    case missingField(String)
    case badField(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .notAnObject: "config.json is not a JSON object"
        case .missingField(let f): "config.json is missing required field '\(f)'"
        case .badField(let f): "config.json field '\(f)' has an unexpected type or value"
        case .unsupported(let m): "unsupported model configuration: \(m)"
        }
    }
}

// MARK: - Parsing

extension ModelArchitecture {
    public static func load(contentsOf url: URL) throws -> ModelArchitecture {
        try parse(json: Data(contentsOf: url))
    }

    /// A model directory: config.json, plus the end-of-sequence IDs of
    /// generation_config.json (what generation stops on in transformers;
    /// Qwen4 lists <|im_end|> there but not in config.json), after config's.
    /// Read by the instance the folder came from (`InstanceBook.instance(for:)`)
    /// if there is one, else by the recipe for its model_type. Defaults: the
    /// library's and the user's recipes and instances. `options`: the user's
    /// choices (`options(directory:)` lists what there is to choose).
    public static func load(directory: URL, recipes: RecipeBook? = nil, instances: InstanceBook? = nil,
                            options: [String: ModelOption.Value] = [:]) throws -> ModelArchitecture {
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let instance = try (instances ?? InstanceBook.standard()).instance(for: directory)
        var a = try parse(json: config, recipes: recipes ?? RecipeBook.standard(), instance: instance, options: options)
        let gen = directory.appendingPathComponent("generation_config.json")
        if FileManager.default.fileExists(atPath: gen.path) {
            guard let g = try JSONSerialization.jsonObject(with: Data(contentsOf: gen)) as? [String: Any] else {
                throw ConfigError.notAnObject
            }
            let ids: [Int]
            switch g["eos_token_id"] {
            case nil, is NSNull: ids = []
            case let i as Int: ids = [i]
            case let l as [Int]: ids = l
            default: throw ConfigError.badField("generation_config eos_token_id")
            }
            for i in ids where !a.eosTokenIDs.contains(i) { a.eosTokenIDs.append(i) }
        }
        return a
    }

    /// What the user may choose about the model in `directory`, read as
    /// `load(directory:)` reads it.
    public static func options(directory: URL, recipes: RecipeBook? = nil, instances: InstanceBook? = nil) throws -> [ModelOption] {
        let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let instance = try (instances ?? InstanceBook.standard()).instance(for: directory)
        let m = try material(json: config, recipes: recipes ?? RecipeBook.standard(), instance: instance)
        return try m.recipe.options(root: m.root, outer: m.outer, wrapperModelType: m.wrapper)
    }

    /// A config file's top-level object. Python's json writes non-finite
    /// floats as bare NaN / Infinity / -Infinity (older transformers;
    /// Nemotron-H's time_step_limit), which JSON does not allow: outside
    /// strings they are read as transformers 5's {"__float__": ...} form.
    static func configObject(_ data: Data) throws -> [String: Any]? {
        do {
            return try JSONSerialization.jsonObject(with: data) as? [String: Any]
        } catch {
            guard let fixed = pythonFloatsWrapped(data) else { throw error }
            return try JSONSerialization.jsonObject(with: fixed) as? [String: Any]
        }
    }

    /// `data` with bare NaN / Infinity / -Infinity tokens (outside strings)
    /// replaced by {"__float__": "..."}; nil if there are none.
    static func pythonFloatsWrapped(_ data: Data) -> Data? {
        let b = [UInt8](data)
        var out: [UInt8] = [], i = 0, inString = false, changed = false
        out.reserveCapacity(b.count)
        func word(_ w: String) -> Bool {
            let u = Array(w.utf8)
            guard i + u.count <= b.count, Array(b[i..<(i + u.count)]) == u else { return false }
            let next = i + u.count < b.count ? b[i + u.count] : 0x20
            return !(next == 0x5F || (next | 0x20) >= 0x61 && (next | 0x20) <= 0x7A || (0x30...0x39).contains(next))
        }
        while i < b.count {
            let c = b[i]
            if inString {
                out.append(c)
                if c == 0x5C, i + 1 < b.count { out.append(b[i + 1]); i += 2; continue }
                if c == 0x22 { inString = false }
                i += 1
                continue
            }
            if c == 0x22 { inString = true; out.append(c); i += 1; continue }
            var matched = false
            for w in ["-Infinity", "Infinity", "NaN"] where word(w) {
                out += Array("{\"__float__\": \"\(w)\"}".utf8)
                i += w.utf8.count
                matched = true; changed = true
                break
            }
            if !matched { out.append(c); i += 1 }
        }
        return changed ? Data(out) : nil
    }

    /// A config's text model (`text_config` when nested), the wrapping
    /// config and its model_type (nil when not nested).
    static func configParts(_ data: Data) throws -> (root: [String: Any], outer: [String: Any]?, wrapper: String?) {
        guard let top = try configObject(data) else { throw ConfigError.notAnObject }
        if let text = top["text_config"] as? [String: Any] { return (text, top, top["model_type"] as? String) }
        return (top, nil, nil)
    }

    /// The recipe that reads a config (`instance`'s with its overrides, or
    /// without one the recipe for its model_type), and the config for it.
    private static func material(json data: Data, recipes: RecipeBook, instance: ModelInstance?) throws
        -> (recipe: Recipe, root: [String: Any], outer: [String: Any]?, wrapper: String?) {
        var (root, outer, wrapper) = try configParts(data)
        guard let modelType = root["model_type"] as? String else { throw ConfigError.missingField("model_type") }
        if let instance {
            for (k, v) in instance.config { root[k] = v.json }
            return (try instance.recipe(in: recipes), root, outer, wrapper)
        }
        guard let recipe = recipes.recipe(modelType: modelType) else {
            throw ConfigError.unsupported("model_type '\(modelType)' (no recipe; supported: "
                + recipes.families.map { "\($0.name): \($0.modelTypes.joined(separator: ", "))" }
                    .joined(separator: "; ") + ")")
        }
        return (recipe, root, outer, wrapper)
    }

    /// The description by `instance`'s recipe and overrides, or without one
    /// by the recipe for the config's model_type, with the user's `options`.
    public static func parse(json data: Data, recipes: RecipeBook, instance: ModelInstance? = nil,
                             options: [String: ModelOption.Value] = [:]) throws -> ModelArchitecture {
        var m = try material(json: data, recipes: recipes, instance: instance)
        if !options.isEmpty {
            let known = try m.recipe.options(root: m.root, outer: m.outer, wrapperModelType: m.wrapper)
            for (k, v) in options.sorted(by: { $0.key < $1.key }) {
                guard known.first(where: { $0.id == k })?.accepts(v) == true else { throw ConfigError.unsupported("option \(k) = \(v)") }
                m.root[k] = v.json
            }
        }
        return try m.recipe.evaluate(root: m.root, outer: m.outer, wrapperModelType: m.wrapper)
    }

    public static func parse(json data: Data) throws -> ModelArchitecture {
        try parse(json: data, recipes: RecipeBook.standard())
    }

    /// Rope from `rope_parameters` (transformers 5.x) or `rope_theta` +
    /// `rope_scaling` (older configs): default, YaRN or llama3.
    /// `phi3`: Phi3Config's reading: types "su" and "yarn" mean longrope, and
    /// its top-level original_max_position_embeddings (default 4096) wins.
    /// `parameters`, when given (even nil), is the rope object to read in
    /// place of rope_parameters / rope_scaling (Gemma's per-layer-type
    /// objects): its rope_theta, else `thetaDefault`. Otherwise theta is
    /// rope_parameters' rope_theta, else rope_theta, else `thetaDefault`.
    static func parseRope(_ c: Fields, dim: Int, interleaved: Bool, phi3: Bool = false,
                          parameters: Fields?? = .none, thetaDefault: Double = 10000) throws -> RopeSpec {
        let ropeParams = c.optObject("rope_parameters")
        let ropeScaling = c.optObject("rope_scaling")
        let theta: Double, ropeSource: Fields?
        if case .some(let p) = parameters {
            theta = p?.optDouble("rope_theta") ?? thetaDefault
            ropeSource = p
        } else {
            theta = ropeParams?.optDouble("rope_theta") ?? c.optDouble("rope_theta") ?? thetaDefault
            ropeSource = ropeParams ?? ropeScaling
        }
        var ropeType = ropeSource?.optString("rope_type") ?? ropeSource?.optString("type") ?? "default"
        if phi3 && (ropeType == "su" || ropeType == "yarn") { ropeType = "longrope" }
        let kind: RopeSpec.Kind
        switch ropeType {
        case "default":
            kind = .standard
        case "linear":
            guard let f = ropeSource?.optDouble("factor"), f > 0 else { throw ConfigError.badField("rope factor") }
            kind = .linear(factor: f)
        case "yarn":
            guard let s = ropeSource else { throw ConfigError.missingField("rope_scaling") }
            let origMax = try s.int("original_max_position_embeddings")
            let factor = try s.optDouble("factor")
                ?? Double(try c.int("max_position_embeddings")) / Double(origMax)
            let mscale = s.optDouble("mscale") ?? 0
            let mscaleAllDim = s.optDouble("mscale_all_dim") ?? 0
            let attentionFactor = s.optDouble("attention_factor")
                ?? ((mscale != 0 && mscaleAllDim != 0)
                    ? YarnSpec.getMscale(factor, mscale) / YarnSpec.getMscale(factor, mscaleAllDim)
                    : YarnSpec.getMscale(factor))
            // transformers treats a 0/missing beta as the default (`or 32` / `or 1`).
            let betaFast = s.optDouble("beta_fast").flatMap { $0 == 0 ? nil : $0 } ?? 32
            let betaSlow = s.optDouble("beta_slow").flatMap { $0 == 0 ? nil : $0 } ?? 1
            kind = .yarn(YarnSpec(
                factor: factor,
                originalMaxPositionEmbeddings: origMax,
                betaFast: betaFast,
                betaSlow: betaSlow,
                mscale: mscale,
                mscaleAllDim: mscaleAllDim,
                attentionFactor: attentionFactor,
                truncate: s.optBool("truncate") ?? true))
        case "llama3":
            guard let s = ropeSource else { throw ConfigError.missingField("rope_scaling") }
            let l = Llama3RopeSpec(factor: try s.double("factor"), lowFreqFactor: try s.double("low_freq_factor"),
                                   highFreqFactor: try s.double("high_freq_factor"),
                                   originalMaxPositionEmbeddings: try s.int("original_max_position_embeddings"))
            guard l.factor > 0, l.lowFreqFactor > 0, l.highFreqFactor > l.lowFreqFactor else {
                throw ConfigError.badField("rope_scaling")
            }
            kind = .llama3(l)
        case "longrope":
            guard let s = ropeSource else { throw ConfigError.missingField("rope_scaling") }
            // transformers' standardize_rope_params: a top-level value wins.
            let maxPositions = try c.int("max_position_embeddings")
            let origMax = c.optInt("original_max_position_embeddings") ?? (phi3 ? 4096 : nil)
                ?? s.optInt("original_max_position_embeddings") ?? maxPositions
            func factors(_ k: String) throws -> [Double] {
                guard let a = s.optDoubleList(k), a.count == dim / 2, a.allSatisfy({ $0 > 0 }) else { throw ConfigError.badField("rope_scaling.\(k)") }
                return a
            }
            let factor = s.optDouble("factor") ?? Double(maxPositions) / Double(origMax)
            let attn = s.optDouble("attention_factor")
                ?? (factor <= 1 ? 1 : (1 + log(factor) / log(Double(origMax))).squareRoot())
            guard origMax > 0 else { throw ConfigError.badField("original_max_position_embeddings") }
            kind = .longrope(LongRopeSpec(shortFactor: try factors("short_factor"), longFactor: try factors("long_factor"),
                                          originalMaxPositionEmbeddings: origMax, attentionFactor: attn))
        default:
            throw ConfigError.unsupported("rope type '\(ropeType)'")
        }
        return RopeSpec(theta: theta, dim: dim, interleaved: interleaved, kind: kind)
    }

}

extension ModelArchitecture {
    /// Family names and the `model_type`s each reads (by the bundled recipes).
    public static var supportedFamilies: [(name: String, modelTypes: [String])] {
        (try? RecipeBook.bundled.get())?.families ?? []
    }
}

/// Typed access to a JSON object. `outer`, when set, is consulted for keys
/// missing from the nested text config (token IDs, tie_word_embeddings, ...).
struct Fields {
    let dict: [String: Any]
    let outer: [String: Any]?

    init(_ dict: [String: Any], outer: [String: Any]? = nil) {
        self.dict = dict
        self.outer = outer
    }

    /// Whether the key is present at all (null included).
    func contains(_ key: String) -> Bool { dict[key] != nil || outer?[key] != nil }

    private func value(_ key: String) -> Any? {
        let v = dict[key] ?? outer?[key]
        return v is NSNull ? nil : v
    }

    private func number(_ key: String) throws -> NSNumber? {
        guard let v = value(key) else { return nil }
        guard let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else {
            throw ConfigError.badField(key)
        }
        return n
    }

    func optInt(_ key: String) -> Int? {
        guard let n = try? number(key) else { return nil }
        let d = n.doubleValue
        return d == d.rounded() ? n.intValue : nil
    }
    func int(_ key: String) throws -> Int {
        if value(key) == nil { throw ConfigError.missingField(key) }
        guard let v = optInt(key) else { throw ConfigError.badField(key) }
        return v
    }
    func optDouble(_ key: String) -> Double? { (try? number(key))?.doubleValue }
    func double(_ key: String) throws -> Double {
        if value(key) == nil { throw ConfigError.missingField(key) }
        guard let v = optDouble(key) else { throw ConfigError.badField(key) }
        return v
    }
    func optBool(_ key: String) -> Bool? { value(key) as? Bool }
    func optString(_ key: String) -> String? { value(key) as? String }
    func string(_ key: String) throws -> String {
        guard let v = optString(key) else { throw ConfigError.missingField(key) }
        return v
    }
    func optObject(_ key: String) -> Fields? {
        (value(key) as? [String: Any]).map { Fields($0) }
    }
    func optStringList(_ key: String) -> [String]? {
        guard let a = value(key) as? [Any] else { return nil }
        let s = a.compactMap { $0 as? String }
        return s.count == a.count ? s : nil
    }
    /// A list of numbers (nil if absent or not all numbers). transformers
    /// writes non-finite floats as {"__float__": "Infinity"} (also
    /// "-Infinity", "NaN").
    func optDoubleList(_ key: String) -> [Double]? {
        guard let a = value(key) as? [Any] else { return nil }
        let d = a.compactMap { v -> Double? in
            if let n = v as? NSNumber { return n.doubleValue }
            switch (v as? [String: Any])?["__float__"] as? String {
            case "Infinity": return .infinity
            case "-Infinity": return -.infinity
            case "NaN": return .nan
            default: return nil
            }
        }
        return d.count == a.count ? d : nil
    }
    /// An int, or a list of ints (eos_token_id may be either).
    func optIntList(_ key: String) -> [Int] {
        if let n = optInt(key) { return [n] }
        return (value(key) as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? []
    }
}
