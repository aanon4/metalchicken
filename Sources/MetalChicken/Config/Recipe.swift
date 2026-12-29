import Foundation

// Recipes: how to read one architecture's config.json into the
// architecture description, as JSON files (`Recipes/*.json`, bundled with
// the library). A recipe file:
//
//   {"recipe": 1,                 format
//    "description": "...",        free text
//    "extends": "llama",          another recipe, or a list of them merged
//                                 in order: their "let", "checks" and
//                                 "architecture" are the starting point
//    "family": "Llama",           the description's family (inherited;
//                                 needed by recipes with model types)
//    "modelTypes": ["llama"],     config.json model_types it reads (not
//                                 inherited)
//    "let": {name: expression},   named values (replace the parent's)
//    "checks": {name: expression} evaluated for their errors, in name
//                                 order (null removes a parent's check)
//    "options": {key: option}     what the user may choose before loading:
//                                 `key` is the config value it sets, option
//                                 {"title", "description", "type": "int" with
//                                 "min" and "max" | "bool" | "choice" with
//                                 "values", "default"}, expressions allowed
//                                 (by key, null removes a parent's option;
//                                 ModelOption.swift)
//    "architecture": template}    the description (ArchitectureJSON.swift)
//                                 with expressions; merged into the
//                                 parent's object by object (expressions,
//                                 lists and other values replace)
//
// Expressions: RecipeEval.swift. The evaluated template gets "format",
// "family", "modelType" and "wrapperModelType" added and is read as
// `ModelArchitecture.fromJSON` reads any description: strictly.

public struct Recipe: Sendable {
    public let name: String
    public let description: String?
    public let family: String
    public let modelTypes: [String]
    let lets: [String: RValue]
    let checks: [String: RValue]
    let options: [String: RValue]
    let architecture: RValue

    static let format = 1

    /// A recipe file's contents before its parent is merged in.
    struct File: Sendable {
        var name: String
        var description: String?
        var extends: [String]
        var family: String?
        var modelTypes: [String]
        var lets: [String: RValue]
        var checks: [String: RValue]
        var options: [String: RValue]
        var architecture: [String: RValue]

        init(name: String, json data: Data) throws {
            func bad(_ m: String) -> RecipeError { RecipeError(recipe: name, message: m) }
            let parsed: Any
            do { parsed = try JSONSerialization.jsonObject(with: data) } catch {
                throw bad("not valid JSON: \((error as NSError).userInfo[NSDebugDescriptionErrorKey] ?? error)")
            }
            guard let top = parsed as? [String: Any] else { throw bad("not a JSON object") }
            let known: Set<String> = ["recipe", "description", "extends", "family", "modelTypes", "let", "checks",
                                      "options", "architecture"]
            if let extra = top.keys.sorted().first(where: { !known.contains($0) }) { throw bad("unknown key '\(extra)'") }
            guard top["recipe"] as? Int == Recipe.format else { throw bad("\"recipe\" must be \(Recipe.format)") }
            self.name = name
            description = top["description"] as? String
            switch top["extends"] {
            case nil: extends = []
            case let s as String: extends = [s]
            case let l as [String]: extends = l
            default: throw bad("extends: a recipe name or a list of them")
            }
            family = top["family"] as? String
            guard top["modelTypes"] == nil || top["modelTypes"] is [String] else { throw bad("modelTypes: a list of strings") }
            modelTypes = top["modelTypes"] as? [String] ?? []
            func object(_ k: String) throws -> [String: RValue] {
                guard let v = top[k] else { return [:] }
                guard let o = RValue(v).members else { throw bad("\(k): an object") }
                return o
            }
            lets = try object("let")
            checks = try object("checks")
            options = try object("options")
            architecture = try object("architecture")
        }
    }

    /// `file` with its ancestors merged in (`files` by name): each parent
    /// in turn (itself resolved the same way), then the file.
    init(_ file: File, files: [String: File]) throws {
        var order: [File] = []
        func visit(_ f: File, _ path: [String]) throws {
            for p in f.extends {
                guard let parent = files[p] else { throw RecipeError(recipe: f.name, message: "extends unknown recipe '\(p)'") }
                guard !path.contains(p) else { throw RecipeError(recipe: f.name, message: "extends itself through '\(p)'") }
                try visit(parent, path + [p])
            }
            order.append(f)
        }
        try visit(file, [file.name])
        var lets: [String: RValue] = [:], checks: [String: RValue] = [:], options: [String: RValue] = [:], arch: RValue = .obj([:])
        var family: String? = nil
        for f in order {
            lets.merge(f.lets) { $1 }
            checks.merge(f.checks) { $1 }
            options.merge(f.options) { $1 }
            arch = Self.merge(arch, .obj(f.architecture))
            family = f.family ?? family
        }
        guard family != nil || file.modelTypes.isEmpty else { throw RecipeError(recipe: file.name, message: "no family") }
        name = file.name
        description = file.description
        self.family = family ?? ""
        modelTypes = file.modelTypes
        self.lets = lets
        self.checks = checks.filter { $0.value != .null }
        self.options = options.filter { $0.value != .null }
        architecture = arch
    }

    /// Objects merge key by key; an expression, list or other value replaces.
    static func merge(_ base: RValue, _ over: RValue) -> RValue {
        guard case .obj(let b) = base, case .obj(let o) = over,
              !b.keys.contains(where: { $0.hasPrefix("$") }), !o.keys.contains(where: { $0.hasPrefix("$") })
        else { return over }
        var out = b
        for (k, v) in o { out[k] = out[k].map { merge($0, v) } ?? v }
        return .obj(out)
    }

    /// The description of the model whose config is `root` (`outer`: the
    /// wrapping config when the text model is nested).
    func evaluate(root: [String: Any], outer: [String: Any]?, wrapperModelType: String?) throws -> ModelArchitecture {
        try evaluateReading(root: root, outer: outer, wrapperModelType: wrapperModelType).architecture
    }

    /// The description and the top-level config keys the recipe looked at.
    func evaluateReading(root: [String: Any], outer: [String: Any]?,
                         wrapperModelType: String?) throws -> (architecture: ModelArchitecture, reads: Set<String>) {
        let ev = RecipeEvaluator(recipe: self, root: root, outer: outer, wrapperModelType: wrapperModelType)
        for name in checks.keys.sorted() { _ = try ev.eval(checks[name]!) }
        guard case .obj(var a) = try ev.eval(architecture) else { throw ev.fail("architecture is not an object") }
        a["format"] = .num(Double(ModelArchitecture.jsonFormat))
        a["family"] = .str(family)
        a["modelType"] = RValue(root["model_type"])
        a["wrapperModelType"] = RValue(wrapperModelType)
        let data = try JSONSerialization.data(withJSONObject: RValue.obj(a).json)
        do {
            return (try ModelArchitecture.fromJSON(data), ev.reads)
        } catch let e as DecodingError {
            throw ev.fail("its description does not read: \(Self.explain(e))")
        }
    }

    static func explain(_ e: DecodingError) -> String {
        func path(_ c: [CodingKey]) -> String { c.map { $0.intValue.map { "[\($0)]" } ?? ".\($0.stringValue)" }.joined() }
        switch e {
        case .keyNotFound(let k, let c): return "\(path(c.codingPath)).\(k.stringValue) is missing"
        case .typeMismatch(_, let c), .valueNotFound(_, let c), .dataCorrupted(let c):
            return "\(path(c.codingPath)): \(c.debugDescription)"
        @unknown default: return "\(e)"
        }
    }
}

/// The recipes a model can be read with.
public struct RecipeBook: Sendable {
    public let recipes: [Recipe]
    /// The files, by name (instances extend them).
    let files: [String: Recipe.File]

    /// These files (by name).
    init(files: [String: Recipe.File]) throws {
        self.files = files
        recipes = try files.keys.sorted().map { try Recipe(files[$0]!, files: files) }
        try Self.checkOwners(recipes)
    }

    static func checkOwners(_ recipes: [Recipe]) throws {
        var owner: [String: String] = [:]
        for r in recipes {
            for t in r.modelTypes {
                if let o = owner[t] { throw RecipeError(recipe: r.name, message: "model_type '\(t)' is also \(o)'s") }
                owner[t] = r.name
            }
        }
    }

    /// Every recipe in `directories` (later directories may add, not replace).
    public init(directories: [URL]) throws {
        var files: [String: Recipe.File] = [:]
        for dir in directories {
            let items = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
            for url in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where url.pathExtension == "json" {
                let name = url.deletingPathExtension().lastPathComponent
                guard files[name] == nil else { throw RecipeError(recipe: name, message: "defined twice") }
                files[name] = try Recipe.File(name: name, json: Data(contentsOf: url))
            }
        }
        try self.init(files: files)
    }

    /// Where the library's recipes are.
    static var bundledDirectory: URL { Bundle.module.resourceURL!.appendingPathComponent("Recipes", isDirectory: true) }

    /// The library's recipes.
    public static let bundled: Result<RecipeBook, Error> = Result {
        try RecipeBook(directories: [bundledDirectory])
    }

    /// The library's recipes and the user's ($METALCHICKEN_RECIPES, else
    /// ~/Library/Application Support/MetalChicken/Recipes; they may extend
    /// the library's, not replace them), read now.
    public static var userDirectory: URL { MetalChicken.userDirectory(env: "METALCHICKEN_RECIPES", folder: "Recipes") }

    public static func standard() throws -> RecipeBook {
        let user = userDirectory
        let items = (try? FileManager.default.contentsOfDirectory(atPath: user.path)) ?? []
        guard items.contains(where: { $0.hasSuffix(".json") }) else { return try bundled.get() }
        return try RecipeBook(directories: [bundledDirectory,
                                            user])
    }

    public func recipe(modelType: String) -> Recipe? { recipes.first { $0.modelTypes.contains(modelType) } }
    public func recipe(named name: String) -> Recipe? { recipes.first { $0.name == name } }

    /// Families (in the order their first recipe comes) and the model types
    /// each reads.
    public var families: [(name: String, modelTypes: [String])] {
        var order: [String] = [], types: [String: [String]] = [:]
        for r in recipes where !r.modelTypes.isEmpty {
            if types[r.family] == nil { order.append(r.family) }
            types[r.family, default: []] += r.modelTypes
        }
        return order.map { ($0, types[$0]!) }
    }
}
