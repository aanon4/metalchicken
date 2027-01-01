import Foundation

// Writing a draft (`metalchicken import`): the changes the search found as
//   - a recipe extending the base: each change as a let override (which
//     let, found by trial: the one whose override gives exactly the
//     change), else an architecture value for model-wide fields; per-layer
//     patterns as a map over the config list that gives them (with the
//     probe's derivation as its default when config.json may leave it out);
//   - an instance for the probed checkpoint naming that recipe, with
//     `config` (values transformers' class resolves that the recipe reads)
//     and literal overrides only where no rule was found.
// Both are checked: the recipe on the tiny config gives the description
// the search found; on the real config (raw, as the file says) it should
// give what the changes make of the base there; the instance, read as a
// user instance would be, must.

extension Importer {
    public struct Proposal {
        /// The recipe's name and file (nil: the base already reads it).
        public let recipeName: String?
        public let recipe: Data?
        public let instanceName: String
        public let instance: Data
        /// What the checks found (each line a result).
        public let checks: [String]
        /// Changes the recipe could not express (the instance carries them).
        public let gaps: [String]
        /// Whether the recipe gives the real config's description by itself.
        public let recipeGeneral: Bool
        /// What the instance makes of the real config.
        let architecture: RValue
    }

    // MARK: configs

    /// The real config for the recipe: raw (as config.json says) or as
    /// transformers' class resolves it.
    func realParts(resolved: Bool) -> (root: [String: Any], outer: [String: Any]?, wrapper: String?) {
        let wrapped = probe.rawConfig["text_config"] != nil
        // A wrapped config's resolved text part says null for what it leaves
        // to the wrapper (dtype): absent, so the recipe reads the wrapper's.
        let text = resolved ? probe.resolvedConfig.filter { !(wrapped && $0.value.isNull) } : probe.rawText
        return (text.mapValues(\.json), wrapped ? probe.rawConfig.mapValues(\.json) : nil,
                wrapped ? probe.wrapperModelType : nil)
    }

    func evaluateReal(_ r: Recipe, resolved: Bool, extra: [String: RValue] = [:]) throws -> (RValue, Set<String>) {
        var (root, outer, wrapper) = realParts(resolved: resolved)
        for (k, v) in extra { root[k] = v.json }
        let (a, reads) = try r.evaluateReading(root: root, outer: outer, wrapperModelType: wrapper)
        return (try a.jsonValue, reads)
    }

    func applyAll(_ changes: [ImportChange], to arch: RValue, config: [String: RValue]) throws -> RValue {
        var a = arch
        for c in changes {
            guard let next = Self.apply(c, to: a, config: config, defaults: probe.defaults) else {
                throw ImportError("\(c): the config lacks what it needs")
            }
            a = next
        }
        return a
    }

    // MARK: expressing changes

    /// The let whose override by `expression` turns `recipe`'s description
    /// of the tiny config into `target`.
    func letFor(_ expression: RValue, target: RValue, lets: [String: RValue], extendsName: String,
                arch: [String: RValue], filter: (RValue) -> Bool) -> String? {
        guard let current = try? Self.extending(extendsName, lets: lets, architecture: arch, book: book) else { return nil }
        let ev = RecipeEvaluator(recipe: current, root: probe.tinyConfig.mapValues(\.json), outer: nil, wrapperModelType: nil)
        for name in current.lets.keys.sorted() {
            guard let v = try? ev.value(named: name), filter(v) else { continue }
            var trial = lets
            trial[name] = expression
            if let r = try? Self.extending(extendsName, lets: trial, architecture: arch, book: book),
               let (a, _) = try? evaluate(r, config: probe.tinyConfig), a.canonical == target.canonical {
                return name
            }
        }
        return nil
    }

    func configExpression(_ key: String, type: String) -> RValue {
        var o: [String: RValue] = ["$config": .str(key), "type": .str(type)]
        if let d = probe.derived[key] { o["default"] = d }
        else if let d = probe.defaults[key], !d.isNull { o["default"] = d }
        else { o["required"] = .bool(true) }
        return .obj(o)
    }

    /// A field's value with an absent key read as the switch's default.
    static func effective(_ v: RValue, path: [String], layer: Bool) -> RValue {
        guard v.isNull, let s = (layer ? ImportSwitch.layer : ImportSwitch.global).first(where: { $0.path == path }),
              let d = s.absent else { return v }
        return d
    }

    /// Checks refusing other values of the keys the recipe does not read:
    /// scalar keys that change the logits (the probed value; absent means
    /// the class's default), and per-layer lists (entries among the probed
    /// ones).
    func pins(unreadBy reads: Set<String>) -> [String: RValue] {
        func literal(_ v: RValue) -> RValue {
            if case .str(let s) = v, s.hasPrefix("$") || s.hasPrefix("@") { return .str(String(s.first!) + s) }
            return v
        }
        var out: [String: RValue] = [:]
        for k in probe.sensitive where !reads.contains(k) {
            let v = probe.resolvedConfig[k] ?? .null
            var c: [String: RValue] = ["$config": .str(k)]
            if let d = probe.defaults[k], !d.isNull { c["default"] = d }
            out["importPin_\(k)"] = .obj(["$if": .obj(["$ne": .list([.obj(c), literal(v)])]),
                                         "then": .obj(["$unsupported": .str("\(k) other than \(v.canonical) (not checked by metalchicken import)")])])
        }
        let n = probe.resolvedConfig["num_hidden_layers"]?.int ?? -1
        for (k, v) in probe.resolvedConfig.sorted(by: { $0.key < $1.key }) where !reads.contains(k) {
            guard let items = v.items, items.count == n, n > 1 else { continue }
            var seen: [RValue] = []
            for i in items where !seen.contains(i) { seen.append(i) }
            out["importPin_\(k)"] = .obj([
                "$map": .obj(["$config": .str(k), "type": .str("list"), "default": .list([])]), "as": .str("importV"),
                "to": .obj(["$if": .obj(["$not": .obj(["$contains": .list([.list(seen.map(literal)), .str("$importV")])])]),
                            "then": .obj(["$unsupported": .str("\(k) entries other than \(RValue.list(seen).canonical) (not checked by metalchicken import)")])])])
        }
        return out
    }

    /// The recipe on the real raw config with its text part changed.
    func evaluateRaw(_ r: Recipe, changing: (inout [String: Any]) -> Void) throws -> RValue {
        var (root, outer, wrapper) = realParts(resolved: false)
        changing(&root)
        if var o = outer { changing(&o); outer = o }    // keys read through to the wrapper too
        return try r.evaluateReading(root: root, outer: outer, wrapperModelType: wrapper).0.jsonValue
    }

    /// Defaults: the tiny config writes every key, so the search never sees
    /// what the recipe makes of an absent one. For each key the recipe reads
    /// that config.json sets and the class has a default for, the recipe
    /// must read the config without it as with the class's default; where
    /// it does not, a let that makes it so (found by trial, the real
    /// config's reading unchanged) is overridden, else it is reported.
    func matchDefaults(base: String, lets: [String: RValue], architecture: [String: RValue]) -> ([String: RValue], [String]) {
        var lets = lets
        var notes: [String] = []
        func recipe(_ l: [String: RValue]) -> Recipe? {
            try? Self.extending(base, lets: l, architecture: architecture, book: book)
        }
        guard let r0 = recipe(lets), let (_, reads) = try? evaluateReal(r0, resolved: false),
              let real = try? evaluateRaw(r0, changing: { _ in }),
              let (tiny, _) = try? evaluate(r0, config: probe.tinyConfig) else { return (lets, notes) }
        // Token ids: the class's defaults say nothing about a checkpoint.
        for k in reads.sorted() where probe.rawText[k] != nil && !k.hasSuffix("_token_id") {
            guard let d = probe.defaults[k], !d.isNull, let r = recipe(lets) else { continue }
            func pair(_ r: Recipe) -> (RValue, RValue)? {
                guard let absent = try? evaluateRaw(r, changing: { $0[k] = nil }),
                      let given = try? evaluateRaw(r, changing: { $0[k] = d.json }) else { return nil }
                return (absent, given)
            }
            guard let (absent, given) = pair(r), absent.canonical != given.canonical else { continue }
            let ev = RecipeEvaluator(recipe: r, root: probe.rawText.filter { $0.key != k }.mapValues(\.json), outer: nil,
                                     wrapperModelType: nil)
            // An object default (rope_parameters) is read field by field,
            // so its scalar fields are candidates too.
            let candidates = d.isScalar ? [d] : (d.members ?? [:]).keys.sorted().compactMap { d.members![$0] }.filter(\.isScalar)
            var fixed = false
            // Lets named ...Default first: they leave the config's reading alone.
            let names = r.lets.keys.sorted().sorted { $0.hasSuffix("Default") && !$1.hasSuffix("Default") }
            search: for name in names {
                guard let v = try? ev.value(named: name), v.isScalar else { continue }
                for c in candidates where v.sameKind(c) && v != c {
                var trial = lets
                trial[name] = c
                // Only a default: the real and tiny configs read as before.
                if let t = recipe(trial), let (a, g) = pair(t), a.canonical == g.canonical,
                   (try? evaluateRaw(t, changing: { _ in }))?.canonical == real.canonical,
                   (try? evaluate(t, config: probe.tinyConfig))?.0.canonical == tiny.canonical {
                    lets = trial
                    fixed = true
                    notes.append("recipe default of \(k) set to the class's (\(d.canonical), let \(name) = \(c.canonical))")
                    break search
                }
                }
            }
            if !fixed {
                notes.append("recipe default of \(k) DIFFERS from the class's (\(d.canonical)): a config.json without it reads otherwise")
            }
        }
        return (lets, notes)
    }

    // MARK: emitting

    /// "f32" for a checkpoint stored in float32 (its config's torch_dtype /
    /// dtype, the text config's first), "mxfp4" for MXFP4 experts, else "bf16".
    static func publishedFormat(_ raw: [String: RValue]) -> String {
        let text = raw["text_config"]?.members ?? [:]
        if (raw["quantization_config"] ?? text["quantization_config"])?.members?["quant_method"] == .str("mxfp4") { return "mxfp4" }
        for c in [text, raw] {
            for k in ["torch_dtype", "dtype"] { if let d = c[k]?.string { return d == "float32" ? "f32" : "bf16" } }
        }
        return "bf16"
    }

    public func emit(_ result: Result) throws -> Proposal {
        let base = result.base
        var checks: [String] = [], gaps: [String] = []
        let claimed = book.recipe(modelType: probe.modelType) != nil
        var name: String? = nil
        var lets = base.supplied
        var archOverrides: [String: RValue] = [:]
        var target = base.architecture
        let needsRecipe = !result.changes.isEmpty || !base.claimsType
        if needsRecipe {
            name = claimed ? "\(probe.modelType)_import" : probe.modelType
            while book.files[name!] != nil { name! += "_2" }
            for change in result.changes {
                guard let next = Self.apply(change, to: target, config: probe.tinyConfig, defaults: probe.defaults) else {
                    gaps.append("\(change): not on the tiny config"); continue
                }
                let old = target
                target = next
                var found = false
                switch change {
                case .global(let path, let v):
                    let was = Self.effective(old.at(path), path: path, layer: false)
                    if let l = letFor(v, target: target, lets: lets, extendsName: base.recipe, arch: archOverrides,
                                      filter: { $0 == was }) {
                        lets[l] = v; found = true
                    } else {
                        archOverrides = RValue.obj(archOverrides).setting(path, v).members ?? archOverrides
                        found = true
                    }
                case .ropeInterleaved(let b):
                    if let l = letFor(.bool(b), target: target, lets: lets, extendsName: base.recipe, arch: archOverrides,
                                      filter: { $0 == .bool(!b) }) {
                        lets[l] = .bool(b); found = true
                    }
                case .uniform(let path, let v):
                    let olds = Set(old.layerList.filter { ImportSwitch.applies(path, to: $0) }
                        .map { Self.effective($0.at(path), path: path, layer: true).canonical })
                    if let l = letFor(v, target: target, lets: lets, extendsName: base.recipe, arch: archOverrides,
                                      filter: { olds.contains($0.canonical) }) {
                        lets[l] = v; found = true
                    }
                case .scalar(let path, let layer, let key, let t):
                    let e = t.expression(configExpression(key, type: "number"))
                    let oldValue = layer ? old.layerList.first { ImportSwitch.applies(path, to: $0) }?.at(path) ?? .null
                                         : old.at(path)
                    if let l = letFor(e, target: target, lets: lets, extendsName: base.recipe, arch: archOverrides,
                                      filter: { $0 == oldValue }) {
                        lets[l] = e; found = true
                    } else if !layer {
                        archOverrides = RValue.obj(archOverrides).setting(path, e).members ?? archOverrides
                        found = true
                    }
                case .pattern(let path, let v, let key, let match):
                    // A per-layer list let: entry i stays unless config[key][i] == match.
                    let layers = old.layerList
                    guard let current = try? Self.extending(base.recipe, lets: lets, architecture: archOverrides, book: book)
                    else { break }
                    let ev = RecipeEvaluator(recipe: current, root: probe.tinyConfig.mapValues(\.json), outer: nil,
                                             wrapperModelType: nil)
                    for l in current.lets.keys.sorted() {
                        guard let lv = try? ev.value(named: l), let items = lv.items, items.count == layers.count,
                              layers.indices.allSatisfy({ !ImportSwitch.applies(path, to: layers[$0])
                                  || items[$0].canonical == layers[$0].at(path).canonical }) else { continue }
                        let baseName = "importBase_\(l)"
                        let e: RValue = .obj([
                            "$map": .obj(["$range": .obj(["$len": .str("$\(baseName)")])]), "as": .str("importI"),
                            "to": .obj(["$if": .obj(["$eq": .list([.obj(["$at": .list([configExpression(key, type: "list"),
                                                                                        .str("$importI")])]), match])]),
                                        "then": v, "else": .obj(["$at": .list([.str("$\(baseName)"), .str("$importI")])])])])
                        var trial = lets
                        trial[baseName] = lets[l] ?? current.lets[l]!
                        trial[l] = e
                        if let r = try? Self.extending(base.recipe, lets: trial, architecture: archOverrides, book: book),
                           let (a, _) = try? evaluate(r, config: probe.tinyConfig), a.canonical == target.canonical {
                            lets = trial; found = true
                            break
                        }
                    }
                case .literal:
                    break
                }
                if !found { gaps.append("\(change)") }
            }
        }

        // The recipe, checked on the tiny config.
        var recipeData: Data? = nil
        var generated: Recipe? = nil
        var bookWith = book
        if let name {
            let family = probe.className.hasSuffix("ForCausalLM") ? String(probe.className.dropLast("ForCausalLM".count))
                                                                    : probe.className
            var o: [String: RValue] = [
                "recipe": .num(1), "extends": .str(base.recipe), "family": .str(family),
                "modelTypes": .list(claimed ? [] : [.str(probe.modelType)]),
                "description": .str("Written by `metalchicken import` from transformers \(probe.transformersVersion)'s "
                    + "\(probe.className) (base \(base.recipe))"
                    + (result.changes.isEmpty ? "." : ": " + result.changes.map(\.description).joined(separator: "; ") + ".")),
            ]
            let (fixed, notes) = matchDefaults(base: base.recipe, lets: lets, architecture: archOverrides)
            lets = fixed
            checks += notes
            if !lets.isEmpty { o["let"] = .obj(lets) }
            if !archOverrides.isEmpty { o["architecture"] = .obj(archOverrides) }
            // Pins: what the recipe does not read but the computation
            // depends on may take only the probed values.
            var pinFiles = book.files
            pinFiles[name] = try Recipe.File(name: name, json: JSONSerialization.data(withJSONObject: RValue.obj(o).json))
            if let r = try RecipeBook(files: pinFiles).recipe(named: name),
               let (_, reads) = try? evaluateReal(r, resolved: false) {
                let pins = self.pins(unreadBy: reads)
                if !pins.isEmpty {
                    o["checks"] = .obj(pins)
                    checks.append("recipe refuses other values of: " + pins.keys.sorted().map { String($0.dropFirst("importPin_".count)) }.joined(separator: ", "))
                }
            }
            let data = try JSONSerialization.data(withJSONObject: RValue.obj(o).json, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            var files = book.files
            files[name] = try Recipe.File(name: name, json: data)
            bookWith = try RecipeBook(files: files)
            generated = bookWith.recipe(named: name)
            recipeData = data
            let (tinyArch, _) = try evaluate(generated!, config: probe.tinyConfig)
            let tinyTarget = (gaps.isEmpty ? result.architecture : target).setting(["family"], .str(family))
            checks.append(tinyArch.canonical == tinyTarget.canonical
                ? "recipe on the tiny config: the description found" : "recipe on the tiny config: DIFFERS from the description found")
            if !probe.hasReference {
                checks.removeLast()     // no tiny config
            } else if let k = firstFailing(tinyArch) {
                checks.append("recipe on the tiny model: layers 1...\(k) disagree with transformers")
            } else {
                checks.append("recipe on the tiny model: all \(probe.layers) layer prefixes agree with transformers")
            }
        } else {
            // The base recipe is used as it is: its defaults are only
            // reported (a fix belongs in its own file).
            let (_, notes) = matchDefaults(base: base.recipe, lets: lets, architecture: [:])
            for n in notes {
                checks.append("base recipe " + base.recipe + ": " + n.replacingOccurrences(of: " set to the class's", with: " DIFFERS from the class's; matches with"))
            }
        }

        // The real config: what the changes make of the base there.
        let baseRecipe = try base.supplied.isEmpty ? book.recipe(named: base.recipe)!
            : Self.extending(base.recipe, lets: base.supplied, book: book)
        let (baseReal, readsReal) = try evaluateReal(baseRecipe, resolved: true)
        var expected = try applyAll(result.changes, to: baseReal, config: probe.resolvedConfig)
        if let generated { expected = expected.setting(["family"], .str(generated.family)) }
        var general = false
        if let generated {
            do {
                let (a, _) = try evaluateReal(generated, resolved: false)
                if let d = a.firstDifference(expected) {
                    checks.append("recipe on the real config (raw): differs at \(d) (the instance gives transformers' resolved values)")
                } else {
                    general = true
                    checks.append("recipe on the real config (raw): the expected description")
                }
            } catch {
                checks.append("recipe on the real config (raw): \(error) (the instance gives transformers' resolved values)")
            }
        }

        // The instance: the recipe alone if it is general, else with the
        // resolved values it reads, else with literal layers.
        let instanceName = (probe.repo?.split(separator: "/").last.map(String.init) ?? probe.modelType).lowercased()
        let usedKeys = readsReal.union(result.changes.compactMap { if case .pattern(_, _, let k, _) = $0 { k } else { nil } })
        var config: [String: RValue] = [:]
        for k in usedKeys.sorted() where probe.resolvedConfig[k] != nil && probe.rawText[k] != probe.resolvedConfig[k] {
            config[k] = probe.resolvedConfig[k]!
        }
        let recipeForInstance = name ?? base.recipe
        var attempts: [([String: RValue], [String: RValue])] = [([:], [:]), (config, [:])]
        attempts.append((config, ["layers": .list(expected.layerList)]))
        var instanceData: Data? = nil
        var why: [String] = []
        for (cfg, arch) in attempts {
            var o: [String: RValue] = [
                "instance": .num(1), "repo": .str(probe.repo ?? "unknown/unknown"),
                "revision": .str(probe.revision ?? String(repeating: "0", count: 40)),
                "recipe": .str(recipeForInstance),
                // The published floats (F32 checkpoints as stored, others BF16).
                "formats": .obj([Self.publishedFormat(probe.rawConfig): .obj([:])]),
                "description": .str(probe.hasReference
                    ? "Written by `metalchicken import` (\(probe.className)); not yet checked against transformers on the real weights"
                    : "UNVERIFIED: written by `metalchicken import` (\(probe.className)) from config.json and the weights' names and shapes only"),
            ]
            if !cfg.isEmpty { o["config"] = .obj(cfg) }
            if !arch.isEmpty { o["overrides"] = .obj(["architecture": .obj(arch)]) }
            let data = try JSONSerialization.data(withJSONObject: RValue.obj(o).json, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            let raw = try JSONSerialization.data(withJSONObject: RValue.obj(probe.rawConfig).json)
            let got: RValue
            do {
                let inst = try ModelInstance(name: instanceName, json: data)
                got = try ModelArchitecture.parse(json: raw, recipes: bookWith, instance: inst).jsonValue
            } catch { why.append("\(error)"); continue }
            if let d = got.firstDifference(expected) { why.append(d) } else {
                instanceData = data
                checks.append("instance on the real config: the expected description"
                    + (cfg.isEmpty ? "" : " (with \(cfg.count) resolved config value(s))")
                    + (arch.isEmpty ? "" : " (with literal layers)"))
                break
            }
        }
        guard let instanceData else {
            throw ImportError("no instance reproduces the expected description of the real config: " + why.joined(separator: "; "))
        }
        if probe.revision == nil { checks.append("instance: repo and revision unknown (fill them in)") }
        return Proposal(recipeName: name, recipe: recipeData, instanceName: instanceName, instance: instanceData,
                     checks: checks, gaps: gaps, recipeGeneral: general, architecture: expected)
    }
}
