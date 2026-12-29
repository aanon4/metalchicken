import Foundation

extension Converter {
    /// Files copied beside the weights when the source has them.
    public static let sideFiles = ["generation_config.json", "tiktoken.model", "tokenizer.json", "tokenizer_config.json",
                                   "chat_template.jinja", "special_tokens_map.json"]

    /// The source's weight files in order (its index's, else every
    /// *.safetensors), by natural order of their names.
    public static func sourceFiles(_ src: URL) throws -> [String] {
        let index = src.appendingPathComponent("model.safetensors.index.json")
        var names: Set<String>
        if let data = try? Data(contentsOf: index) {
            guard let map = (try JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String] else {
                throw ConversionError.refused("\(index.path): no weight_map")
            }
            names = Set(map.values)
        } else {
            names = Set(try FileManager.default.contentsOfDirectory(atPath: src.path).filter { $0.hasSuffix(".safetensors") })
        }
        return names.sorted { $0.compare($1, options: .numeric) == .orderedAscending }
    }

    /// quantization_config as quantize_int4.py writes it.
    func quantizationConfig(hasTable: Bool, deltaNet: Bool = false) -> JSONObject {
        let null = NSNull()
        func weights(_ extra: [(String, Any)]) -> JSONObject { JSONObject(extra) }
        var g0w = weights([("actorder", null), ("block_structure", null), ("dynamic", false), ("group_size", Quantize.group),
                           ("num_bits", 4), ("observer", "minmax"), ("observer_kwargs", JSONObject([])), ("strategy", "group"),
                           ("symmetric", true), ("type", "int")])
        var g0 = JSONObject([("input_activations", null), ("output_activations", null), ("targets", ["Linear"])])
        if mxfp4 { g0w = g0w.setting("type", "float") }
        g0 = g0.setting("weights", g0w)
        if mxfp4 { g0 = g0.setting("format", "mxfp4-bf16-pack-quantized") }
        var groups = JSONObject([("group_0", g0)])
        if hasTable {
            groups = groups.setting("group_1", JSONObject([
                ("format", WeightQuantization.int8InlineFormat), ("input_activations", null), ("output_activations", null),
                ("targets", [#"re:.*\.ngram_embedding\.shard_\d+$"#]),
                ("weights", JSONObject([("actorder", null), ("block_structure", null), ("dynamic", false), ("group_size", null),
                                        ("num_bits", 8), ("observer", "minmax"), ("observer_kwargs", JSONObject([])),
                                        ("strategy", "channel"), ("symmetric", true), ("type", "int"), ("scale_dtype", "float32")])),
            ]))
        }
        let standard = [#"re:.*self_attn.*"#, #"re:.*shared_experts.*"#, #"re:.*mlp\.(gate|up|gate_up|down)_proj.*"#, #"re:.*lm_head.*"#]
        var ignore = standard
        if options.linears || options.head {
            // The Linears left float.
            ignore = [#"re:.*mlp\.gate$"#, #"re:.*block_sparse_moe\.gate$"#, #"re:.*shared_expert_gate.*"#, #"re:.*linear_attn.*"#,
                      #"re:.*indexer.*"#, #"re:.*hyper_connection.*"#, #"re:.*ple.*"#]
            if !options.linears { ignore += standard.prefix(3) } else if !quantizeAttention { ignore.append(#"re:.*self_attn.*"#) }
            if !options.head { ignore.append(#"re:.*lm_head.*"#) }
            if quantizeMixer && options.linears { ignore += [#"re:.*mixer\.(a|b)_proj$"#, #"re:.*loop_.*"#, #"re:.*state_update.*"#] }
            if deltaNet, let i = ignore.firstIndex(of: #"re:.*linear_attn.*"#) { ignore[i] = #"re:.*linear_attn\.in_proj_(a|b)$"# }
        }
        return JSONObject([("config_groups", groups), ("format", "pack-quantized"), ("ignore", ignore),
                           ("kv_cache_scheme", null), ("quant_method", "compressed-tensors"),
                           ("quantization_status", "compressed")])
    }

    /// Writes `dst`'s index (from its files' headers), config.json (the
    /// source's, edited), the side files, a bundled chat template if
    /// `chatTemplate` names one and the source has none, and
    /// metalchicken.json (`info`, with the format and scope filled in).
    /// Returns the weights' total size.
    @discardableResult
    public func finish(source src: URL, into dst: URL, info: ModelCatalog.ConvertedInfo, chatTemplate: String? = nil) throws -> Int {
        let fm = FileManager.default
        guard var config = try JSONObject.parse(Data(contentsOf: src.appendingPathComponent("config.json"))) as? JSONObject else {
            throw ConversionError.refused("config.json is not an object")
        }
        config.pairs.removeAll { $0.0 == "auto_map" }
        var weightMap: [(String, String)] = [], total = 0, hasTable = false, quantized = false, deltaNet = false
        let files = try fm.contentsOfDirectory(atPath: dst.path).filter { $0.hasSuffix(".safetensors") }.sorted()
        for f in files {
            let st = try SafeTensorsFile(url: dst.appendingPathComponent(f))
            for k in st.tensors.keys {
                weightMap.append((k, f))
                hasTable = hasTable || Self.matches(Self.table, k)
                quantized = quantized || k.hasSuffix(".weight_packed")
                deltaNet = deltaNet || Self.matches(Self.deltaNetPacked, k)
            }
            total += st.fileSize
        }
        weightMap.sort { $0.0.utf8.lexicographicallyPrecedes($1.0.utf8) }
        quantized = quantized || hasTable
        if quantized {
            config = config.setting("quantization_config", quantizationConfig(hasTable: hasTable, deltaNet: deltaNet))
        } else {
            config.pairs.removeAll { $0.0 == "quantization_config" }
        }
        func edit(_ c: JSONObject) -> JSONObject {
            var c = c
            if options.head && tied { c = c.setting("tie_word_embeddings", false) }
            for k in ["torch_dtype", "dtype"] where c[k] as? String == "float16" { c = c.setting(k, "bfloat16") }
            return c
        }
        if let text = config["text_config"] as? JSONObject { config = config.setting("text_config", edit(text)) }
        config = edit(config)

        let index = JSONObject([("metadata", JSONObject([("total_size", total)])),
                                ("weight_map", JSONObject(weightMap.map { ($0.0, $0.1 as Any) }))])
        try Data((JSONText.pretty(index) + "\n").utf8).write(to: dst.appendingPathComponent("model.safetensors.index.json"))
        try Data((JSONText.pretty(config) + "\n").utf8).write(to: dst.appendingPathComponent("config.json"))
        for f in Self.sideFiles where fm.fileExists(atPath: src.appendingPathComponent(f).path) {
            let to = dst.appendingPathComponent(f)
            if fm.fileExists(atPath: to.path) { try fm.removeItem(at: to) }
            try fm.copyItem(at: src.appendingPathComponent(f).resolvingSymlinksInPath(), to: to)
        }
        if let name = chatTemplate, !Self.hasChatTemplate(src) {
            guard let url = Bundle.module.url(forResource: name, withExtension: "jinja", subdirectory: "ChatTemplates") else {
                throw ConversionError.refused("no bundled chat template '\(name)'")
            }
            try Data(contentsOf: url).write(to: dst.appendingPathComponent("chat_template.jinja"))
        }
        var meta = info
        if quantized {
            meta.format = mxfp4 ? "mxfp4" : "int4"
            meta.int4 = mxfp4 ? "experts-mxfp4" : options.scope
        } else {
            meta.format = meta.format ?? "bf16"
        }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try enc.encode(meta).write(to: dst.appendingPathComponent(ModelCatalog.convertedInfoFile))
        return total
    }

    static func hasChatTemplate(_ src: URL) -> Bool {
        if FileManager.default.fileExists(atPath: src.appendingPathComponent("chat_template.jinja").path) { return true }
        guard let d = try? Data(contentsOf: src.appendingPathComponent("tokenizer_config.json")),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return false }
        if let s = o["chat_template"] as? String { return !s.isEmpty }
        return o["chat_template"] != nil && !(o["chat_template"] is NSNull)
    }

    /// Every weight file of `src`, then `finish`.
    @discardableResult
    public func convertAll(source src: URL, into dst: URL, info: ModelCatalog.ConvertedInfo,
                           chatTemplate: String? = nil, progress: ((Int, Int, String) -> Void)? = nil) throws -> Stats {
        // Its int4 tensors pass through, so their scales must be what is asked for.
        if let d = try? Data(contentsOf: src.appendingPathComponent(ModelCatalog.convertedInfoFile)),
           let made = try? JSONDecoder().decode(ModelCatalog.ConvertedInfo.self, from: d).int4, made != "experts-mxfp4",
           made.split(separator: "+").contains("fitted") != options.fitted {
            throw ConversionError.refused("its int4 weights were made \(options.fitted ? "without" : "with") fitted scales: convert from the original")
        }
        var stats = Stats()
        let files = try Self.sourceFiles(src)
        for (i, f) in files.enumerated() {
            stats = stats + (try convert(file: src.appendingPathComponent(f), into: dst))
            progress?(i + 1, files.count, f)
        }
        try finish(source: src, into: dst, info: info, chatTemplate: chatTemplate)
        return stats
    }
}
