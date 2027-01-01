import Foundation

// Converting a Hugging Face checkpoint into the folder the engine reads
// (`metalchicken convert`, the downloader): what tools/quantize_int4.py does,
// in Swift and with its arithmetic (Quantize.swift), so a folder made here
// holds the tensors the Python tool wrote (ConverterTests compare them on
// every converted fixture). Shard by shard: `convert(file:into:)` writes
// one source file's tensors, `finish` the index, config and side files.
//
// Routed experts become int4 (group 32, BF16 scales): per expert
// (`experts.E.{gate,up,down}_proj`, Mixtral's w1 / w3 / w2, Nemotron-H's
// up / down), or split from fused tensors (`mlp.experts.gate_up_proj`
// [E, 2I, H] gate rows first and `down_proj` [E, H, I]; Granite's
// `block_sparse_moe.input_linear` / `output_linear`; gpt-oss's transposed
// [E, H, 2I] with gate / up columns interleaved and biases); an MXFP4
// checkpoint's experts are rewritten exactly. `linears` / `head` also
// quantise the plain linears (attention q / k / v / o outside MLA, dense
// MLP and shared expert, Gated DeltaNet's qkv / z / out projections;
// hyper-connection weights stay float: int4 there broke Qwen4) and lm_head (a tied head becomes its own, the
// embedding kept). N-gram tables become int8 rows, each
// followed by its scale, in `ngram-*` files; MTP
// weights go to `mtp-*`, the token embedding to `embed-*`. F16 tensors
// kept float are written BF16 (the engine reads BF16 / F32). Vision
// tensors are dropped.

public enum ConversionError: Error, CustomStringConvertible, Equatable {
    case badScale(String, Int)
    case refused(String)
    case badTensor(String, String)

    public var description: String {
        switch self {
        case .badScale(let n, let e): "\(n): MXFP4 scale exponent \(e) outside 2...252"
        case .refused(let why): why
        case .badTensor(let n, let why): "tensor '\(n)': \(why)"
        }
    }
}

/// What a conversion makes of a checkpoint (an instance format's options).
public struct ConversionOptions: Codable, Equatable, Sendable {
    /// Routed experts to int4 (MXFP4 ones rewritten); false: floats only.
    public var experts: Bool
    /// The plain linears too.
    public var linears: Bool
    /// lm_head too.
    public var head: Bool
    /// Int4 scales chosen for the least rounding error (`Quantize.fittedScale`).
    public var fitted: Bool

    public init(experts: Bool = true, linears: Bool = false, head: Bool = false, fitted: Bool = false) {
        self.experts = experts; self.linears = linears; self.head = head; self.fitted = fitted
    }

    /// As metalchicken.json's "int4" names it: "experts", "experts+linears+head",
    /// "experts+linears+fitted".
    public var scope: String { (["experts"] + (linears ? ["linears"] : []) + (head ? ["head"] : []) + (fitted ? ["fitted"] : [])).joined(separator: "+") }
}

public final class Converter {
    public struct Stats: Sendable, Equatable {
        public var quantized = 0, fp4 = 0, copied = 0, dropped = 0, tableRows = 0
        /// Files of a converted source cloned whole (every tensor unchanged).
        public var clonedFiles = 0
        public init() {}
        static func + (a: Stats, b: Stats) -> Stats {
            var s = a
            s.quantized += b.quantized; s.fp4 += b.fp4; s.copied += b.copied; s.dropped += b.dropped; s.tableRows += b.tableRows
            s.clonedFiles += b.clonedFiles
            return s
        }
    }

    public let options: ConversionOptions
    /// The source's experts are MXFP4 (quantization_config quant_method).
    public let mxfp4: Bool
    let quantizeAttention: Bool
    /// Blocks named `mixer` hold the plain linears (Dory2).
    let quantizeMixer: Bool
    let tied: Bool
    let gptOssLayout: Bool
    /// Values per n-gram table row (nil: no table).
    let tableDim: Int?

    /// Model types whose fused experts are gpt-oss's transposed,
    /// interleaved layout (the same names as Qwen4's [E, 2I, H] layout).
    static let interleavedExpertTypes: Set<String> = ["gpt_oss"]

    /// `config`: the source's config.json; read by `instance` (or its
    /// model_type's recipe) for the facts the rules depend on.
    public init(config: Data, options: ConversionOptions, instance: ModelInstance? = nil,
                recipes: RecipeBook? = nil) throws {
        let top = try ModelArchitecture.configObject(config) ?? [:]
        let text = top["text_config"] as? [String: Any] ?? top
        let modelType = text["model_type"] as? String ?? top["model_type"] as? String
        let quant = top["quantization_config"] as? [String: Any]
        let groups = (quant?["config_groups"] as? [String: Any])?.values.compactMap { $0 as? [String: Any] } ?? []
        // OpenAI's MXFP4, or a copy whose MXFP4 experts this converter rewrote.
        mxfp4 = quant?["quant_method"] as? String == "mxfp4"
            || groups.contains { $0["format"] as? String == WeightQuantization.fp4Format }
        if mxfp4 && (options.linears || options.head) {
            throw ConversionError.refused("linears / head: not for MXFP4 checkpoints (their experts stay FP4)")
        }
        if mxfp4 && !options.experts {
            throw ConversionError.refused("an MXFP4 checkpoint's experts can only be rewritten, not kept as floats")
        }
        // Floats alone need no recipe (`metalchicken import` splits the experts of
        // models that have none yet).
        let arch: ModelArchitecture?
        do {
            arch = try ModelArchitecture.parse(json: config, recipes: recipes ?? RecipeBook.standard(), instance: instance)
        } catch where !options.experts && !options.linears && !options.head { arch = nil }
        quantizeAttention = arch?.layers.contains { l in l.mixers.contains { if case .mla = $0.mixer { true } else { false } } } == false
        quantizeMixer = arch?.layers.contains { l in
            l.mixers.contains { if case .gatedDeltaNet(let d) = $0.mixer { d.separateProjections } else { false } }
        } == true
        tied = arch?.tieWordEmbeddings ?? false
        tableDim = arch?.ngram?.headDim
        gptOssLayout = modelType.map(Self.interleavedExpertTypes.contains) ?? false
        self.options = options
    }

    // MARK: rules (quantize_int4.py's patterns)

    static func rx(_ p: String) -> NSRegularExpression { try! NSRegularExpression(pattern: p) }
    static let routed = rx(#"(^|\.)(mlp\.experts\.\d+\.(gate|up|down)_proj|block_sparse_moe\.experts\.\d+\.w[123]|mixer\.experts\.\d+\.(up|down)_proj)\.weight$"#)
    static let fused = rx(#"(^|\.)mlp\.experts\.(gate_up_proj|down_proj)$"#)
    static let graniteFused = rx(#"(^|\.)block_sparse_moe\.(input_linear|output_linear)\.weight$"#)
    static let gptOss = rx(#"(^|\.)mlp\.experts\.(gate_up_proj|down_proj)(_bias|_blocks|_scales)?$"#)
    static let table = rx(#"\.ngram_embedding\.shard_\d+\.weight$"#)
    /// Vision encoders (text only): Qwen's visual., Muse Glimmer's tower and adapter.
    static let vision = rx(#"(^|\.)(visual|vision_tower|vision_adapter|vision_projection|multi_modal_projector|mm_projector)\."#)
    static let head = rx(#"^(language_model\.)?lm_head\.weight$"#)
    static let mtp = rx(#"^mtp\."#)
    static let embed = rx(#"(^|\.)embed_tokens\.weight$"#)
    /// q / k / v / o, and an output gate's own projection (Muse Glimmer).
    static let attention = rx(#"(^|\.)self_attn\.(q|k|v|o|gate)_proj\.weight$"#)
    static let mlp = rx(#"(^|\.)mlp\.(shared_experts?\.)?(gate|up|down)_proj\.weight$"#)
    /// Gated DeltaNet's large projections (its b / a projections stay float).
    static let deltaNet = rx(#"(^|\.)linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"#)
    /// Dory2's blocks (`quantizeMixer`): DeltaProduct, attention and MLP; its b / a
    /// projections and the loop's conditioning stay float.
    static let mixer = rx(#"(^|\.)mixer\.(q|k|v|o|z|out|up|down)_proj\.weight$"#)
    static let deltaNetPacked = rx(#"(^|\.)linear_attn\.[a-z_]+\.weight_packed$"#)

    /// The capture groups of `re`'s match in `s` (nil: no match).
    static func groups(_ re: NSRegularExpression, _ s: String) -> [String?]? {
        guard let m = re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) else { return nil }
        return (0..<m.numberOfRanges).map { i in Range(m.range(at: i), in: s).map { String(s[$0]) } }
    }
    static func matches(_ re: NSRegularExpression, _ s: String) -> Bool { groups(re, s) != nil }

    /// Output file prefix of a written tensor ("": the main files).
    static func fileGroup(_ name: String) -> String {
        if matches(table, name) || (name.hasSuffix("_scale") && matches(table, String(name.dropLast("_scale".count)))) {
            return "ngram-"
        }
        if matches(mtp, name) { return "mtp-" }
        if matches(embed, name) { return "embed-" }
        return ""
    }

    // MARK: one source file

    static let fileGroups = ["ngram-", "mtp-", "embed-"]

    /// Converts `file` into `dst`/<name> and `dst`/{ngram,mtp,embed}-<name>.
    ///
    /// A file of a converted folder (one with metalchicken.json: converting
    /// a copy further, e.g. experts-only int4 to --linears --head) is read
    /// as its source: int4 and int8 tensors pass through (an older copy's
    /// n-gram scales move beside their rows), a file of a group
    /// (`embed-...`) keeps its name, and one whose tensors all pass through
    /// unchanged is cloned when its header is exactly what the writer would
    /// write (the same bytes, no extra space). A tensor that would leave its
    /// file's group (the head made from a tied embedding) is refused there:
    /// convert from the original checkpoint.
    @discardableResult
    public func convert(file: URL, into dst: URL) throws -> Stats {
        let fm = FileManager.default
        try fm.createDirectory(at: dst, withIntermediateDirectories: true)
        let src = try SafeTensorsFile(url: file)
        let convertedSource = fm.fileExists(atPath: file.deletingLastPathComponent()
            .appendingPathComponent(ModelCatalog.convertedInfoFile).path)
        let fileName = file.lastPathComponent
        let sourceGroup = convertedSource ? Self.fileGroups.first { fileName.hasPrefix($0) } : nil
        let base = sourceGroup.map { String(fileName.dropFirst($0.count)) } ?? fileName
        var stats = Stats()
        var byGroup: [String: [SafeTensorsWriter.Tensor]] = [:]
        var unchanged = true
        for name in src.tensors.keys.sorted() {
            let before = stats.copied
            let outs = try transform(name, src, &stats)
            let info = src.tensors[name]!
            unchanged = unchanged && outs.count == 1 && outs[0].name == name && outs[0].dtype == info.dtype
                && stats.copied == before + 1
            for t in outs {
                let group = Self.fileGroup(t.name)
                if convertedSource, group != (sourceGroup ?? "") {
                    throw ConversionError.refused("\(fileName): '\(t.name)' would move to another file group; "
                                                  + "convert from the original checkpoint instead")
                }
                byGroup[group, default: []].append(t)
            }
        }
        for (prefix, tensors) in byGroup.sorted(by: { $0.key < $1.key }) where !tensors.isEmpty {
            let to = dst.appendingPathComponent(prefix + base)
            if convertedSource, unchanged, byGroup.count == 1,
               SafeTensorsWriter.layout(tensors, metadata: ["format": "pt"]) == src.headerData,
               src.fileSize == 8 + src.headerData.count + tensors.reduce(0, { $0 + $1.byteCount }) {
                if fm.fileExists(atPath: to.path) { try fm.removeItem(at: to) }
                if clonefile(file.resolvingSymlinksInPath().path, to.path, 0) == 0 { stats.clonedFiles += 1; continue }
            }
            _ = try withExtendedLifetime(src) { try SafeTensorsWriter.write(tensors, to: to) }
        }
        return stats
    }

    typealias Out = SafeTensorsWriter.Tensor

    func view(_ src: SafeTensorsFile, _ name: String) throws -> (TensorInfo, UnsafeRawBufferPointer) {
        let info = try src.info(name)
        return (info, try src.bytes(name))
    }

    func float2D(_ info: TensorInfo, _ bytes: UnsafeRawBufferPointer) throws -> MatrixView {
        guard info.shape.count == 2, [.f32, .bf16, .f16].contains(info.dtype) else {
            throw ConversionError.badTensor(info.name, "expected a 2-D float matrix, found \(info.dtype.rawValue) \(info.shape)")
        }
        return MatrixView(bytes, dtype: info.dtype, rows: info.shape[0], cols: info.shape[1])
    }

    /// `base` + weight_{packed,scale,shape} of one matrix, quantised when written.
    func int4(_ base: String, _ w: MatrixView, _ stats: inout Stats) -> [Out] {
        stats.quantized += 1
        // Quantised once, on the first of the three tensors written.
        final class Once: @unchecked Sendable { var v: (packed: Data, scales: Data)? }
        let once = Once(), fitted = options.fitted
        func get() -> (packed: Data, scales: Data) {
            if let v = once.v { return v }
            let v = Quantize.int4(w, fitted: fitted)
            once.v = v
            return v
        }
        var shape = Data(count: 8)
        shape.withUnsafeMutableBytes { $0.storeBytes(of: Int32(w.rows).littleEndian, toByteOffset: 0, as: Int32.self)
            $0.storeBytes(of: Int32(w.cols).littleEndian, toByteOffset: 4, as: Int32.self) }
        return [
            Out(name: base + "weight_packed", dtype: .i32, shape: [w.rows, w.cols / 8]) { sink in
                let v = get(); try v.packed.withUnsafeBytes { try sink($0) }
            },
            Out(name: base + "weight_scale", dtype: .bf16, shape: [w.rows, w.cols / Quantize.group]) { sink in
                let v = get(); try v.scales.withUnsafeBytes { try sink($0) }; once.v = nil
            },
            Out(name: base + "weight_shape", dtype: .i32, shape: [2], data: shape),
        ]
    }

    /// A float tensor copied (F16 written BF16).
    func copy(_ name: String, _ info: TensorInfo, _ bytes: UnsafeRawBufferPointer, as outName: String? = nil) -> Out {
        if info.dtype == .f16 {
            let n = info.elementCount
            let v = MatrixView(bytes, dtype: .f16, rows: 1, cols: n)
            return Out(name: outName ?? name, dtype: .bf16, shape: info.shape) { sink in
                try v.gathered(toBF16: true).1.withUnsafeBytes { try sink($0) }
            }
        }
        let b = bytes
        return Out(name: outName ?? name, dtype: info.dtype, shape: info.shape) { sink in try sink(b) }
    }

    /// One expert's matrix out of a fused tensor, not quantised.
    func floats(_ base: String, _ v: MatrixView, _ stats: inout Stats) -> Out {
        stats.copied += 1
        return Out(name: base + "weight", dtype: v.dtype == .f16 ? .bf16 : v.dtype, shape: [v.rows, v.cols]) { sink in
            try v.gathered(toBF16: true).1.withUnsafeBytes { try sink($0) }
        }
    }

    static let anyExpert = rx(#"(^|\.)experts\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"#)

    /// Whether these options make float matrix `name` int4 (or rewrite it
    /// as MXFP4): what an int4 tensor of a converted source must be.
    func quantizes(_ name: String) -> Bool {
        if options.experts, Self.matches(Self.anyExpert, name) { return true }
        if options.linears, (quantizeAttention && Self.matches(Self.attention, name)) || Self.matches(Self.mlp, name)
            || Self.matches(Self.deltaNet, name) || quantizeMixer && Self.matches(Self.mixer, name) { return true }
        return options.head && Self.matches(Self.head, name)
    }

    /// The tensors to write for source tensor `name`.
    func transform(_ name: String, _ src: SafeTensorsFile, _ stats: inout Stats) throws -> [Out] {
        if Self.matches(Self.vision, name) { stats.dropped += 1; return [] }
        if name.hasSuffix(".weight_packed"), !quantizes(String(name.dropLast("_packed".count))) {
            throw ConversionError.refused("'\(name)' is int4 already, which these options would not make it "
                                          + "(scope \(options.scope)): convert with options covering it, or from the original")
        }
        let (info, bytes) = try view(src, name)
        if gptOssLayout, let g = Self.groups(Self.gptOss, name) {
            return try gptOssExperts(name, kind: g[2]!, suffix: g[3] ?? "", info, bytes, src, &stats)
        }
        if options.experts, Self.matches(Self.routed, name) {
            return int4(String(name.dropLast("weight".count)), try float2D(info, bytes), &stats)
        }
        let fm = Self.groups(Self.fused, name), gm = Self.groups(Self.graniteFused, name)
        if fm != nil || gm != nil && options.experts {
            guard info.shape.count == 3, [.f32, .bf16, .f16].contains(info.dtype) else {
                throw ConversionError.badTensor(name, "expected [experts, out, in] floats, found \(info.shape)")
            }
            let prefix: String, gateUp: Bool
            if let gm {
                prefix = String(name.dropLast((gm[2]! + ".weight").count)) + "experts."
                gateUp = gm[2] == "input_linear"
            } else {
                prefix = String(name.dropLast(fm![2]!.count))
                gateUp = fm![2] == "gate_up_proj"
            }
            let (e, rows, cols) = (info.shape[0], info.shape[1], info.shape[2])
            var out: [Out] = []
            // Kept float (Granite's stay fused: the engine reads them so).
            func expert(_ base: String, _ v: MatrixView) -> [Out] {
                options.experts ? int4(base, v, &stats) : [floats(base, v, &stats)]
            }
            for x in 0..<e {
                let at = x * rows * cols
                if gateUp {
                    let inter = rows / 2
                    out += expert("\(prefix)\(x).gate_proj.", MatrixView(bytes, dtype: info.dtype, offset: at, rows: inter, cols: cols))
                    out += expert("\(prefix)\(x).up_proj.", MatrixView(bytes, dtype: info.dtype, offset: at + inter * cols, rows: inter, cols: cols))
                } else {
                    out += expert("\(prefix)\(x).down_proj.", MatrixView(bytes, dtype: info.dtype, offset: at, rows: rows, cols: cols))
                }
            }
            return out
        }
        if options.linears, (quantizeAttention && Self.matches(Self.attention, name)) || Self.matches(Self.mlp, name)
            || Self.matches(Self.deltaNet, name) || quantizeMixer && Self.matches(Self.mixer, name) {
            return int4(String(name.dropLast("weight".count)), try float2D(info, bytes), &stats)
        }
        if options.head, Self.matches(Self.head, name) {
            // A tied checkpoint's stored copy: the int4 head is made from
            // the embedding (transformers ignores this copy too).
            if tied { stats.dropped += 1; return [] }
            return int4(String(name.dropLast("weight".count)), try float2D(info, bytes), &stats)
        }
        if options.head, tied, Self.matches(Self.embed, name), !name.hasPrefix("mtp.") {
            stats.copied += 1
            return [copy(name, info, bytes)] + int4((name.hasPrefix("language_model.") ? "language_model." : "") + "lm_head.", try float2D(info, bytes), &stats)
        }
        if Self.matches(Self.table, name), info.dtype != .i8 {
            let w = try float2D(info, bytes)
            stats.tableRows += w.rows
            return [Out(name: name, dtype: .i8, shape: [w.rows, w.cols + NGramTable.scaleBytes]) { sink in
                try Quantize.int8Rows(w).withUnsafeBytes { try sink($0) }
            }]
        }
        // A converted source's int8 rows: with their scales already, or
        // (before 2026-12-28) beside a tensor of scales, merged here.
        if Self.matches(Self.table, name), info.shape != [info.shape[0], (tableDim ?? 0) + NGramTable.scaleBytes] {
            let scaleName = name + "_scale"
            guard let d = tableDim, info.shape == [info.shape[0], d], src.tensors[scaleName] != nil else {
                throw ConversionError.badTensor(name, "int8 n-gram rows \(info.shape) without their scales in the same file")
            }
            let (si, sb) = try view(src, scaleName)
            guard si.dtype == .f32, si.elementCount == info.shape[0] else {
                throw ConversionError.badTensor(scaleName, "expected F32 [\(info.shape[0])], found \(si.dtype.rawValue) \(si.shape)")
            }
            let rows = info.shape[0]
            stats.tableRows += rows
            return [Out(name: name, dtype: .i8, shape: [rows, d + NGramTable.scaleBytes]) { sink in
                try Quantize.inlineScales(values: bytes, scales: sb, rows: rows, d: d).withUnsafeBytes { try sink($0) }
            }]
        }
        if name.hasSuffix("_scale"), Self.matches(Self.table, String(name.dropLast("_scale".count))) {
            guard src.tensors[String(name.dropLast("_scale".count))] != nil else {
                throw ConversionError.badTensor(name, "n-gram scales without their rows in the same file")
            }
            return []                                                 // written with the rows
        }
        stats.copied += 1
        return [copy(name, info, bytes)]
    }

    /// Per-expert tensors from one fused gpt-oss tensor.
    func gptOssExperts(_ name: String, kind: String, suffix: String, _ info: TensorInfo, _ bytes: UnsafeRawBufferPointer,
                       _ src: SafeTensorsFile, _ stats: inout Stats) throws -> [Out] {
        let prefix = String(name.dropLast((kind + suffix).count))       // "...mlp.experts."
        let gateUp = kind == "gate_up_proj"
        let e = info.shape[0]
        var out: [Out] = []
        switch suffix {
        case "_scales":
            return []                                                 // written with the blocks
        case "_bias":
            let n = info.shape[1]
            for x in 0..<e {
                let q = "\(prefix)\(x)."
                func part(_ outName: String, offset: Int, count: Int, stride: Int) -> Out {
                    let v = MatrixView(bytes, dtype: info.dtype, offset: x * n + offset, rows: 1, cols: count, colStride: stride)
                    let (t, d) = v.gathered(toBF16: true)
                    return Out(name: outName, dtype: t, shape: [count], data: d)
                }
                if gateUp {
                    out += [part(q + "gate_proj.bias", offset: 0, count: n / 2, stride: 2),
                            part(q + "up_proj.bias", offset: 1, count: n / 2, stride: 2)]
                } else {
                    out.append(part(q + "down_proj.bias", offset: 0, count: n, stride: 1))
                }
                stats.copied += 1
            }
        case "_blocks":
            guard options.experts else { throw ConversionError.refused("MXFP4 experts can only be rewritten") }
            let (si, sb) = try view(src, String(name.dropLast("_blocks".count)) + "_scales")
            let (rows, groups) = (info.shape[1], info.shape[2])
            guard info.shape.count == 4, info.shape[3] == 16, si.shape == [e, rows, groups] else {
                throw ConversionError.badTensor(name, "MXFP4 blocks \(info.shape) with scales \(si.shape)")
            }
            for x in 0..<e {
                let q = "\(prefix)\(x)."
                func fp4(_ base: String, first: Int, step: Int) throws -> [Out] {
                    let out = rows / step
                    let (p, s) = try Quantize.fp4(blocks: bytes, blockOffset: (x * rows + first) * groups * 16, rowStride: step * groups * 16,
                                                  scales: sb, scaleOffset: (x * rows + first) * groups, scaleStride: step * groups,
                                                  out: out, groups: groups, name: name)
                    stats.fp4 += 1
                    var shape = Data(count: 8)
                    shape.withUnsafeMutableBytes { $0.storeBytes(of: Int32(out), toByteOffset: 0, as: Int32.self)
                        $0.storeBytes(of: Int32(groups * 32), toByteOffset: 4, as: Int32.self) }
                    return [Out(name: base + "weight_packed", dtype: .i32, shape: [out, groups * 4], data: p),
                            Out(name: base + "weight_scale", dtype: .bf16, shape: [out, groups], data: s),
                            Out(name: base + "weight_shape", dtype: .i32, shape: [2], data: shape)]
                }
                if gateUp {
                    out += try fp4(q + "gate_proj.", first: 0, step: 2) + fp4(q + "up_proj.", first: 1, step: 2)
                } else {
                    out += try fp4(q + "down_proj.", first: 0, step: 1)
                }
            }
        default:                                                      // float [E, H, 2I] / [E, I, H]
            // One matrix per expert in any case: the engine reads no fused ones here.
            func expert(_ base: String, _ v: MatrixView) -> [Out] {
                options.experts ? int4(base, v, &stats) : [floats(base, v, &stats)]
            }
            let (h, w) = (info.shape[1], info.shape[2])
            for x in 0..<e {
                let q = "\(prefix)\(x).", at = x * h * w
                if gateUp {   // gate = t[e][:, 0::2].T: (r, c) at c * 2I + 2r
                    out += expert(q + "gate_proj.", MatrixView(bytes, dtype: info.dtype, offset: at, rows: w / 2, cols: h, rowStride: 2, colStride: w))
                    out += expert(q + "up_proj.", MatrixView(bytes, dtype: info.dtype, offset: at + 1, rows: w / 2, cols: h, rowStride: 2, colStride: w))
                } else {      // down = t[e].T
                    out += expert(q + "down_proj.", MatrixView(bytes, dtype: info.dtype, offset: at, rows: w, cols: h, rowStride: 1, colStride: w))
                }
            }
        }
        return out
    }
}
