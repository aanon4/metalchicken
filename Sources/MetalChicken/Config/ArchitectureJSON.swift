import Foundation

// The architecture description as JSON (format `ModelArchitecture.jsonFormat`):
// what a recipe evaluates to and what `metalchicken inspect --json` prints.
// Reading is strict: every key of every object must be one this file
// knows (a misspelt switch is an error, never a silent default), and a
// key left out takes the default written next to it here. Enums with
// payloads are one-key objects ({"attention": {...}}); weight names are
// written as their differences from `WeightNames.standard`. Floats that
// JSON cannot hold are the strings "Infinity", "-Infinity", "NaN".

extension ModelArchitecture {
    /// Version of the JSON form; a document names it as "format".
    public static let jsonFormat = 1

    /// The description from its JSON form.
    public static func fromJSON(_ data: Data) throws -> ModelArchitecture {
        try ArchitectureJSON.decoder().decode(ModelArchitecture.self, from: data)
    }

    /// The JSON form (keys sorted, defaults left out).
    public func jsonData() throws -> Data {
        try ArchitectureJSON.encoder().encode(self)
    }
}

enum ArchitectureJSON {
    static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "Infinity",
                                                                  negativeInfinity: "-Infinity", nan: "NaN")
        return d
    }
    static func encoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        e.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "Infinity",
                                                                negativeInfinity: "-Infinity", nan: "NaN")
        return e
    }
}

/// A key by name.
struct JSONKey: CodingKey {
    var stringValue: String
    var intValue: Int? { nil }
    init(_ s: String) { stringValue = s }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
}

/// Reads one JSON object; `finish()` throws if it has keys nobody read.
final class ObjectReader {
    let c: KeyedDecodingContainer<JSONKey>
    private var read: Set<String> = []

    init(_ decoder: Decoder) throws { c = try decoder.container(keyedBy: JSONKey.self) }

    var keys: [String] { c.allKeys.map(\.stringValue) }
    func has(_ k: String) -> Bool { c.contains(JSONKey(k)) }

    func req<T: Decodable>(_ k: String) throws -> T {
        read.insert(k)
        return try c.decode(T.self, forKey: JSONKey(k))
    }
    func opt<T: Decodable>(_ k: String) throws -> T? {
        read.insert(k)
        return try c.decodeIfPresent(T.self, forKey: JSONKey(k))
    }
    func get<T: Decodable>(_ k: String, _ d: T) throws -> T { try opt(k) ?? d }

    /// The one key of a one-key object (an enum case with its payload).
    func single() throws -> String {
        guard keys.count == 1 else {
            throw DecodingError.dataCorrupted(.init(codingPath: c.codingPath,
                                                    debugDescription: "expected one key, got \(keys.sorted())"))
        }
        return keys[0]
    }

    func finish() throws {
        let extra = keys.filter { !read.contains($0) }.sorted()
        guard extra.isEmpty else {
            throw DecodingError.dataCorrupted(.init(codingPath: c.codingPath, debugDescription: "unknown keys \(extra)"))
        }
    }

    func bad(_ what: String) -> Error {
        DecodingError.dataCorrupted(.init(codingPath: c.codingPath, debugDescription: what))
    }
}

/// Writes one JSON object, leaving out values equal to their default.
final class ObjectWriter {
    var c: KeyedEncodingContainer<JSONKey>
    init(_ encoder: Encoder) { c = encoder.container(keyedBy: JSONKey.self) }
    func put<T: Encodable>(_ k: String, _ v: T) throws { try c.encode(v, forKey: JSONKey(k)) }
    func put<T: Encodable & Equatable>(_ k: String, _ v: T, default d: T) throws { if v != d { try put(k, v) } }
    func opt<T: Encodable>(_ k: String, _ v: T?) throws { if let v { try put(k, v) } }
}

/// A string-named case (no payload) as a JSON string.
private func caseName<T: RawRepresentable>(_ d: Decoder, _: T.Type) throws -> T where T.RawValue == String {
    let s = try d.singleValueContainer().decode(String.self)
    guard let v = T(rawValue: s) else {
        throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "unknown value '\(s)'"))
    }
    return v
}

extension Activation: Codable {
    public init(from d: Decoder) throws { self = try caseName(d, Activation.self) }
    public func encode(to e: Encoder) throws { var c = e.singleValueContainer(); try c.encode(rawValue) }
}
extension NormSpec.Kind: Codable {
    public init(from d: Decoder) throws { self = try caseName(d, Self.self) }
    public func encode(to e: Encoder) throws { var c = e.singleValueContainer(); try c.encode(rawValue) }
}
extension NormSpec.Placement: Codable {
    public init(from d: Decoder) throws { self = try caseName(d, Self.self) }
    public func encode(to e: Encoder) throws { var c = e.singleValueContainer(); try c.encode(rawValue) }
}
extension RouterSpec.Scoring: Codable {
    public init(from d: Decoder) throws { self = try caseName(d, Self.self) }
    public func encode(to e: Encoder) throws { var c = e.singleValueContainer(); try c.encode(rawValue) }
}
extension RouterSpec.GroupScore: Codable {
    public init(from d: Decoder) throws { self = try caseName(d, Self.self) }
    public func encode(to e: Encoder) throws { var c = e.singleValueContainer(); try c.encode(rawValue) }
}
extension GatedDeltaNetSpec.Gate: Codable {
    static let names: [(Self, String)] = [(.sigmoid, "sigmoid"), (.silu, "silu")]
    public init(from d: Decoder) throws {
        let s = try d.singleValueContainer().decode(String.self)
        guard let v = Self.names.first(where: { $0.1 == s })?.0 else {
            throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "unknown value '\(s)'"))
        }
        self = v
    }
    public func encode(to e: Encoder) throws {
        var c = e.singleValueContainer()
        try c.encode(Self.names.first { $0.0 == self }!.1)
    }
}

extension Mamba2Spec.OutputNorm: Codable {
    static let names: [(Self, String)] = [(.gateThenNorm, "gateThenNorm"), (.normThenGate, "normThenGate"),
                                          (.gateOnly, "gateOnly")]
    public init(from d: Decoder) throws {
        let s = try d.singleValueContainer().decode(String.self)
        guard let v = Self.names.first(where: { $0.1 == s })?.0 else {
            throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "unknown value '\(s)'"))
        }
        self = v
    }
    public func encode(to e: Encoder) throws {
        var c = e.singleValueContainer()
        try c.encode(Self.names.first { $0.0 == self }!.1)
    }
}

// MARK: - The model

extension ModelArchitecture: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        let format: Int = try r.req("format")
        guard format == Self.jsonFormat else { throw r.bad("format \(format) (this engine reads \(Self.jsonFormat))") }
        family = try r.req("family")
        modelType = try r.req("modelType")
        wrapperModelType = try r.opt("wrapperModelType")
        vocabSize = try r.req("vocabSize")
        hiddenSize = try r.req("hiddenSize")
        maxPositionEmbeddings = try r.req("maxPositionEmbeddings")
        norm = try r.req("norm")
        tieWordEmbeddings = try r.get("tieWordEmbeddings", false)
        activation = try r.get("activation", .silu)
        gatedFFN = try r.get("gatedFFN", true)
        mlpBias = try r.get("mlpBias", false)
        embeddingScale = try r.opt("embeddingScale")
        finalLogitSoftcap = try r.opt("finalLogitSoftcap")
        embeddingNorm = try r.get("embeddingNorm", false)
        names = try r.get("names", .standard)
        residualScale = try r.opt("residualScale")
        mlpGateScale = try r.opt("mlpGateScale")
        mlpOutputScale = try r.opt("mlpOutputScale")
        logitScale = try r.opt("logitScale")
        parallelBlocks = try r.get("parallelBlocks", false)
        rope = try r.req("rope")
        layers = try r.req("layers")
        for i in layers.indices { layers[i].index = i }
        loop = try r.opt("loop")
        residual = try r.get("residual", .single)
        ngram = try r.opt("ngram")
        mtp = try r.opt("mtp")
        bosTokenID = try r.opt("bosTokenID")
        eosTokenIDs = try r.get("eosTokenIDs", [])
        padTokenID = try r.opt("padTokenID")
        quantMethod = try r.opt("quantMethod")
        quantization = try r.opt("quantization")
        storedDType = try r.opt("storedDType")
        try r.finish()
    }

    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("format", Self.jsonFormat)
        try w.put("family", family)
        try w.put("modelType", modelType)
        try w.opt("wrapperModelType", wrapperModelType)
        try w.put("vocabSize", vocabSize)
        try w.put("hiddenSize", hiddenSize)
        try w.put("maxPositionEmbeddings", maxPositionEmbeddings)
        try w.put("norm", norm)
        try w.put("tieWordEmbeddings", tieWordEmbeddings, default: false)
        try w.put("activation", activation, default: .silu)
        try w.put("gatedFFN", gatedFFN, default: true)
        try w.put("mlpBias", mlpBias, default: false)
        try w.opt("embeddingScale", embeddingScale)
        try w.opt("finalLogitSoftcap", finalLogitSoftcap)
        try w.put("embeddingNorm", embeddingNorm, default: false)
        try w.put("names", names, default: .standard)
        try w.opt("residualScale", residualScale)
        try w.opt("mlpGateScale", mlpGateScale)
        try w.opt("mlpOutputScale", mlpOutputScale)
        try w.opt("logitScale", logitScale)
        try w.put("parallelBlocks", parallelBlocks, default: false)
        try w.put("rope", rope)
        try w.put("layers", layers)
        try w.opt("loop", loop)
        try w.put("residual", residual, default: .single)
        try w.opt("ngram", ngram)
        try w.opt("mtp", mtp)
        try w.opt("bosTokenID", bosTokenID)
        try w.put("eosTokenIDs", eosTokenIDs, default: [])
        try w.opt("padTokenID", padTokenID)
        try w.opt("quantMethod", quantMethod)
        try w.opt("quantization", quantization)
        try w.opt("storedDType", storedDType)
    }
}

extension WeightQuantization: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        switch try r.single() {
        case "int4Grouped":
            let p: Int4Payload = try r.req("int4Grouped")
            self = .int4Grouped(groupSize: p.groupSize, ignore: p.ignore, int8Rows: p.int8Rows, fp4: p.fp4)
        case "unsupported":
            self = .unsupported(try r.req("unsupported"))
        case let k: throw r.bad("unknown quantization '\(k)'")
        }
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        switch self {
        case .int4Grouped(let g, let ignore, let rows, let fp4):
            try w.put("int4Grouped", Int4Payload(groupSize: g, ignore: ignore, int8Rows: rows, fp4: fp4))
        case .unsupported(let s): try w.put("unsupported", s)
        }
    }

    private struct Int4Payload: Codable {
        var groupSize: Int, ignore: [String], int8Rows: [String], fp4: Bool
        init(groupSize: Int, ignore: [String], int8Rows: [String], fp4: Bool) {
            self.groupSize = groupSize; self.ignore = ignore; self.int8Rows = int8Rows; self.fp4 = fp4
        }
        init(from d: Decoder) throws {
            let r = try ObjectReader(d)
            groupSize = try r.req("groupSize"); ignore = try r.get("ignore", [])
            int8Rows = try r.get("int8Rows", []); fp4 = try r.get("fp4", false)
            try r.finish()
        }
        func encode(to e: Encoder) throws {
            let w = ObjectWriter(e)
            try w.put("groupSize", groupSize); try w.put("ignore", ignore, default: [])
            try w.put("int8Rows", int8Rows, default: []); try w.put("fp4", fp4, default: false)
        }
    }
}

extension NormSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(kind: try r.get("kind", .rms), eps: try r.req("eps"), weightOffset: try r.get("weightOffset", 0),
                  placement: try r.get("placement", .pre), bias: try r.get("bias", true),
                  outputEps: try r.opt("outputEps"), finalWeightOffset: try r.opt("finalWeightOffset"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("kind", kind, default: .rms)
        try w.put("eps", eps)
        try w.put("weightOffset", weightOffset, default: 0)
        try w.put("placement", placement, default: .pre)
        try w.put("bias", bias, default: true)
        try w.opt("outputEps", outputEps)
        try w.opt("finalWeightOffset", finalWeightOffset)
    }
}

extension WeightNames: Codable {
    /// Every name, with its accessor: decoding starts from `standard`.
    private nonisolated(unsafe) static let strings: [(String, WritableKeyPath<WeightNames, String>)] = [
        ("embed", \.embed), ("layers", \.layers), ("attention", \.attention), ("linearAttention", \.linearAttention),
        ("mlp", \.mlp), ("inputNorm", \.inputNorm), ("ffnNorm", \.ffnNorm), ("finalNorm", \.finalNorm),
        ("head", \.head), ("expertGate", \.expertGate), ("expertUp", \.expertUp), ("expertDown", \.expertDown),
        ("router", \.router), ("mamba", \.mamba), ("gate", \.gate), ("up", \.up), ("down", \.down),
    ]
    private nonisolated(unsafe) static let optionals: [(String, WritableKeyPath<WeightNames, String?>)] = [
        ("attnOutNorm", \.attnOutNorm), ("ffnOutNorm", \.ffnOutNorm), ("moe", \.moe), ("gateUp", \.gateUp),
        ("fusedQKV", \.fusedQKV), ("fusedExpertGateUp", \.fusedExpertGateUp), ("fusedExpertDown", \.fusedExpertDown),
        ("layerSharedExpert", \.layerSharedExpert),
    ]

    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self = .standard
        roots = try r.get("roots", roots)
        for (k, p) in Self.strings { self[keyPath: p] = try r.get(k, self[keyPath: p]) }
        for (k, p) in Self.optionals { if let v: String = try r.opt(k) { self[keyPath: p] = v } }
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        let s = Self.standard
        try w.put("roots", roots, default: s.roots)
        for (k, p) in Self.strings { try w.put(k, self[keyPath: p], default: s[keyPath: p]) }
        for (k, p) in Self.optionals { try w.opt(k, self[keyPath: p]) }
    }
}

// MARK: - Layers

extension LayerSpec: Codable {
    /// A layer with one unscaled mixer is written {"mixer": ..., "ffn": ...};
    /// others {"mixers": [branches], "ffn": ...}. No "ffn": a mixer-only
    /// layer. The index is the layer's place in the list.
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        let ffn: FFNSpec? = try r.opt("ffn")
        if let m: MixerSpec = try r.opt("mixer") {
            guard !r.has("mixers") else { throw r.bad("both 'mixer' and 'mixers'") }
            self.init(index: 0, mixers: [MixerBranch(m)], ffn: ffn)
        } else {
            self.init(index: 0, mixers: try r.get("mixers", []), ffn: ffn)
        }
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        if mixers.count == 1, mixers[0].inputScale == nil, mixers[0].outputScale == nil {
            try w.put("mixer", mixers[0].mixer)
        } else {
            try w.put("mixers", mixers)
        }
        try w.opt("ffn", ffn)
    }
}

extension MixerBranch: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(try r.req("mixer"), inputScale: try r.opt("inputScale"), outputScale: try r.opt("outputScale"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("mixer", mixer)
        try w.opt("inputScale", inputScale)
        try w.opt("outputScale", outputScale)
    }
}

extension MixerSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        switch try r.single() {
        case "mla": self = .mla(try r.req("mla"))
        case "attention": self = .attention(try r.req("attention"))
        case "gatedDeltaNet": self = .gatedDeltaNet(try r.req("gatedDeltaNet"))
        case "mamba2": self = .mamba2(try r.req("mamba2"))
        case let k: throw r.bad("unknown mixer '\(k)'")
        }
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        switch self {
        case .mla(let m): try w.put("mla", m)
        case .attention(let a): try w.put("attention", a)
        case .gatedDeltaNet(let g): try w.put("gatedDeltaNet", g)
        case .mamba2(let m): try w.put("mamba2", m)
        }
    }
}

extension AttentionSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numHeads: try r.req("numHeads"), numKVHeads: try r.req("numKVHeads"), headDim: try r.req("headDim"),
                  softmaxScale: try r.req("softmaxScale"), outputGate: try r.get("outputGate", false),
                  qkNorm: try r.get("qkNorm", false), qkvBias: try r.get("qkvBias", false),
                  outputBias: try r.get("outputBias", false), slidingWindow: try r.opt("slidingWindow"),
                  logitSoftcap: try r.opt("logitSoftcap"), sinks: try r.get("sinks", false), rope: try r.opt("rope"),
                  indexer: try r.opt("indexer"), qkNormWhole: try r.get("qkNormWhole", false))
        gateProjection = try r.get("gateProjection", false)
        qkNormWeight = try r.get("qkNormWeight", true)
        try r.finish()
    }
    /// No "rope": a NoPE layer.
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numHeads", numHeads)
        try w.put("numKVHeads", numKVHeads)
        try w.put("headDim", headDim)
        try w.put("softmaxScale", softmaxScale)
        try w.put("outputGate", outputGate, default: false)
        try w.put("qkNorm", qkNorm, default: false)
        try w.put("qkNormWhole", qkNormWhole, default: false)
        try w.put("gateProjection", gateProjection, default: false)
        try w.put("qkNormWeight", qkNormWeight, default: true)
        try w.put("qkvBias", qkvBias, default: false)
        try w.put("outputBias", outputBias, default: false)
        try w.opt("slidingWindow", slidingWindow)
        try w.opt("logitSoftcap", logitSoftcap)
        try w.put("sinks", sinks, default: false)
        try w.opt("rope", rope)
        try w.opt("indexer", indexer)
    }
}

extension IndexerSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numHeads: try r.req("numHeads"), numKVHeads: try r.req("numKVHeads"), headDim: try r.req("headDim"),
                  compressRatio: try r.req("compressRatio"), budget: try r.req("budget"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numHeads", numHeads); try w.put("numKVHeads", numKVHeads); try w.put("headDim", headDim)
        try w.put("compressRatio", compressRatio); try w.put("budget", budget)
    }
}

extension Mamba2Spec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numHeads: try r.req("numHeads"), headDim: try r.req("headDim"), stateSize: try r.req("stateSize"),
                  groups: try r.req("groups"), convKernel: try r.req("convKernel"), convBias: try r.get("convBias", false),
                  projBias: try r.get("projBias", false), timeStepMin: try r.get("timeStepMin", 0),
                  timeStepMax: try r.get("timeStepMax", .infinity), normEps: try r.req("normEps"))
        outputNorm = try r.get("outputNorm", .gateThenNorm)
        projScales = try r.opt("projScales")
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numHeads", numHeads); try w.put("headDim", headDim); try w.put("stateSize", stateSize)
        try w.put("groups", groups); try w.put("convKernel", convKernel)
        try w.put("convBias", convBias, default: false); try w.put("projBias", projBias, default: false)
        try w.put("timeStepMin", timeStepMin, default: 0); try w.put("timeStepMax", timeStepMax, default: .infinity)
        try w.put("normEps", normEps)
        try w.put("outputNorm", outputNorm, default: .gateThenNorm)
        try w.opt("projScales", projScales)
    }
}

extension GatedDeltaNetSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numKeyHeads: try r.req("numKeyHeads"), numValueHeads: try r.req("numValueHeads"),
                  keyHeadDim: try r.req("keyHeadDim"), valueHeadDim: try r.req("valueHeadDim"),
                  convKernel: try r.req("convKernel"))
        outputGate = try r.get("outputGate", .sigmoid)
        updates = try r.get("updates", 1)
        separateProjections = try r.get("separateProjections", false)
        groupedNorm = try r.get("groupedNorm", false)
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numKeyHeads", numKeyHeads); try w.put("numValueHeads", numValueHeads)
        try w.put("keyHeadDim", keyHeadDim); try w.put("valueHeadDim", valueHeadDim); try w.put("convKernel", convKernel)
        try w.put("outputGate", outputGate, default: .sigmoid)
        try w.put("updates", updates, default: 1)
        try w.put("separateProjections", separateProjections, default: false)
        try w.put("groupedNorm", groupedNorm, default: false)
    }
}

extension LoopSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(firstLayer: try r.req("firstLayer"), layerCount: try r.req("layerCount"), count: try r.req("count"),
                  maxCount: try r.req("maxCount"), conditioningSize: try r.req("conditioningSize"),
                  adapterRank: try r.get("adapterRank", 0), inputMixing: try r.get("inputMixing", false))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("firstLayer", firstLayer); try w.put("layerCount", layerCount); try w.put("count", count)
        try w.put("maxCount", maxCount); try w.put("conditioningSize", conditioningSize)
        try w.put("adapterRank", adapterRank, default: 0); try w.put("inputMixing", inputMixing, default: false)
    }
}

extension MLASpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numHeads: try r.req("numHeads"), qLoraRank: try r.opt("qLoraRank"), kvLoraRank: try r.req("kvLoraRank"),
                  qkNopeHeadDim: try r.req("qkNopeHeadDim"), qkRopeHeadDim: try r.req("qkRopeHeadDim"),
                  vHeadDim: try r.req("vHeadDim"), softmaxScale: try r.req("softmaxScale"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numHeads", numHeads); try w.opt("qLoraRank", qLoraRank); try w.put("kvLoraRank", kvLoraRank)
        try w.put("qkNopeHeadDim", qkNopeHeadDim); try w.put("qkRopeHeadDim", qkRopeHeadDim)
        try w.put("vHeadDim", vHeadDim); try w.put("softmaxScale", softmaxScale)
    }
}

extension ResidualSpec: Codable {
    /// "single", or {"hyper": {"streams": N, "rank": R}}.
    public init(from d: Decoder) throws {
        if let s = try? d.singleValueContainer().decode(String.self) {
            guard s == "single" else {
                throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath, debugDescription: "unknown residual '\(s)'"))
            }
            self = .single
            return
        }
        let r = try ObjectReader(d)
        guard try r.single() == "hyper" else { throw r.bad("unknown residual '\(r.keys[0])'") }
        let h: [String: Int] = try r.req("hyper")
        guard let n = h["streams"], let rank = h["rank"], h.count == 2 else { throw r.bad("hyper needs streams and rank") }
        self = .hyper(streams: n, rank: rank)
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        switch self {
        case .single: var c = e.singleValueContainer(); try c.encode("single")
        case .hyper(let n, let rank): try ObjectWriter(e).put("hyper", ["streams": n, "rank": rank])
        }
    }
}

extension NGramSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(layer: try r.req("layer"), ngramSize: try r.req("ngramSize"), headsPerNgram: try r.req("headsPerNgram"),
                  embedDim: try r.req("embedDim"), convKernel: try r.req("convKernel"),
                  resetTokenID: try r.req("resetTokenID"), tableShards: try r.req("tableShards"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("layer", layer); try w.put("ngramSize", ngramSize); try w.put("headsPerNgram", headsPerNgram)
        try w.put("embedDim", embedDim); try w.put("convKernel", convKernel); try w.put("resetTokenID", resetTokenID)
        try w.put("tableShards", tableShards)
    }
}

extension MTPSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numLayers: try r.req("numLayers"), mixers: try r.req("mixers"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numLayers", numLayers); try w.put("mixers", mixers)
    }
}

// MARK: - Rope

extension RopeSpec: Codable {
    /// {"theta", "dim", "interleaved", "scaling": {"yarn" | "llama3" |
    /// "linear" | "longrope": {...}}}; no "scaling": plain rope.
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        theta = try r.req("theta")
        dim = try r.req("dim")
        interleaved = try r.get("interleaved", false)
        kind = try r.opt("scaling").map { (s: ScalingBox) in s.kind } ?? .standard
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("theta", theta); try w.put("dim", dim); try w.put("interleaved", interleaved, default: false)
        if kind != .standard { try w.put("scaling", ScalingBox(kind: kind)) }
    }

    private struct ScalingBox: Codable {
        var kind: Kind
        init(kind: Kind) { self.kind = kind }
        init(from d: Decoder) throws {
            let r = try ObjectReader(d)
            switch try r.single() {
            case "yarn": kind = .yarn(try r.req("yarn"))
            case "llama3": kind = .llama3(try r.req("llama3"))
            case "linear":
                let f: [String: Double] = try r.req("linear")
                guard let factor = f["factor"], f.count == 1 else { throw r.bad("linear needs only factor") }
                kind = .linear(factor: factor)
            case "longrope": kind = .longrope(try r.req("longrope"))
            case let k: throw r.bad("unknown rope scaling '\(k)'")
            }
            try r.finish()
        }
        func encode(to e: Encoder) throws {
            let w = ObjectWriter(e)
            switch kind {
            case .standard: break
            case .yarn(let y): try w.put("yarn", y)
            case .llama3(let l): try w.put("llama3", l)
            case .linear(let f): try w.put("linear", ["factor": f])
            case .longrope(let l): try w.put("longrope", l)
            }
        }
    }
}

extension YarnSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(factor: try r.req("factor"), originalMaxPositionEmbeddings: try r.req("originalMaxPositionEmbeddings"),
                  betaFast: try r.req("betaFast"), betaSlow: try r.req("betaSlow"), mscale: try r.req("mscale"),
                  mscaleAllDim: try r.req("mscaleAllDim"), attentionFactor: try r.req("attentionFactor"),
                  truncate: try r.get("truncate", true))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("factor", factor); try w.put("originalMaxPositionEmbeddings", originalMaxPositionEmbeddings)
        try w.put("betaFast", betaFast); try w.put("betaSlow", betaSlow); try w.put("mscale", mscale)
        try w.put("mscaleAllDim", mscaleAllDim); try w.put("attentionFactor", attentionFactor)
        try w.put("truncate", truncate, default: true)
    }
}

extension Llama3RopeSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(factor: try r.req("factor"), lowFreqFactor: try r.req("lowFreqFactor"),
                  highFreqFactor: try r.req("highFreqFactor"),
                  originalMaxPositionEmbeddings: try r.req("originalMaxPositionEmbeddings"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("factor", factor); try w.put("lowFreqFactor", lowFreqFactor); try w.put("highFreqFactor", highFreqFactor)
        try w.put("originalMaxPositionEmbeddings", originalMaxPositionEmbeddings)
    }
}

extension LongRopeSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(shortFactor: try r.req("shortFactor"), longFactor: try r.req("longFactor"),
                  originalMaxPositionEmbeddings: try r.req("originalMaxPositionEmbeddings"),
                  attentionFactor: try r.req("attentionFactor"))
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("shortFactor", shortFactor); try w.put("longFactor", longFactor)
        try w.put("originalMaxPositionEmbeddings", originalMaxPositionEmbeddings)
        try w.put("attentionFactor", attentionFactor)
    }
}

// MARK: - FFN

extension FFNSpec: Codable {
    /// {"dense": {"intermediateSize": N}} or {"moe": {...}}.
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        switch try r.single() {
        case "dense":
            let p: [String: Int] = try r.req("dense")
            guard let n = p["intermediateSize"], p.count == 1 else { throw r.bad("dense needs only intermediateSize") }
            self = .dense(intermediateSize: n)
        case "moe": self = .moe(try r.req("moe"))
        case let k: throw r.bad("unknown FFN '\(k)'")
        }
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        switch self {
        case .dense(let n): try w.put("dense", ["intermediateSize": n])
        case .moe(let m): try w.put("moe", m)
        }
    }
}

extension MoESpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(numRoutedExperts: try r.req("numRoutedExperts"), numSharedExperts: try r.get("numSharedExperts", 0),
                  topK: try r.req("topK"), expertIntermediateSize: try r.req("expertIntermediateSize"),
                  router: try r.req("router"), sharedIntermediateSize: try r.opt("sharedIntermediateSize"),
                  sharedExpertGate: try r.get("sharedExpertGate", false), expertBias: try r.get("expertBias", false),
                  expertActivation: try r.get("expertActivation", .silu), latentSize: try r.opt("latentSize"))
        try r.finish()
    }
    /// sharedIntermediateSize defaults to numSharedExperts * expertIntermediateSize.
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("numRoutedExperts", numRoutedExperts)
        try w.put("numSharedExperts", numSharedExperts, default: 0)
        try w.put("topK", topK)
        try w.put("expertIntermediateSize", expertIntermediateSize)
        try w.put("router", router)
        try w.put("sharedIntermediateSize", sharedIntermediateSize, default: numSharedExperts * expertIntermediateSize)
        try w.put("sharedExpertGate", sharedExpertGate, default: false)
        try w.put("expertBias", expertBias, default: false)
        try w.put("expertActivation", expertActivation, default: .silu)
        try w.opt("latentSize", latentSize)
    }
}

extension ExpertActivation: Codable {
    /// "silu", "relu2Ungated", or {"clampedSwiGLU": {"alpha": a, "limit": l}}.
    public init(from d: Decoder) throws {
        if let s = try? d.singleValueContainer().decode(String.self) {
            switch s {
            case "silu": self = .silu
            case "relu2Ungated": self = .relu2Ungated
            default: throw DecodingError.dataCorrupted(.init(codingPath: d.codingPath,
                                                             debugDescription: "unknown expert activation '\(s)'"))
            }
            return
        }
        let r = try ObjectReader(d)
        guard try r.single() == "clampedSwiGLU" else { throw r.bad("unknown expert activation '\(r.keys[0])'") }
        let p: [String: Float] = try r.req("clampedSwiGLU")
        guard let a = p["alpha"], let l = p["limit"], p.count == 2 else { throw r.bad("clampedSwiGLU needs alpha and limit") }
        self = .clampedSwiGLU(alpha: a, limit: l)
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        switch self {
        case .silu: var c = e.singleValueContainer(); try c.encode("silu")
        case .relu2Ungated: var c = e.singleValueContainer(); try c.encode("relu2Ungated")
        case .clampedSwiGLU(let a, let l): try ObjectWriter(e).put("clampedSwiGLU", ["alpha": a, "limit": l])
        }
    }
}

extension RouterSpec: Codable {
    public init(from d: Decoder) throws {
        let r = try ObjectReader(d)
        self.init(scoring: try r.req("scoring"), usesCorrectionBias: try r.get("usesCorrectionBias", false),
                  normalizeTopK: try r.req("normalizeTopK"), routedScalingFactor: try r.get("routedScalingFactor", 1),
                  numGroups: try r.get("numGroups", 1), topKGroups: try r.get("topKGroups", 1))
        logitBias = try r.get("logitBias", false)
        groupScore = try r.get("groupScore", .sumOfTopTwo)
        try r.finish()
    }
    public func encode(to e: Encoder) throws {
        let w = ObjectWriter(e)
        try w.put("scoring", scoring)
        try w.put("usesCorrectionBias", usesCorrectionBias, default: false)
        try w.put("normalizeTopK", normalizeTopK)
        try w.put("routedScalingFactor", routedScalingFactor, default: 1)
        try w.put("numGroups", numGroups, default: 1)
        try w.put("topKGroups", topKGroups, default: 1)
        try w.put("logitBias", logitBias, default: false)
        try w.put("groupScore", groupScore, default: .sumOfTopTwo)
    }
}
