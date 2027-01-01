import Foundation
import Testing
@testable import MetalChicken

/// A real Llama-family checkpoint (Qwen/Qwen3-1.7B, BF16, revision 70d244cc)
/// against transformers in float32 (tools/reference/dense_reference.py).
/// Opt-in: METALCHICKEN_SLOW_TESTS=1, the model's published floats in the
/// models folder (`metalchicken get qwen3-1.7b`; every real model here is found
/// by its instance, `TestPaths.checkpoint`) and the reference in
/// Models/qwen3-1.7b/reference.
@Suite(.serialized) struct DenseModelTests {
    struct Reference: Decodable {
        let prompt_ids: [Int]
        let last_logits: [Float]
        let generated: [Int]
        let margins: [Float]
        struct Case: Decodable { let text: String; let ids: [Int] }
        let tokenizer_cases: [Case]
        var long_prompt_ids: [Int]? = nil
        var long_last_logits: [Float]? = nil
        var cross_prompt_ids: [Int]? = nil
        var cross_generated: [Int]? = nil
        var cross_last_logits: [Float]? = nil
    }

    static let id = "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    static var referenceURL: URL { TestPaths.models.appendingPathComponent("qwen3-1.7b/reference/reference.json") }
    static var directory: URL? { TestPaths.checkpoint(id) }
    /// The same model converted with `quantize_int4.py --linears --head`
    /// into ~/Library/Application Support/MetalChicken/Models/qwen3-1.7b/int4 (metalchicken get qwen3-1.7b --format int4),
    /// its reference from `dense_reference.py ... --int4 CONVERTED_DIR`.
    static var int4Directory: URL {
        ModelCatalog.defaultModelsDirectory.appendingPathComponent("qwen3-1.7b/int4")
    }
    static var int4ReferenceURL: URL { TestPaths.models.appendingPathComponent("qwen3-1.7b-int4/reference/reference.json") }
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && directory != nil
            && FileManager.default.fileExists(atPath: referenceURL.path)
    }
    static var int4Enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
            && FileManager.default.fileExists(atPath: int4Directory.appendingPathComponent("config.json").path)
            && FileManager.default.fileExists(atPath: int4ReferenceURL.path)
    }
    static func reference(_ url: URL = referenceURL) throws -> Reference {
        try JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
    }

    static func check(directory: URL, reference url: URL, atol: Float, name: String, loops: Int? = nil) throws {
        let ref = try reference(url)
        let model = try MetalChicken.Model(directory: directory, context: MetalContext.accurate(), loops: loops)
        let logits = try model.makeSession(maxContext: 64).forward(ref.prompt_ids)
        let c = Comparison(logits, ref.last_logits, atol: atol, rtol: 0)
        #expect(c.passed, "\(name) last-token logits: \(c)")
        print("LOGITS \(name) short: \(c)")
        #expect(argmax(logits) == argmax(ref.last_logits))
        let out = try model.makeSession(maxContext: 64)
            .generateGreedy(prompt: ref.prompt_ids, maxNewTokens: ref.generated.count, stopAtEOS: false)
        #expect(out == ref.generated)
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs Qwen3-1.7B (metalchicken get) + dense_reference.py"))
    func logitsAndGreedyMatchReference() throws {
        // Measured max abs error 7.8e-5, logits up to 26 (2026-12-25, M1 Pro).
        try Self.check(directory: Self.directory!, reference: Self.referenceURL, atol: 5e-4, name: "Qwen3-1.7B")
    }

    /// Every Linear and the head int4, against transformers on the exactly
    /// dequantised weights. Measured max abs error 5.5e-5 (2026-12-25, M1 Pro).
    @Test(.enabled(if: int4Enabled, "set METALCHICKEN_SLOW_TESTS=1; needs the int4 conversion + its reference"))
    func int4LogitsAndGreedyMatchReference() throws {
        try Self.check(directory: Self.int4Directory, reference: Self.int4ReferenceURL, atol: 5e-4,
                       name: "Qwen3-1.7B int4")
    }

    /// TinyLlama-1.1B-Chat (BF16, revision fe8a4ea1, `metalchicken get`):
    /// a Llama 2 byte-fallback tokenizer read as transformers'
    /// LlamaTokenizer reads it. Reference: dense_reference.py into
    /// Models/tinyllama-1.1b-chat/reference.
    static let tinyLlamaID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0@fe8a4ea1ffedaf415f4da2f062534de366a451e6"
    static var tinyLlamaDirectory: URL? {
        TestPaths.checkpoint(tinyLlamaID)
    }
    static var tinyLlamaReferenceURL: URL {
        TestPaths.models.appendingPathComponent("tinyllama-1.1b-chat/reference/reference.json")
    }
    static var tinyLlamaEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && tinyLlamaDirectory != nil
            && FileManager.default.fileExists(atPath: tinyLlamaReferenceURL.path)
    }

    @Test(.enabled(if: tinyLlamaEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs TinyLlama (metalchicken get) + dense_reference.py"))
    func tinyLlamaMatchesReference() throws {
        try Self.check(directory: Self.tinyLlamaDirectory!, reference: Self.tinyLlamaReferenceURL, atol: 5e-4,
                       name: "TinyLlama-1.1B")
        let ref = try Self.reference(Self.tinyLlamaReferenceURL)
        let tok = try loadTokenizer(directory: Self.tinyLlamaDirectory!)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
    }

    /// Gemma 3 1B (an ungated copy: `hf download unsloth/gemma-3-1b-it --revision
    /// 5b11413a10db4e486ef16a20101fd028f8f2499c --exclude "*.py"`; reference
    /// `dense_reference.py MODEL_DIR Models/gemma-3-1b-it/reference --bos --long`):
    /// sandwich (1 + w) norms, GELU-tanh, per-layer rope, and a 776-token
    /// prompt past its 512-token sliding window.
    static let gemmaID = "unsloth/gemma-3-1b-it@5b11413a10db4e486ef16a20101fd028f8f2499c"
    static var gemmaDirectory: URL? {
        TestPaths.checkpoint(gemmaID)
    }
    static var gemmaReferenceURL: URL { TestPaths.models.appendingPathComponent("gemma-3-1b-it/reference/reference.json") }
    static var gemmaEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && gemmaDirectory != nil
            && FileManager.default.fileExists(atPath: gemmaReferenceURL.path)
    }

    @Test(.enabled(if: gemmaEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs Gemma 3 1B (metalchicken get) + dense_reference.py"))
    func gemma3MatchesReference() throws {
        try Self.check(directory: Self.gemmaDirectory!, reference: Self.gemmaReferenceURL, atol: 5e-4, name: "Gemma-3-1B")
        let ref = try Self.reference(Self.gemmaReferenceURL)
        let tok = try loadTokenizer(directory: Self.gemmaDirectory!)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: Self.gemmaDirectory!, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Gemma-3-1B long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// Qwen3-30B-A3B (Qwen3-MoE: 128 experts top-8), converted with int4
    /// routed experts by `tools/fetch_models.sh qwen3-30b` into
    /// Models/qwen3-30b-a3b/int4; reference `dense_reference.py --layerwise
    /// Models/qwen3-30b-a3b/int4 Models/qwen3-30b-a3b/reference --long`
    /// (transformers, one layer in memory at a time, experts dequantised
    /// exactly). The long prompt runs the batched (prefill) expert kernels.
    static var qwen3MoEDirectory: URL { TestPaths.models.appendingPathComponent("qwen3-30b-a3b/int4") }
    static var qwen3MoEReferenceURL: URL { TestPaths.models.appendingPathComponent("qwen3-30b-a3b/reference/reference.json") }
    static var qwen3MoEEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
            && FileManager.default.fileExists(atPath: qwen3MoEDirectory.appendingPathComponent("config.json").path)
            && FileManager.default.fileExists(atPath: qwen3MoEReferenceURL.path)
    }

    @Test(.enabled(if: qwen3MoEEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen3-30b + dense_reference.py --layerwise"))
    func qwen3MoEMatchesReference() throws {
        try Self.check(directory: Self.qwen3MoEDirectory, reference: Self.qwen3MoEReferenceURL, atol: 5e-4,
                       name: "Qwen3-30B-A3B")
        let ref = try Self.reference(Self.qwen3MoEReferenceURL)
        let tok = try loadTokenizer(directory: Self.qwen3MoEDirectory)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: Self.qwen3MoEDirectory, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Qwen3-30B-A3B long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// ibm-granite/granite-4.0-h-1b (revision d18cca4c, Apache-2.0; hub
    /// cache: `hf download ibm-granite/granite-4.0-h-1b --revision
    /// d18cca4c121edb87d022116d281ce212c9136f57` of the json / jinja files and
    /// model.safetensors; reference `dense_reference.py MODEL_DIR
    /// Models/granite-4.0-h-1b/reference --long`): 36 Mamba2 + 4 NoPE
    /// attention layers, fused shared MLP, Granite multipliers, tied head.
    static let graniteID = "ibm-granite/granite-4.0-h-1b@d18cca4c121edb87d022116d281ce212c9136f57"
    static var graniteDirectory: URL? {
        TestPaths.checkpoint(graniteID)
    }
    static var graniteReferenceURL: URL { TestPaths.models.appendingPathComponent("granite-4.0-h-1b/reference/reference.json") }
    static var graniteEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && graniteDirectory != nil
            && FileManager.default.fileExists(atPath: graniteReferenceURL.path)
    }

    @Test(.enabled(if: graniteEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs Granite 4.0-H-1B (metalchicken get) + dense_reference.py"))
    func graniteHybridMatchesReference() throws {
        try Self.check(directory: Self.graniteDirectory!, reference: Self.graniteReferenceURL, atol: 5e-4,
                       name: "Granite-4.0-H-1B")
        let ref = try Self.reference(Self.graniteReferenceURL)
        let tok = try loadTokenizer(directory: Self.graniteDirectory!)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: Self.graniteDirectory!, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Granite-4.0-H-1B long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// nvidia/Nemotron-H-4B-Instruct-128K (revision f3c0b6c3, NVIDIA Open Model
    /// License; 2 BF16 shards 8.98 GB, SHA-256 checked; reference
    /// `dense_reference.py MODEL_DIR Models/nemotron-h-4b/reference --long`):
    /// 52 single-block layers (24 Mamba2, 4 NoPE attention, 24 relu2 MLPs).
    static let nemotronHID = "nvidia/Nemotron-H-4B-Instruct-128K@f3c0b6c3b7fcb39e132b6007386e33a586d6e6cb"
    static var nemotronHDirectory: URL? {
        TestPaths.checkpoint(nemotronHID)
    }
    static var nemotronHReferenceURL: URL { TestPaths.models.appendingPathComponent("nemotron-h-4b/reference/reference.json") }
    static var nemotronHEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && nemotronHDirectory != nil
            && FileManager.default.fileExists(atPath: nemotronHReferenceURL.path)
    }

    @Test(.enabled(if: nemotronHEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs Nemotron-H-4B-Instruct (metalchicken get) + dense_reference.py"))
    func nemotronHMatchesReference() throws {
        let dir = try #require(Self.nemotronHDirectory)
        try Self.check(directory: dir, reference: Self.nemotronHReferenceURL, atol: 5e-4, name: "Nemotron-H-4B")
        let ref = try Self.reference(Self.nemotronHReferenceURL)
        let tok = try loadTokenizer(directory: dir)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Nemotron-H-4B long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// tiiuae/Falcon-H1-0.5B-Instruct (revision 8f2587ca, Falcon LLM license;
    /// BF16 1.04 GB, model.safetensors SHA-256 checked; reference
    /// `dense_reference.py MODEL_DIR Models/falcon-h1-0.5b/reference --long`):
    /// 36 layers of Mamba2 + attention side by side, every multiplier, gate
    /// without the Mamba norm, Punctuation + digit pre-tokenizer steps.
    static let falconH1ID = "tiiuae/Falcon-H1-0.5B-Instruct@8f2587ca06bff78d8fa1adfccbe8c24d5f86b368"
    static var falconH1Directory: URL? {
        TestPaths.checkpoint(falconH1ID)
    }
    static var falconH1ReferenceURL: URL { TestPaths.models.appendingPathComponent("falcon-h1-0.5b/reference/reference.json") }
    static var falconH1Enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && falconH1Directory != nil
            && FileManager.default.fileExists(atPath: falconH1ReferenceURL.path)
    }

    @Test(.enabled(if: falconH1Enabled, "set METALCHICKEN_SLOW_TESTS=1; needs Falcon-H1-0.5B-Instruct (metalchicken get) + dense_reference.py"))
    func falconH1MatchesReference() throws {
        let dir = try #require(Self.falconH1Directory)
        try Self.check(directory: dir, reference: Self.falconH1ReferenceURL, atol: 5e-4, name: "Falcon-H1-0.5B")
        let ref = try Self.reference(Self.falconH1ReferenceURL)
        let tok = try loadTokenizer(directory: dir)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Falcon-H1-0.5B long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// ibm-granite/granite-4.0-h-tiny (revision 791e0d3d, Apache-2.0; hub
    /// cache, BF16 13.9 GB, the 3 shards SHA-256 checked): 64 experts top-6
    /// stored fused (read as per-expert views) beside a shared MLP. References
    /// `dense_reference.py --layerwise MODEL_DIR Models/granite-4.0-h-tiny/reference
    /// --long`; int4 (`quantize_int4.py MODEL_DIR Models/granite-4.0-h-tiny/int4`,
    /// experts split and quantised) likewise into reference-int4.
    static let graniteTinyID = "ibm-granite/granite-4.0-h-tiny@791e0d3d28c86e106c9b6e0b4cecdee0375b6124"
    static var graniteTinyDirectory: URL? {
        TestPaths.checkpoint(graniteTinyID)
    }
    static var graniteTinyInt4: URL { TestPaths.models.appendingPathComponent("granite-4.0-h-tiny/int4") }
    static func graniteTinyReference(_ kind: String) -> URL {
        TestPaths.models.appendingPathComponent("granite-4.0-h-tiny/\(kind)/reference.json")
    }
    static var graniteTinyEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && graniteTinyDirectory != nil
            && FileManager.default.fileExists(atPath: graniteTinyReference("reference").path)
            && FileManager.default.fileExists(atPath: graniteTinyReference("reference-int4").path)
    }

    @Test(.enabled(if: graniteTinyEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs Granite 4.0-H-Tiny + its references"),
          arguments: ["reference", "reference-int4"])
    func graniteTinyMatchesReference(_ kind: String) throws {
        let dir = kind == "reference" ? Self.graniteTinyDirectory! : Self.graniteTinyInt4
        let url = Self.graniteTinyReference(kind)
        try Self.check(directory: dir, reference: url, atol: 5e-4, name: "Granite-4.0-H-Tiny \(kind)")
        let ref = try Self.reference(url)
        let tok = try loadTokenizer(directory: dir)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Granite-4.0-H-Tiny \(kind) long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// ibm-ai-platform/Bamba-9B-v2 (revision b42852dc, Apache-2.0;
    /// one 19.6 GB F16 file, SHA-256 checked), copied as BF16 by
    /// `quantize_int4.py --bf16 MODEL_DIR Models/bamba-9b-v2/bf16` (the engine
    /// does not read F16); reference `dense_reference.py --layerwise
    /// Models/bamba-9b-v2/bf16 Models/bamba-9b-v2/reference --bos --long`.
    static var bambaDirectory: URL { TestPaths.models.appendingPathComponent("bamba-9b-v2/bf16") }
    static var bambaReferenceURL: URL { TestPaths.models.appendingPathComponent("bamba-9b-v2/reference/reference.json") }
    static var bambaEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
            && FileManager.default.fileExists(atPath: bambaDirectory.appendingPathComponent("config.json").path)
            && FileManager.default.fileExists(atPath: bambaReferenceURL.path)
    }

    @Test(.enabled(if: bambaEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs Bamba-9B-v2 converted + its reference"))
    func bambaMatchesReference() throws {
        try Self.check(directory: Self.bambaDirectory, reference: Self.bambaReferenceURL, atol: 5e-4, name: "Bamba-9B-v2")
        let ref = try Self.reference(Self.bambaReferenceURL)
        let tok = try loadTokenizer(directory: Self.bambaDirectory)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: Self.bambaDirectory, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Bamba-9B-v2 long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// openai/gpt-oss-20b (revision 6cee5e81; 24 layers alternating
    /// window-128 / full attention with sinks, YaRN, 32 experts top-4 in
    /// MXFP4), converted by `quantize_int4.py` (codes kept, scales as BF16)
    /// into Models/gpt-oss-20b/mxfp4; reference `dense_reference.py
    /// --layerwise Models/gpt-oss-20b/mxfp4 Models/gpt-oss-20b/reference
    /// --long` (transformers, experts decoded exactly: equal to its own
    /// MXFP4 decoder on the source). The long prompt passes the window.
    static var gptOssDirectory: URL { TestPaths.models.appendingPathComponent("gpt-oss-20b/mxfp4") }
    static var gptOssReferenceURL: URL { TestPaths.models.appendingPathComponent("gpt-oss-20b/reference/reference.json") }
    static var gptOssEnabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
            && FileManager.default.fileExists(atPath: gptOssDirectory.appendingPathComponent("config.json").path)
            && FileManager.default.fileExists(atPath: gptOssReferenceURL.path)
    }

    @Test(.enabled(if: gptOssEnabled, "set METALCHICKEN_SLOW_TESTS=1; needs gpt-oss-20b converted + dense_reference.py --layerwise"))
    func gptOssMatchesReference() throws {
        try Self.check(directory: Self.gptOssDirectory, reference: Self.gptOssReferenceURL, atol: 5e-4,
                       name: "gpt-oss-20b")
        let ref = try Self.reference(Self.gptOssReferenceURL)
        let tok = try loadTokenizer(directory: Self.gptOssDirectory)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: Self.gptOssDirectory, context: MetalContext.accurate())
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "gpt-oss-20b long-prompt logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    /// tokenizer.json with its NFC normalizer, as transformers' tokenizer.
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs Qwen3-1.7B (metalchicken get) + dense_reference.py"))
    func tokenizerMatchesReference() throws {
        let ref = try Self.reference()
        let tok = try loadTokenizer(directory: Self.directory!)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
    }
}

/// Hub-cache checkpoints of the smaller families, each against its
/// `dense_reference.py MODEL_DIR Models/<dir>/reference --long` output
/// (opt-in, METALCHICKEN_SLOW_TESTS=1; a missing model or reference skips
/// its case; serialized: the models together exceed memory): last-token
/// logits (short and long prompts), 16 greedy tokens,
/// tokenizer cases.
@Suite(.serialized) struct HubFamilyTests {
    struct Case: CustomStringConvertible, Sendable {
        let id: String          // org/name@revision
        let referenceDir: String
        /// A converted copy under Models/ (fetch_models.sh) instead of the published floats.
        var local: String? = nil
        /// Long-prompt logit tolerance (most models: 1e-3).
        var longAtol: Float = 1e-3
        /// Passes of a looped model; nil: the instance's.
        var loops: Int? = nil
        var description: String { id.components(separatedBy: "@")[0] + (loops.map { " (\($0) loops)" } ?? "") }
    }

    /// METALCHICKEN_HUB_CASES: only the cases whose id contains one of its
    /// comma-separated parts, ignoring case (`filterMatchesCases` fails for
    /// a part that matches none: no cases at all would count as a pass);
    /// each must have its model and reference here, else it fails.
    static let cases: [Case] = only.map { o in all.filter { c in parts(o).contains { matches(c, $0) } } } ?? all
    static var only: String? { ProcessInfo.processInfo.environment["METALCHICKEN_HUB_CASES"] }
    static func parts(_ filter: String) -> [String] {
        filter.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }
    static func matches(_ c: Case, _ part: String) -> Bool { c.id.range(of: part, options: .caseInsensitive) != nil }

    @Test(.enabled(if: enabled && only != nil, "METALCHICKEN_HUB_CASES not set"))
    func filterMatchesCases() {
        let parts = Self.parts(Self.only ?? "")
        #expect(!parts.isEmpty, "METALCHICKEN_HUB_CASES names no case")
        for p in parts {
            #expect(Self.all.contains { Self.matches($0, p) }, "METALCHICKEN_HUB_CASES: no case matches '\(p)'")
        }
    }

    static let all: [Case] = [
        // Apache-2.0; 16 layers, post norms, whole-projection q/k norms.
        Case(id: "allenai/OLMo-2-0425-1B-Instruct@48d788eca847d4d7548f375ad03d3c9312f6139e", referenceDir: "olmo2-1b"),
        // MIT; fused qkv_proj / gate_up_proj, sliding window 2047 (the long
        // prompt is inside it: synthetic-phi3 covers the window).
        Case(id: "microsoft/Phi-3-mini-4k-instruct@f39ac1d28e925b323eae81227eaba4464caced4e", referenceDir: "phi3-mini-4k"),
        // MIT; longrope (short factors to position 4096, long from it; the
        // cross case decodes across it). Phi-4-mini adds rope on 3/4 of each
        // head, a tied head and a GPT-4o-style byte-level tokenizer.
        Case(id: "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77", referenceDir: "phi3.5-mini"),
        Case(id: "microsoft/Phi-4-mini-instruct@cfbefacb99257ffa30c83adab238a50856ac3083", referenceDir: "phi4-mini"),
        // BigCode OpenRAIL-M; F32 weights, LayerNorms with biases, ungated
        // GELU MLP with biases, Digits + ByteLevel pre-tokenizer.
        Case(id: "bigcode/starcoder2-3b@733247c55e3f73af49ce8e9c7949bf14af205928", referenceDir: "starcoder2-3b"),
        // MIT; 40 layers, sandwich norms, interleaved rope on half of each
        // head, q / k / v biases, fused gate / up (reference layer-wise).
        Case(id: "zai-org/GLM-4-9B-0414@645b8482494e31b6b752272bf7f7f273ef0f3caf", referenceDir: "glm-4-9b-0414"),
        // DeepSeek License; MLA without q LoRA, YaRN, softmax router (greedy),
        // int4 routed experts (fetch_models.sh deepseek-v2-lite; reference
        // layer-wise on the int4 copy, BOS-led prompts).
        Case(id: "deepseek-ai/DeepSeek-V2-Lite-Chat@85864749cd611b4353ce1decdb286193298f64c7",
             referenceDir: "deepseek-v2-lite-chat", local: "deepseek-v2-lite-chat/int4"),
        // CC-BY-NC-4.0 (gated: accept on Hugging Face); Cohere parallel blocks,
        // F16 source converted shard by shard with --linears --head --bf16
        // (head tied: the BF16 embedding); reference layer-wise on that copy.
        Case(id: "CohereLabs/aya-expanse-8b@5062468bf9bc0c6035fd64e06274333ec127d980",
             referenceDir: "aya-expanse-8b", local: "aya-expanse-8b/int4"),
        // NVIDIA Open Model License; Nemotron 3 Nano: Mamba2 / attention / MoE
        // blocks, 128 ungated relu2 experts top 6 (int4, fetch_models.sh
        // nemotron3-nano), V3 router, relu2 shared expert; reference layer-wise.
        // Long prompt 2e-3: its last logits move in steps of ~5e-4 under any
        // perturbation (transformers fp32 with 1e-7 relative noise per layer:
        // 5.2e-4; fp32 vs float64: 5.3e-4; otherwise ~5e-5): near-tie top-6
        // choices (10 with margins < 1e-5). Measured 1.3e-3.
        Case(id: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c3174f68ad409e1c2aa60daeb46e32d1c606",
             referenceDir: "nemotron-3-nano-30b-a3b", local: "nemotron-3-nano-30b-a3b/int4", longAtol: 2e-3),
        // Apache-2.0; Qwen3.5 (recipe only: Qwen4's DeltaNet and gated
        // attention on one stream, SiLU-gated DeltaNet output, dense SwiGLU,
        // tied head; A_log F32 beside a BF16 dt_bias).
        Case(id: "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17", referenceDir: "qwen3.5-0.8b"),
        // SmolLM3 (recipe drafted by `metalchicken import`): Llama with rope off on
        // every fourth layer, tied head.
        Case(id: "HuggingFaceTB/SmolLM3-3B@fcdab600285a1a9288ed2b08a38e2499bb9cca79", referenceDir: "smollm3-3b"),
        // Granite 4.1 dense (drafted): Llama with embedding, residual,
        // attention and logit multipliers.
        Case(id: "ibm-granite/granite-4.1-3b@c0650403e44e78ec0262dab1c90914c65b196c4e", referenceDir: "granite-4.1-3b"),
        // Apache-2.0; Muse Glimmer 1.5 (text of an image-text model): weightless
        // embedding and q / k norms, gate_proj output gate, NoPE full layers,
        // softcapped logits. 59.6 GB BF16, so int4 linears and head (`metalchicken get
        // muse-glimmer-1.5-30b --format int4`); reference layer-wise on that copy.
        Case(id: "meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
             referenceDir: "muse-glimmer-1.5-30b", local: "muse-glimmer-1.5-30b/int4"),
        // OpenMDW 1.1; Dory2: Gated DeltaProduct, NoPE attention and relu2 MLP
        // layers, 24 of 52 run in a loop; reference tools/reference/
        // dory2_reference.py [--loops 4] --long (checked against NVIDIA's
        // llama.cpp branch). At the instance's 2 loops and the config's 4.
        Case(id: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@9707c00c3ead134b9aa301a8ee568b03607e25a3",
             referenceDir: "nemotron-labs-dory2.0-4b"),
        Case(id: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@9707c00c3ead134b9aa301a8ee568b03607e25a3",
             referenceDir: "nemotron-labs-dory2.0-4b/loops4", loops: 4),
        // Its int4 linears (fitted scales, BF16 head), the reference on the decoded weights.
        Case(id: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@9707c00c3ead134b9aa301a8ee568b03607e25a3",
             referenceDir: "nemotron-labs-dory2.0-4b/int4-loops2", local: "nemotron-labs-dory2.0-4b/int4"),
        Case(id: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@9707c00c3ead134b9aa301a8ee568b03607e25a3",
             referenceDir: "nemotron-labs-dory2.0-4b/int4-loops4", local: "nemotron-labs-dory2.0-4b/int4", loops: 4),
    ]

    static func directory(_ c: Case) -> URL? {
        if let l = c.local {
            let u = TestPaths.models.appendingPathComponent(l)
            return FileManager.default.fileExists(atPath: u.appendingPathComponent("config.json").path) ? u : nil
        }
        return TestPaths.checkpoint(c.id)
    }
    static func referenceURL(_ c: Case) -> URL {
        TestPaths.models.appendingPathComponent("\(c.referenceDir)/reference/reference.json")
    }
    static var enabled: Bool { ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" }

    /// tools/reference/template_cases.py's renders (reference/template.json,
    /// when there is one): ours give the same text at the same time, and
    /// refuse what transformers refuses.
    static func checkTemplate(_ c: Case, directory dir: URL) throws {
        let url = TestPaths.models.appendingPathComponent("\(c.referenceDir)/reference/template.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        // Order kept (tool schemas render in their key order, as transformers).
        let doc = try #require(try JSONObject.parse(Data(contentsOf: url)) as? JSONObject)
        let now = Date(timeIntervalSince1970: try #require(doc["now"] as? Double))
        let template = try #require(try ChatTemplate.load(directory: dir))
        var rendered = 0
        for case let k as JSONObject in try #require(doc["cases"] as? [Any]) {
            let name = k["name"] as? String ?? "?"
            let messages = try #require(k["messages"] as? [Any])
            let tools = k["tools"] as? [Any], options = Dictionary((k["options"] as? JSONObject)?.pairs ?? [], uniquingKeysWith: { $1 })
            let add = k["addGenerationPrompt"] as? Bool ?? true
            func render() throws -> String {
                try template.render(messages: messages, tools: tools, addGenerationPrompt: add, options: options, now: now)
                    .map(\.text).joined()
            }
            if let want = k["text"] as? String {
                let got = try render()
                #expect(got == want, "\(c) template case \(name):\n\(got)\n--- want ---\n\(want)")
                rendered += 1
            } else {
                #expect(throws: (any Error).self, "\(c) template case \(name) should be refused") { try render() }
            }
        }
        print("TEMPLATE \(c): \(rendered) cases rendered as transformers")
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1"), arguments: cases)
    func matchesReference(_ c: Case) throws {
        let dir = Self.directory(c), hasReference = FileManager.default.fileExists(atPath: Self.referenceURL(c).path)
        guard let dir, hasReference else {
            // Skipped in a run over every case; a case asked for by name must run.
            if Self.only != nil {
                Issue.record("\(c) was not checked: no \([dir == nil ? "copy of the model" : nil, hasReference ? nil : "reference (\(Self.referenceURL(c).path))"].compactMap { $0 }.joined(separator: " and no "))")
            }
            return
        }
        try DenseModelTests.check(directory: dir, reference: Self.referenceURL(c), atol: 5e-4, name: c.description, loops: c.loops)
        let ref = try DenseModelTests.reference(Self.referenceURL(c))
        let tok = try loadTokenizer(directory: dir)
        for t in ref.tokenizer_cases {
            #expect(try tok.encode(t.text) == t.ids, "\(c): \(t.text)")
        }
        try Self.checkTemplate(c, directory: dir)
        let ids = try #require(ref.long_prompt_ids), expected = try #require(ref.long_last_logits)
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate(), loops: c.loops)
        let logits = try model.makeSession(maxContext: 1024).forward(ids)
        let cmp = Comparison(logits, expected, atol: c.longAtol, rtol: 0)
        #expect(cmp.passed, "\(c) long-prompt logits: \(cmp)")
        print("LOGITS \(c) long (\(ids.count) tokens): \(cmp)")
        #expect(argmax(logits) == argmax(expected))
        // dense_reference.py --cross: decoding one token at a time across
        // position N (longrope's switch), as transformers' generate.
        if let prompt = ref.cross_prompt_ids, let gen = ref.cross_generated, let last = ref.cross_last_logits {
            let s = try model.makeSession(maxContext: prompt.count + gen.count + 8)
            var step = try s.forward(prompt)
            var got: [Int] = []
            for i in 0..<gen.count {
                got.append(argmax(step))
                if i == gen.count - 1 {
                    let cmp = Comparison(step, last, atol: 1e-3, rtol: 0)
                    #expect(cmp.passed, "\(c) logits past the switch: \(cmp)")
                } else {
                    step = try s.forward([gen[i]])
                }
            }
            #expect(got == gen, "\(c) tokens across the switch")
        }
    }
}
