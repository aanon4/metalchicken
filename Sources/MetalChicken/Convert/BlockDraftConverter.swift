import Foundation

/// Makes the folder the engine reads out of a published draft model (`BlockDraft`):
/// its matrices int4 with fitted scales (as many right guesses as from BF16 on Qwen4's), the rest
/// BF16; config.json with the settings its instance adds, so that the folder says all there is to know.
public final class BlockDraftConverter {
    /// The tool for tensors: nothing here depends on the main model.
    private let tensors: Converter
    /// Merged over the source's config.json (`ModelInstance.DraftSource.config`).
    private let settings: JSONObject?

    /// metalchicken.json's "int4" of a draft.
    static let scope = "draft+fitted"

    /// `source`: the settings of the instance it is the draft of.
    public convenience init(source: DraftSource?) throws { try self.init(settings: source?.config) }

    init(settings: JSONObject? = nil) throws {
        tensors = try Converter(config: Data("{}".utf8), options: ConversionOptions(experts: false, fitted: true))
        self.settings = settings
    }

    /// Whether a folder holds a published draft, by its config.json.
    public static func isDraft(config: Data) -> Bool {
        let top = (try? JSONSerialization.jsonObject(with: config)) as? [String: Any]
        return top?["dflash_config"] is [String: Any]
    }

    func convert(file: URL, into dst: URL) throws {
        try FileManager.default.createDirectory(at: dst, withIntermediateDirectories: true)
        let src = try SafeTensorsFile(url: file)
        var stats = Converter.Stats(), out: [SafeTensorsWriter.Tensor] = []
        for name in src.tensors.keys.sorted() {
            let (info, bytes) = try tensors.view(src, name)
            if name.hasSuffix(".weight"), info.shape.count == 2, info.shape[1] % Quantize.group == 0 {
                out += tensors.int4(String(name.dropLast("weight".count)), try tensors.float2D(info, bytes), &stats)
            } else {
                out.append(tensors.copy(name, info, bytes))
            }
        }
        _ = try withExtendedLifetime(src) { try SafeTensorsWriter.write(out, to: dst.appendingPathComponent(file.lastPathComponent)) }
    }

    func finish(source src: URL, into dst: URL, info: ModelCatalog.ConvertedInfo) throws {
        guard var config = try JSONObject.parse(Data(contentsOf: src.appendingPathComponent("config.json"))) as? JSONObject else {
            throw ConversionError.refused("config.json is not an object")
        }
        if let settings { config = Self.merge(config, settings) }
        config = config.setting("quantization_config", tensors.quantizationConfig(hasTable: false))
        try Data((JSONText.pretty(config) + "\n").utf8).write(to: dst.appendingPathComponent("config.json"))
        var meta = info
        (meta.format, meta.int4) = ("int4", Self.scope)
        try meta.write(to: dst)
    }

    /// Every weight file of `src`, then `finish`.
    public func convertAll(source src: URL, into dst: URL, info: ModelCatalog.ConvertedInfo) throws {
        for f in try Converter.sourceFiles(src) { try convert(file: src.appendingPathComponent(f), into: dst) }
        try finish(source: src, into: dst, info: info)
    }

    /// `b` over `a`: objects by key, all else replaced.
    static func merge(_ a: JSONObject, _ b: JSONObject) -> JSONObject {
        b.pairs.reduce(a) { o, p in
            if let x = o[p.0] as? JSONObject, let y = p.1 as? JSONObject { o.setting(p.0, merge(x, y)) } else { o.setting(p.0, p.1) }
        }
    }
}

extension ModelCatalog.ConvertedInfo {
    /// As metalchicken.json in `folder`.
    func write(to folder: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try enc.encode(self).write(to: folder.appendingPathComponent(ModelCatalog.convertedInfoFile))
    }
}
