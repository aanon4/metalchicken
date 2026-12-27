import Foundation
import Testing
@testable import MetalChicken

/// The Swift converter against tools/quantize_int4.py: every converted
/// fixture is the Python tool's output from a committed source, so a
/// Swift conversion of the source must hold the same tensors (names,
/// dtypes, shapes, bytes), file names, index and config.
@Suite struct ConverterTests {
    struct Case: CustomTestStringConvertible, Sendable {
        let source: String, converted: String, options: ConversionOptions
        var chatTemplate: String? = nil
        /// The fixture predates a change of the Python tool that moved no
        /// tensor bits (synthetic-int4: before embed-* files, file names
        /// of an older source; qwen2: one quantization_config ignore entry
        /// fewer): compared by tensor, config without `ignore`.
        var tensorsOnly = false
        var testDescription: String { converted }
    }

    static let cases: [Case] = [
        Case(source: "models/synthetic-mla", converted: "models/synthetic-int4", options: .init(), tensorsOnly: true),
        Case(source: "models/synthetic-nemotron-h-moe", converted: "models/synthetic-nemotron-h-moe-int4", options: .init()),
        Case(source: "models/synthetic-qwen4", converted: "models/synthetic-qwen4-int4", options: .init(), chatTemplate: "qwen4"),
        Case(source: "models/synthetic-qwen4", converted: "models/synthetic-qwen4-linears-int4",
             options: .init(linears: true, head: true), chatTemplate: "qwen4"),
        Case(source: "models/synthetic-qwen2", converted: "models/synthetic-qwen2-int4", options: .init(linears: true, head: true),
             tensorsOnly: true),
        Case(source: "convert/gpt-oss-float", converted: "convert/gpt-oss-float-int4", options: .init()),
        Case(source: "convert/gpt-oss-mxfp4-src", converted: "convert/gpt-oss-mxfp4", options: .init()),
        Case(source: "convert/llama-f16", converted: "convert/llama-f16-bf16", options: .init(experts: false)),
        Case(source: "convert/llama-f16", converted: "convert/llama-f16-int4", options: .init(linears: true, head: true)),
    ] + ["synthetic-llama", "synthetic-mixtral", "synthetic-qwen2-moe", "synthetic-granite-moe", "synthetic-qwen3_5"].map {
        Case(source: "models/\($0)", converted: "models/\($0)-int4", options: .init(linears: true, head: true))
    }

    static func tempDir() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("convert-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    static func files(_ d: URL) throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: d.path).filter { $0 != ModelCatalog.convertedInfoFile }.sorted()
    }

    /// Every tensor of the two folders (across files), byte for byte.
    static func sameTensors(_ a: URL, _ b: URL) throws {
        func all(_ d: URL) throws -> [String: (SafeTensorsFile, TensorInfo)] {
            var m: [String: (SafeTensorsFile, TensorInfo)] = [:]
            for f in try files(d) where f.hasSuffix(".safetensors") {
                let st = try SafeTensorsFile(url: d.appendingPathComponent(f))
                for (k, t) in st.tensors { m[k] = (st, t) }
            }
            return m
        }
        let x = try all(a), y = try all(b)
        #expect(x.keys.sorted() == y.keys.sorted())
        for (k, (fy, ty)) in y {
            guard let (fx, tx) = x[k] else { continue }
            #expect(tx.dtype == ty.dtype && tx.shape == ty.shape, "\(k)")
            let bx = try fx.bytes(k), by = try fy.bytes(k)
            #expect(bx.count == by.count && memcmp(bx.baseAddress!, by.baseAddress!, by.count) == 0, "\(k): bytes differ")
        }
    }

    static func json(_ url: URL) throws -> NSDictionary {
        try ModelArchitecture.configObject(Data(contentsOf: url)).map { $0 as NSDictionary } ?? [:]
    }

    static func convert(_ c: Case) throws -> URL {
        let src = TestPaths.fixtures.appendingPathComponent(c.source)
        let dst = try tempDir()
        let conv = try Converter(config: Data(contentsOf: src.appendingPathComponent("config.json")), options: c.options)
        try conv.convertAll(source: src, into: dst, info: .init(source: "test/model", revision: nil), chatTemplate: c.chatTemplate)
        return dst
    }

    @Test(arguments: cases)
    func matchesThePythonConverter(_ c: Case) throws {
        let want = TestPaths.fixtures.appendingPathComponent(c.converted)
        let dst = try Self.convert(c)
        defer { try? FileManager.default.removeItem(at: dst) }
        if c.tensorsOnly {
            try Self.sameTensors(dst, want)
            func config(_ d: URL) throws -> NSDictionary {
                let m = try Self.json(d.appendingPathComponent("config.json")).mutableCopy() as! NSMutableDictionary
                let q = (m["quantization_config"] as? NSDictionary)?.mutableCopy() as? NSMutableDictionary
                q?.removeObject(forKey: "ignore")
                m["quantization_config"] = q
                return m
            }
            #expect(try config(dst) == config(want))
        } else {
            // Every file the Python tool wrote, byte for byte.
            #expect(try Self.files(dst) == Self.files(want))
            for f in try Self.files(want) {
                #expect(try Data(contentsOf: dst.appendingPathComponent(f)) == Data(contentsOf: want.appendingPathComponent(f)), "\(f)")
            }
        }
        let info = try JSONDecoder().decode(ModelCatalog.ConvertedInfo.self,
                                            from: Data(contentsOf: dst.appendingPathComponent(ModelCatalog.convertedInfoFile)))
        #expect(info.source == "test/model")
        #expect(info.format == (c.converted.hasSuffix("mxfp4") ? "mxfp4" : c.converted.hasSuffix("bf16") ? "bf16" : "int4"))
        if c.converted.hasPrefix("models/") && !c.tensorsOnly {
            // The converted folder reads as the fixture does.
            #expect(try ModelArchitecture.load(directory: dst) == ModelArchitecture.load(directory: want))
        }
    }

    /// Refusals: options an MXFP4 checkpoint cannot take.
    @Test func mxfp4Refusals() throws {
        let cfg = try Data(contentsOf: TestPaths.fixtures.appendingPathComponent("convert/gpt-oss-mxfp4-src/config.json"))
        #expect(throws: ConversionError.self) { try Converter(config: cfg, options: .init(linears: true)) }
        #expect(throws: ConversionError.self) { try Converter(config: cfg, options: .init(experts: false)) }
    }

    /// The quantisers on hand-made values (quantize_int4.py's selftest).
    @Test func quantiserCases() throws {
        var w = [Float](repeating: 0, count: 64)
        for (i, v) in [-7, -6, 0, 1, 2, 3, 6, 7].enumerated() { w[i] = Float(v) }
        w[8] = 7.5                                        // group max: scale 1; 7.5 rounds to 8, clamps to 7
        let (p, s) = w.withUnsafeBytes { Quantize.int4(MatrixView($0, dtype: .f32, rows: 1, cols: 64)) }
        let words = p.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        let scales = s.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        #expect(Quantize.float(bf16: scales[0]) == 1 && scales[1] == 0)
        #expect(words[0] == [1, 2, 8, 9, 10, 11, 14, 15].enumerated().reduce(0) { $0 | UInt32($1.element) << (4 * UInt32($1.offset)) })
        #expect(words[1] & 0xF == 15)
        #expect(words[4...].allSatisfy { $0 == 0x8888_8888 })   // an all-zero group: q = 0, stored 8
        let rows: [Float] = [0, 1.27, -2.54, 0.005, 0, 0, 0, 0]
        let (q, rs) = rows.withUnsafeBytes { Quantize.int8Rows(MatrixView($0, dtype: .f32, rows: 2, cols: 4)) }
        #expect(Array(q).map { Int8(bitPattern: $0) } == [0, 64, -127, 0, 0, 0, 0, 0])
        let r = rs.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        #expect(abs(r[0] - 0.02) < 1e-7 && r[1] == 0)
        // BF16 rounding: to nearest, ties to even.
        #expect(Quantize.bf16(Float(bitPattern: 0x3F80_8000)) == 0x3F80 && Quantize.bf16(Float(bitPattern: 0x3F81_8000)) == 0x3F82)
    }
}
