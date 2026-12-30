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
        Case(source: "models/synthetic-dory2", converted: "models/synthetic-dory2-int4", options: .init(linears: true, fitted: true)),
    ] + ["synthetic-llama", "synthetic-mixtral", "synthetic-qwen2-moe", "synthetic-granite-moe", "synthetic-qwen3_5",
           "synthetic-muse-glimmer"].map {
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

    /// A converted copy converted further (experts-only int4, then
    /// --linears --head) holds exactly the tensors and config of the direct
    /// conversion; files whose tensors all pass through are the same bytes.
    @Test(arguments: [("synthetic-qwen4", "qwen4"), ("synthetic-mixtral", nil), ("synthetic-qwen2-moe", nil),
                      ("synthetic-granite-moe", nil)] as [(String, String?)])
    func convertedCopiesConvertFurther(_ name: String, _ template: String?) throws {
        let first = try Self.convert(Case(source: "models/\(name)", converted: "", options: .init(), chatTemplate: template))
        let second = try Self.tempDir()
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        let conv = try Converter(config: Data(contentsOf: first.appendingPathComponent("config.json")),
                                 options: .init(linears: true, head: true))
        let stats = try conv.convertAll(source: first, into: second, info: .init(source: "test/model", revision: nil))
        let passing = try Self.files(first).filter { $0.hasPrefix("ngram-") || $0.hasPrefix("embed-") }.count
        #expect(stats.clonedFiles == passing, "\(stats)")
        let want = TestPaths.fixtures.appendingPathComponent(name == "synthetic-qwen4" ? "models/synthetic-qwen4-linears-int4"
                                                             : "models/\(name)-int4")
        try Self.sameTensors(second, want)
        #expect(try Self.json(second.appendingPathComponent("config.json")) == Self.json(want.appendingPathComponent("config.json")))
        for f in try Self.files(first) where f.hasPrefix("ngram-") || f.hasPrefix("embed-") {
            #expect(try Data(contentsOf: first.appendingPathComponent(f)) == Data(contentsOf: second.appendingPathComponent(f)), "\(f)")
        }
        if name == "synthetic-qwen4" {
            #expect(try Self.files(second).filter { $0.hasSuffix(".safetensors") } == Self.files(first).filter { $0.hasSuffix(".safetensors") })
        }
    }

    /// A file whose header another writer laid out (here other metadata)
    /// is rewritten, not cloned: the output is what the writer makes.
    @Test func foreignHeadersAreRewritten() throws {
        let first = try Self.convert(Case(source: "models/synthetic-qwen4", converted: "", options: .init(), chatTemplate: "qwen4"))
        let second = try Self.tempDir()
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        let url = first.appendingPathComponent("ngram-model.safetensors")
        let want = try Data(contentsOf: url)
        let st = try SafeTensorsFile(url: url)
        let tensors = try st.tensors.values.map { t in
            SafeTensorsWriter.Tensor(name: t.name, dtype: t.dtype, shape: t.shape, data: Data(try st.bytes(t.name)))
        }
        try SafeTensorsWriter.write(tensors, to: url, metadata: ["format": "np"])
        #expect(try Data(contentsOf: url) != want)
        let conv = try Converter(config: Data(contentsOf: first.appendingPathComponent("config.json")), options: .init())
        let stats = try conv.convertAll(source: first, into: second, info: .init())
        #expect(try Data(contentsOf: second.appendingPathComponent("ngram-model.safetensors")) == want)
        // Every other file passes through whole (the experts are int4 already).
        #expect(stats.clonedFiles == (try Self.files(first)).filter { $0.hasSuffix(".safetensors") }.count - 1, "\(stats)")
    }

    /// synthetic-qwen4-int4 as conversions before 2026-12-28 left it: the
    /// n-gram scales in tensors of their own (the committed old files).
    static func splitScalesCopy() throws -> URL {
        let fm = FileManager.default, dir = try tempDir()
        for (folder, replace) in [("models/synthetic-qwen4-int4", false), ("convert/qwen4-split-scales", true)] {
            let from = TestPaths.fixtures.appendingPathComponent(folder)
            for f in try fm.contentsOfDirectory(atPath: from.path) {
                let to = dir.appendingPathComponent(f)
                if replace { try fm.removeItem(at: to) }
                try fm.copyItem(at: from.appendingPathComponent(f), to: to)
            }
        }
        try Data("{}".utf8).write(to: dir.appendingPathComponent(ModelCatalog.convertedInfoFile))
        return dir
    }

    /// The engine reads both layouts of the n-gram table to the same bits.
    @Test func splitScalesReadTheSame() throws {
        let old = try Self.splitScalesCopy()
        defer { try? FileManager.default.removeItem(at: old) }
        let ctx = try MetalContext.accurate()
        let a = try MetalChicken.Model(directory: old, context: ctx)
        let b = try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-int4"), context: ctx)
        let x = try #require(a.ngram?.table), y = try #require(b.ngram?.table)
        #expect(x.shards.allSatisfy { $0.scales != nil } && y.shards.allSatisfy { $0.scales == nil })
        #expect(a.arch.quantization == b.arch.quantization && x.totalRows == y.totalRows)
        func row(_ t: NGramTable, _ r: Int) -> [UInt32] {
            var out = [Float](repeating: .nan, count: t.spec.headDim)
            out.withUnsafeMutableBufferPointer { t.copyRow(r, to: $0.baseAddress!) }
            return out.map(\.bitPattern)
        }
        #expect((0..<x.totalRows).allSatisfy { row(x, $0) == row(y, $0) })
        #expect((0..<x.totalRows).contains { row(x, $0).contains { $0 != 0 } })
    }

    /// Converting an older copy moves the scales beside their rows (the
    /// bytes of a new conversion) and clones every other file; rows without
    /// their scales are refused.
    @Test func splitScalesMoveBesideTheirRows() throws {
        let old = try Self.splitScalesCopy(), new = try Self.tempDir()
        defer { for d in [old, new] { try? FileManager.default.removeItem(at: d) } }
        let conv = try Converter(config: Data(contentsOf: old.appendingPathComponent("config.json")), options: .init())
        let stats = try conv.convertAll(source: old, into: new, info: .init(source: "test/model", revision: nil))
        let want = TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-int4")
        #expect(try Self.files(new) == Self.files(want))
        for f in try Self.files(want) {
            #expect(try Data(contentsOf: new.appendingPathComponent(f)) == Data(contentsOf: want.appendingPathComponent(f)), "\(f)")
        }
        #expect(stats.clonedFiles == (try Self.files(want)).filter { $0.hasSuffix(".safetensors") }.count - 1, "\(stats)")

        let url = old.appendingPathComponent("ngram-model.safetensors")
        let st = try SafeTensorsFile(url: url)
        for keepRows in [true, false] {
            let tensors = try st.tensors.values.filter { $0.name.hasSuffix("_scale") != keepRows }.map { t in
                SafeTensorsWriter.Tensor(name: t.name, dtype: t.dtype, shape: t.shape, data: Data(try st.bytes(t.name)))
            }
            let half = old.appendingPathComponent("ngram-half.safetensors")
            try SafeTensorsWriter.write(tensors, to: half)
            #expect(throws: ConversionError.self) { try conv.convert(file: half, into: new) }
        }
    }

    /// What a converted copy cannot become: int4 tensors the options would
    /// not make, a tied head made from an embedding in another file, and
    /// linears beside rewritten MXFP4 experts. An MXFP4 copy converted again
    /// stays itself.
    @Test func convertedCopyRefusals() throws {
        func again(_ dir: URL, _ options: ConversionOptions) throws {
            let out = try Self.tempDir()
            defer { try? FileManager.default.removeItem(at: out) }
            let conv = try Converter(config: Data(contentsOf: dir.appendingPathComponent("config.json")), options: options)
            try conv.convertAll(source: dir, into: out, info: .init())
        }
        let linears = try Self.convert(Case(source: "models/synthetic-qwen3_5", converted: "", options: .init(linears: true, head: true)))
        let tied = try Self.convert(Case(source: "models/synthetic-qwen2", converted: "", options: .init()))
        let fp4 = try Self.convert(Case(source: "convert/gpt-oss-mxfp4-src", converted: "", options: .init()))
        defer { for d in [linears, tied, fp4] { try? FileManager.default.removeItem(at: d) } }
        #expect(throws: ConversionError.self) { try again(linears, .init()) }
        try again(linears, .init(linears: true, head: true))
        #expect(throws: ConversionError.self) { try again(linears, .init(linears: true, head: true, fitted: true)) }
        #expect(throws: ConversionError.self) { try again(tied, .init(head: true)) }
        #expect(throws: ConversionError.self) { try again(fp4, .init(linears: true)) }
        let out = try Self.tempDir()
        defer { try? FileManager.default.removeItem(at: out) }
        let conv = try Converter(config: Data(contentsOf: fp4.appendingPathComponent("config.json")), options: .init())
        #expect(conv.mxfp4)
        try conv.convertAll(source: fp4, into: out, info: .init(source: "test/model", revision: nil))
        try Self.sameTensors(out, TestPaths.fixtures.appendingPathComponent("convert/gpt-oss-mxfp4"))
        #expect(try Self.json(out.appendingPathComponent("config.json")) == Self.json(fp4.appendingPathComponent("config.json")))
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
        // Each row's values, then its scale.
        let q = Array(rows.withUnsafeBytes { Quantize.int8Rows(MatrixView($0, dtype: .f32, rows: 2, cols: 4)) })
        #expect(q.count == 16)
        #expect((q[0..<4] + q[8..<12]).map { Int8(bitPattern: $0) } == [0, 64, -127, 0, 0, 0, 0, 0])
        let r = [4, 12].map { at in q.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: Float.self) } }
        #expect(abs(r[0] - 0.02) < 1e-7 && r[1] == 0)
        // BF16 rounding: to nearest, ties to even.
        #expect(Quantize.bf16(Float(bitPattern: 0x3F80_8000)) == 0x3F80 && Quantize.bf16(Float(bitPattern: 0x3F81_8000)) == 0x3F82)
    }

    /// Fitted scales: against a plain search over the same candidates, never
    /// worse than the largest value's, negative where that side needs 8 steps.
    @Test func fittedScales() throws {
        var rng = SplitMix(seed: 5)
        var w = (0..<(64 * 32)).map { _ in Float(rng.next() % 2001) / 1000 - 1 }
        for i in 0..<32 { w[i] = 0 }                                       // a group of zeros
        for i in 32..<64 { w[i] = i == 40 ? 8 : Float(i % 8) }             // 8 on the positive side only
        func decode(_ fitted: Bool) -> (scales: [Float], errors: [Double]) {
            let (p, s) = w.withUnsafeBytes { Quantize.int4(MatrixView($0, dtype: .f32, rows: 2, cols: 1024), fitted: fitted) }
            let words = p.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
            let scales = s.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map { Quantize.float(bf16: $0) } }
            return (scales, scales.indices.map { g in (0..<32).reduce(0) { sum, j in
                let i = g * 32 + j, q = Int(words[i / 8] >> UInt32(4 * (i % 8)) & 15) - 8
                let e = Double(q) * Double(scales[g]) - Double(w[i])
                return sum + e * e
            } })
        }
        let plain = decode(false), fitted = decode(true)
        #expect(fitted.scales[0] == 0 && fitted.scales[1] == -1 && fitted.errors[1] == 0)
        for g in 1..<64 {
            let v = Array(w[(g * 32)..<(g * 32 + 32)]), m = v.map(abs).max()!
            let least = [1, -1].flatMap { sign in (27...50).map { i -> Double in
                let s = Quantize.float(bf16: Quantize.bf16(Float(sign) * m / (Float(i) / 4)))
                return v.reduce(0) { let e = Double(min(7, max(-8, ($1 / s).rounded(.toNearestOrEven)))) * Double(s) - Double($1); return $0 + e * e }
            } }.min()!
            #expect(abs(fitted.errors[g] - least) <= 1e-12 * max(1, least) && fitted.errors[g] <= plain.errors[g], "group \(g)")
        }
        #expect(fitted.errors.reduce(0, +) < 0.95 * plain.errors.reduce(0, +))
    }

    /// Large pieces go to the file in slices (write(2) refuses more than
    /// 2 GB at once): a 6 MB tensor written 1 MB (and 1 MB + 3 bytes) at a
    /// time gives the same file as written whole.
    @Test func largePiecesAreWrittenInSlices() throws {
        let d = try Self.tempDir()
        defer { try? FileManager.default.removeItem(at: d) }
        var rng = SystemRandomNumberGenerator()
        let big = Data((0..<(6 << 20)).map { _ in UInt8.random(in: 0...255, using: &rng) })
        let small = Data([1, 2, 3, 4, 5, 6, 7, 8])
        let tensors = [SafeTensorsWriter.Tensor(name: "big", dtype: .u8, shape: [6 << 20], data: big),
                       SafeTensorsWriter.Tensor(name: "small", dtype: .u8, shape: [8], data: small)]
        let whole = d.appendingPathComponent("whole.safetensors")
        try SafeTensorsWriter.write(tensors, to: whole)
        for slice in [1 << 20, (1 << 20) + 3] {
            let url = d.appendingPathComponent("sliced-\(slice).safetensors")
            try SafeTensorsWriter.write(tensors, to: url, maxWrite: slice)
            #expect(try Data(contentsOf: url) == Data(contentsOf: whole))
        }
        let st = try SafeTensorsFile(url: whole)
        #expect(Data(try st.bytes("big")) == big)
    }
}
