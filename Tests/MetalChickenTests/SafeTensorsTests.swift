import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Writes a safetensors file from (name, dtype, shape, raw bytes) entries.
func writeSafetensors(_ url: URL, _ entries: [(String, String, [Int], [UInt8])],
                      headerOverride: ((inout [String: Any]) -> Void)? = nil) throws {
    var header: [String: Any] = ["__metadata__": ["format": "test"]]
    var data: [UInt8] = []
    for (name, dtype, shape, bytes) in entries {
        header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes.count]]
        data += bytes
    }
    headerOverride?(&header)
    var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    while json.count % 8 != 0 { json.append(0x20) }
    var out = Data()
    withUnsafeBytes(of: UInt64(json.count).littleEndian) { out.append(contentsOf: $0) }
    out.append(json)
    out.append(contentsOf: data)
    try out.write(to: url)
}

func rawBytes<T>(_ values: [T]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }

func tempDir() throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("metalchicken-tests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

@Suite struct SafeTensorsTests {
    @Test func readsAllFloatDTypes() throws {
        let dir = try tempDir()
        let url = dir.appendingPathComponent("t.safetensors")
        let f32: [Float] = [1, -2.5, 3.25, 0, 1e-3, 65504]
        let f16: [Float16] = [1, -2.5, 3.25, 0.5]
        // BF16 = top 16 bits of the float32 pattern; these values are exact.
        let bf16Values: [Float] = [1, -2.5, 3.25, 256, -0.0078125, 3e38]
        let bf16 = bf16Values.map { UInt16($0.bitPattern >> 16) }
        let i32: [Int32] = [7, -9]
        try writeSafetensors(url, [
            ("a", "F32", [2, 3], rawBytes(f32)),
            ("b", "F16", [4], rawBytes(f16)),
            ("c", "BF16", [3, 2], rawBytes(bf16)),
            ("d", "I32", [2], rawBytes(i32)),
            ("empty", "F32", [0, 4], []),
        ])
        let file = try SafeTensorsFile(url: url)
        #expect(file.metadata["format"] == "test")
        #expect(file.tensors.count == 5)
        #expect(try file.info("a").shape == [2, 3])
        #expect(try file.floats("a") == f32)
        #expect(try file.floats("b") == f16.map(Float.init))
        #expect(try file.floats("c").map { $0.bitPattern >> 16 } == bf16Values.map { $0.bitPattern >> 16 })
        #expect(try file.floats("empty").isEmpty)
        let d = try file.bytes("d")
        #expect(d.loadUnaligned(fromByteOffset: 4, as: Int32.self) == -9)
        #expect(throws: SafeTensorsError.dtypeNotConvertible("d", .i32)) { try file.floats("d") }
        #expect(throws: SafeTensorsError.tensorNotFound("zz")) { try file.info("zz") }
    }

    @Test func rejectsMalformedFiles() throws {
        let dir = try tempDir()
        let small = dir.appendingPathComponent("small.safetensors")
        try Data([1, 2, 3]).write(to: small)
        #expect(throws: SafeTensorsError.fileTooSmall(small.path)) { try SafeTensorsFile(url: small) }

        let huge = dir.appendingPathComponent("huge.safetensors")
        try Data(rawBytes([UInt64(1) << 40]) + [0x7b, 0x7d]).write(to: huge)
        #expect(throws: SafeTensorsError.badHeaderLength(1 << 40)) { try SafeTensorsFile(url: huge) }

        let mismatch = dir.appendingPathComponent("mismatch.safetensors")
        try writeSafetensors(mismatch, [("a", "F32", [3], rawBytes([Float(1), 2]))])
        #expect(throws: SafeTensorsError.sizeMismatch("a", expected: 12, actual: 8)) {
            try SafeTensorsFile(url: mismatch)
        }

        let oob = dir.appendingPathComponent("oob.safetensors")
        try writeSafetensors(oob, [("a", "F32", [2], rawBytes([Float(1), 2]))]) { h in
            h["a"] = ["dtype": "F32", "shape": [2], "data_offsets": [100, 108]]
        }
        #expect(throws: SafeTensorsError.outOfBounds("a")) { try SafeTensorsFile(url: oob) }

        let badType = dir.appendingPathComponent("badtype.safetensors")
        try writeSafetensors(badType, [("a", "F4", [2], [0])])
        #expect(throws: SafeTensorsError.unsupportedDType("a", "F4")) { try SafeTensorsFile(url: badType) }
    }

    @Test func weightStoreFollowsShardIndex() throws {
        let dir = try tempDir()
        try writeSafetensors(dir.appendingPathComponent("model-00001-of-00002.safetensors"),
                             [("x.weight", "F32", [2], rawBytes([Float(1), 2]))])
        try writeSafetensors(dir.appendingPathComponent("model-00002-of-00002.safetensors"),
                             [("y.weight", "F32", [1], rawBytes([Float(3)]))])
        // A stray file not in the index must be ignored.
        try writeSafetensors(dir.appendingPathComponent("stray.safetensors"),
                             [("x.weight", "F32", [1], rawBytes([Float(9)]))])
        let index: [String: Any] = ["metadata": [:], "weight_map": [
            "x.weight": "model-00001-of-00002.safetensors",
            "y.weight": "model-00002-of-00002.safetensors",
        ]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
        let store = try WeightStore(directory: dir)
        #expect(store.files.count == 2)
        #expect(store.tensorNames == ["x.weight", "y.weight"])
        #expect(try store.floats("x.weight") == [1, 2])
        #expect(try store.floats("y.weight") == [3])
    }

    @Test func weightStoreRejectsDuplicatesWithoutIndex() throws {
        let dir = try tempDir()
        for n in ["a", "b"] {
            try writeSafetensors(dir.appendingPathComponent("\(n).safetensors"),
                                 [("w", "F32", [1], rawBytes([Float(1)]))])
        }
        #expect(throws: SafeTensorsError.duplicateTensor("w")) { try WeightStore(directory: dir) }
    }

    @Test func metalBufferAliasesMapping() throws {
        let store = try WeightStore(directory: TestPaths.syntheticModel)
        let name = "model.embed_tokens.weight"
        let file = try store.file(for: name)
        let info = try file.info(name)
        #expect(info.dtype == .bf16)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let buffer = try #require(file.makeBuffer(device: device))
        #expect(buffer.length >= file.fileSize)
        let viaBuffer = UnsafeRawBufferPointer(start: buffer.contents() + info.fileOffset, count: info.byteCount)
        let direct = try file.bytes(name)
        #expect(viaBuffer.baseAddress == direct.baseAddress)
        #expect(try convertToFloat(viaBuffer, dtype: .bf16, name: name) == file.floats(name))
    }

    @Test func syntheticModelHasExpectedTensors() throws {
        let store = try WeightStore(directory: TestPaths.syntheticModel)
        #expect(store.tensorNames.count == 85)
        #expect(try store.info("model.layers.0.self_attn.q_proj.weight").shape == [4 * 24, 64])
        #expect(try store.info("model.layers.1.mlp.experts.7.down_proj.weight").shape == [64, 32])
        #expect(try store.info("model.layers.2.mlp.gate.e_score_correction_bias").shape == [8])
        #expect(try store.info("lm_head.weight").shape == [256, 64])
    }

    @Test(.enabled(if: TestPaths.hasTinyModel, "run tools/fetch_models.sh tiny"))
    func tinyModelLoads() throws {
        let store = try WeightStore(directory: TestPaths.tinyModel)
        #expect(store.tensorNames.count == 118)
        #expect(try store.info("model.embed_tokens.weight").shape == [1024, 216])
        #expect(try store.info("model.layers.0.self_attn.kv_b_proj.weight").shape == [384, 64])
        #expect(try store.info("model.layers.4.mlp.shared_experts.up_proj.weight").shape == [128, 216])
        #expect(!store.contains("lm_head.weight"))  // tied embeddings
    }
}
