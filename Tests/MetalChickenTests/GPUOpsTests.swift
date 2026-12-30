import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Each reference GPU op, fed reference inputs, must reproduce the reference
/// outputs captured from transformers (see tools/reference/make_fixtures.py).
@Suite struct GPUOpsTests {
    struct Setup {
        let ctx: MetalContext
        let ops: Ops
        let arch: ModelArchitecture
        let weights: ModelWeights
        let ref: ReferenceFixture
        var tokens: Int { ref.inputIDs.count }
        var hidden: Int { arch.hiddenSize }

        init(_ model: ReferenceHarnessTests.Model, tensorHalves: Int = 2) throws {
            ctx = try MetalContext.accurate(tensorHalves: tensorHalves)
            ops = Ops(context: ctx)
            arch = try ModelArchitecture.load(contentsOf: model.weights.appendingPathComponent("config.json"))
            weights = ModelWeights(store: try WeightStore(directory: model.weights), device: ctx.device)
            ref = try ReferenceFixture(model.name)
        }

        func input(_ name: String) throws -> MTLBuffer { try ctx.floatBuffer(try ref.activation(name).values) }
        func expected(_ name: String) throws -> [Float] { try ref.activation(name).values }
        func w(_ name: String) throws -> GPUTensor { try weights.tensor(name) }

        var mla: MLASpec { guard let m = arch.mla else { fatalError() }; return m }
        /// Weight prefix of layer i's MoE block (Mixtral: block_sparse_moe).
        func moePrefix(_ i: Int) -> String {
            "\(arch.names.layer(arch.names.root(weights.contains), i)).\(arch.names.moeBlock)"
        }

        /// Runs gate/up/down SwiGLU MLP with the given weight prefix.
        func mlp(_ prefix: String, x: MTLBuffer) throws -> [Float] {
            let gateW = try w("\(prefix).gate_proj.weight")
            let inter = gateW.shape[0]
            let gate = try ctx.floatBuffer(count: tokens * inter)
            let up = try ctx.floatBuffer(count: tokens * inter)
            let act = try ctx.floatBuffer(count: tokens * inter)
            let out = try ctx.floatBuffer(count: tokens * hidden)
            try ctx.run { enc in
                try ops.linear(enc, x: BufferSlice(x), weight: gateW, out: BufferSlice(gate), rows: tokens)
                try ops.linear(enc, x: BufferSlice(x), weight: try w("\(prefix).up_proj.weight"),
                               out: BufferSlice(up), rows: tokens)
                try ops.swiglu(enc, gate: BufferSlice(gate), up: BufferSlice(up), out: BufferSlice(act),
                               count: tokens * inter)
                try ops.linear(enc, x: BufferSlice(act), weight: try w("\(prefix).down_proj.weight"),
                               out: BufferSlice(out), rows: tokens)
            }
            return out.floats(count: tokens * hidden)
        }
    }

    static let models = ReferenceHarnessTests.models
    /// The MLA models plus the general path's MoE fixtures (MoE kernel tests).
    static let moeModels = models + ["synthetic-mixtral", "synthetic-qwen3-moe", "synthetic-qwen2-moe",
                                     "synthetic-qwen2-moe-int4", "synthetic-gpt-oss", "synthetic-gpt-oss-mxfp4",
                                     "synthetic-granite-moe", "synthetic-granite-moe-int4",
                                     "synthetic-nemotron-h-moe", "synthetic-nemotron-h-latent",
                                     "synthetic-nemotron-h-moe-int4", "synthetic-qwen3_5-moe"].map {
        ReferenceHarnessTests.Model(name: $0, weights: TestPaths.fixtures.appendingPathComponent("models/\($0)"),
                                    available: true)
    }

    @Test(arguments: models)
    func embedding(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        let ids = try s.ctx.int32Buffer(s.ref.inputIDs.map(Int32.init))
        let out = try s.ctx.floatBuffer(count: s.tokens * s.hidden)
        try s.ctx.run { enc in
            try s.ops.embedding(enc, table: try s.w("model.embed_tokens.weight"), ids: BufferSlice(ids),
                                out: BufferSlice(out), tokens: s.tokens)
        }
        expectClose(out.floats(count: s.tokens * s.hidden), try s.expected("embed"), atol: 0, rtol: 0, "embed")
    }

    @Test(arguments: models)
    func normsAndResidualAdds(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        let n = s.tokens * s.hidden
        for i in 0..<s.arch.numLayers {
            let p = "layers.\(i)"
            let x = try s.input("\(p).input"), attn = try s.input("\(p).attn_out"), ffn = try s.input("\(p).ffn_out")
            let n1 = try s.ctx.floatBuffer(count: n), mid = try s.ctx.floatBuffer(count: n)
            let n2 = try s.ctx.floatBuffer(count: n), out = try s.ctx.floatBuffer(count: n)
            try s.ctx.run { enc in
                try s.ops.rmsNorm(enc, x: BufferSlice(x), weight: try s.w("model.\(p).input_layernorm.weight"),
                                  out: BufferSlice(n1), rows: s.tokens, eps: s.arch.rmsNormEps)
                try s.ops.add(enc, BufferSlice(x), BufferSlice(attn), out: BufferSlice(mid), count: n)
                try s.ops.rmsNorm(enc, x: BufferSlice(mid),
                                  weight: try s.w("model.\(p).post_attention_layernorm.weight"),
                                  out: BufferSlice(n2), rows: s.tokens, eps: s.arch.rmsNormEps)
                try s.ops.add(enc, BufferSlice(mid), BufferSlice(ffn), out: BufferSlice(out), count: n)
            }
            expectClose(n1.floats(count: n), try s.expected("\(p).attn_norm"), atol: 1e-5, rtol: 1e-5, "\(p) attn_norm")
            expectClose(n2.floats(count: n), try s.expected("\(p).ffn_norm"), atol: 1e-5, rtol: 1e-5, "\(p) ffn_norm")
            expectClose(out.floats(count: n), try s.expected("\(p).output"), atol: 1e-5, rtol: 1e-5, "\(p) output")
        }
    }

    /// The first MLA projections, plus kv_a_layernorm applied to the latent
    /// part of a strided row (exercises the norm's stride parameters).
    @Test(arguments: models)
    func mlaProjections(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        let m = s.mla, t = s.tokens
        for i in 0..<s.arch.numLayers {
            let p = "layers.\(i)", wp = "model.layers.\(i).self_attn"
            let x = try s.input("\(p).attn_norm")
            let kvA = try s.ctx.floatBuffer(count: t * m.kvCacheEntryWidth)
            let kvNorm = try s.ctx.floatBuffer(count: t * m.kvLoraRank)
            let kvB = try s.ctx.floatBuffer(count: t * m.numHeads * (m.qkNopeHeadDim + m.vHeadDim))
            let qOut = try s.ctx.floatBuffer(count: t * m.numHeads * m.qkHeadDim)
            let qA = try s.ctx.floatBuffer(count: t * (m.qLoraRank ?? 1))
            let qANorm = try s.ctx.floatBuffer(count: t * (m.qLoraRank ?? 1))
            try s.ctx.run { enc in
                try s.ops.linear(enc, x: BufferSlice(x), weight: try s.w("\(wp).kv_a_proj_with_mqa.weight"),
                                 out: BufferSlice(kvA), rows: t)
                try s.ops.rmsNorm(enc, x: BufferSlice(kvA), weight: try s.w("\(wp).kv_a_layernorm.weight"),
                                  out: BufferSlice(kvNorm), rows: t, eps: s.arch.rmsNormEps,
                                  inStride: m.kvCacheEntryWidth, outStride: m.kvLoraRank)
                try s.ops.linear(enc, x: BufferSlice(kvNorm), weight: try s.w("\(wp).kv_b_proj.weight"),
                                 out: BufferSlice(kvB), rows: t)
                if m.qLoraRank != nil {
                    try s.ops.linear(enc, x: BufferSlice(x), weight: try s.w("\(wp).q_a_proj.weight"),
                                     out: BufferSlice(qA), rows: t)
                    try s.ops.rmsNorm(enc, x: BufferSlice(qA), weight: try s.w("\(wp).q_a_layernorm.weight"),
                                      out: BufferSlice(qANorm), rows: t, eps: s.arch.rmsNormEps)
                    try s.ops.linear(enc, x: BufferSlice(qANorm), weight: try s.w("\(wp).q_b_proj.weight"),
                                     out: BufferSlice(qOut), rows: t)
                } else {
                    try s.ops.linear(enc, x: BufferSlice(x), weight: try s.w("\(wp).q_proj.weight"),
                                     out: BufferSlice(qOut), rows: t)
                }
            }
            let tol: (Float, Float) = (2e-5, 1e-4)
            expectClose(kvA.floats(count: t * m.kvCacheEntryWidth), try s.expected("\(p).self_attn.kv_a_proj_with_mqa"),
                        atol: tol.0, rtol: tol.1, "\(p) kv_a_proj")
            expectClose(kvNorm.floats(count: t * m.kvLoraRank), try s.expected("\(p).self_attn.kv_a_layernorm"),
                        atol: tol.0, rtol: tol.1, "\(p) kv_a_layernorm")
            expectClose(kvB.floats(count: t * m.numHeads * (m.qkNopeHeadDim + m.vHeadDim)),
                        try s.expected("\(p).self_attn.kv_b_proj"), atol: tol.0, rtol: tol.1, "\(p) kv_b_proj")
            let qName = m.qLoraRank != nil ? "q_b_proj" : "q_proj"
            expectClose(qOut.floats(count: t * m.numHeads * m.qkHeadDim), try s.expected("\(p).self_attn.\(qName)"),
                        atol: tol.0, rtol: tol.1, "\(p) \(qName)")
        }
    }

    /// Dense FFN layers end to end, and the shared expert of each MoE layer.
    @Test(arguments: models)
    func denseAndSharedMLPs(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        for layer in s.arch.layers {
            let p = "layers.\(layer.index)"
            let x = try s.input("\(p).ffn_norm")
            switch layer.ffn {
            case .dense:
                expectClose(try s.mlp("model.\(p).mlp", x: x), try s.expected("\(p).ffn_out"),
                            atol: 2e-5, rtol: 1e-4, "\(p) dense mlp")
            case .moe:
                expectClose(try s.mlp("model.\(p).mlp.shared_experts", x: x), try s.expected("\(p).shared_out"),
                            atol: 2e-5, rtol: 1e-4, "\(p) shared experts")
            case nil:
                break
            }
        }
    }

    @Test(arguments: models)
    func finalNormAndHead(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        let t = s.tokens, v = s.arch.vocabSize
        let x = try s.input("layers.\(s.arch.numLayers - 1).output")
        let normed = try s.ctx.floatBuffer(count: t * s.hidden)
        let logits = try s.ctx.floatBuffer(count: t * v)
        let head = s.arch.tieWordEmbeddings ? "model.embed_tokens.weight" : "lm_head.weight"
        try s.ctx.run { enc in
            try s.ops.rmsNorm(enc, x: BufferSlice(x), weight: try s.w("model.norm.weight"),
                              out: BufferSlice(normed), rows: t, eps: s.arch.rmsNormEps)
            try s.ops.linear(enc, x: BufferSlice(normed), weight: try s.w(head), out: BufferSlice(logits), rows: t)
        }
        expectClose(normed.floats(count: t * s.hidden), try s.expected("final_norm"), atol: 1e-5, rtol: 1e-5, "final_norm")
        expectClose(logits.floats(count: t * v), try s.expected("logits"), atol: 1e-4, rtol: 1e-4, "logits")
    }

    @Test(arguments: models)
    func weightsAliasTheMappedFile(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        let names = s.weights.store.tensorNames
        let tensors = try names.map { try s.w($0) }
        // Every tensor of both models is 4-byte aligned in its file: nothing copied,
        // all views share the one no-copy buffer of their file.
        #expect(s.weights.copiedTensorCount == 0)
        #expect(Set(tensors.map { ObjectIdentifier($0.buffer) }).count == s.weights.store.files.count)
        #expect(tensors.allSatisfy { $0.offset % ModelWeights.defaultAlignment == 0 })
        #expect(throws: EngineError.self) { try s.weights.tensor(names[0], shape: [1, 1]) }
    }

    @Test func misalignedRequestIsCopied() throws {
        // The tiny model's data section starts 8 bytes past a 16-byte boundary.
        let model = ReferenceHarnessTests.models[1]
        try #require(model.available, "model weights not downloaded")
        let s = try Setup(model)
        let name = "model.norm.weight"
        let direct = try s.w(name)
        let aligned = try s.weights.tensor(name, alignment: 4096)
        #expect(aligned.buffer !== direct.buffer && aligned.offset == 0)
        #expect(s.weights.copiedTensorCount == 1)
        #expect(aligned.buffer.floats(count: 216) == direct.buffer.floats(count: 216, offset: direct.offset))
    }
}
