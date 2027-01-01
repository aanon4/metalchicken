import Foundation

extension Model {
    /// Compiles, in the background, kernels that take long enough to notice in
    /// the first prompt: the TensorOps ones (0.2-0.35 s a file, Metal's
    /// TensorOps headers). Front ends call it before locking the weights,
    /// which takes longer; a step that needs one of them sooner waits for it,
    /// other kernels do not wait. An error is left for that step to report.
    public func prepareKernels() {
        let format = layers.lazy.compactMap { layer -> ExpertFormat? in
            if case .moe(let w) = layer.ffn { w.expertFormat } else { nil }
        }.first
        // By file, through the context: `Ops.pipeline` would hold its cache's
        // lock while compiling (it finds these compiled later).
        let compile = { @Sendable [context] (names: [String]) in for name in names { _ = try? context.pipeline(function: name) } }
        if ops.linearKernels == .tensor {
            // (`hasLaneLayout` asks the GPU: not on this thread.)
            DispatchQueue.global(qos: .userInitiated).async { [context] in
                compile(["linear_split_rows"] + [(false, 32), (true, 16), (true, 32)].map {
                    Ops.tensorProductKernel(int4: $0.0, rows: $0.1, context).name
                } + (context.tuning.numerics.tensorLinearTallFrom > 0 ? ["linear_tall_int4"] : [])
                    + (context.tuning.numerics.tensorLinearOneRunFrom > 0 ? ["linear_tensor_run_bf16"] : [])
                    + (context.tuning.numerics.int8Activations ? ["linear_int8_int4"] : [])
                    + (context.tuning.numerics.linearCodes ? ["linear_codes"] : []))
            }
        }
        if ops.linearKernels == .tensor, ops.decodeKernels == .tensor {
            let hyper = arch.residual.streams > 1, grams = arch.ngram != nil
            // (One file: which format is quick.)
            DispatchQueue.global(qos: .userInitiated).async { compile(["linear_decode_int4"] + (hyper ? ["hc_down_decode_bf16_bf16"] : [])) }
            if hyper, context.tuning.numerics.int8Hyper {
                DispatchQueue.global(qos: .userInitiated).async { compile(["hc_down_int8_r4"] + (grams ? ["ngram_codes"] : [])) }
            }
        }
        let delta = arch.layers.lazy.flatMap(\.mixers).compactMap { b -> GatedDeltaNetSpec? in
            if case .gatedDeltaNet(let d) = b.mixer { d } else { nil }
        }.first
        if let d = delta, ops.deltaNetKernels == .tensor, [64, 128].contains(d.keyHeadDim) {
            let half = context.tuning.numerics.int8Activations ? "_half" : ""             // (a few files; which format is quick)
            for name in ["deltanet_tensor_prep_k\(d.keyHeadDim)_conv_bf16\(half)", "deltanet_tensor_scan_k\(d.keyHeadDim)_conv\(half)", "deltanet_gate_blocks_bf16"] {
                DispatchQueue.global(qos: .userInitiated).async { compile([name]) }
            }
        }
        let attention = arch.layers.lazy.flatMap(\.mixers).compactMap { b -> AttentionSpec? in
            if case .attention(let a) = b.mixer { a } else { nil }
        }.first
        if let a = attention {
            // The caches' format as `cacheFormat` finds it for every model here; if not, the other kernel compiles when needed.
            let narrow = ops.decodeKernels == .tensor && Ops.stepAttentionSupported(a)
            // (`hasTensorAttention` asks the GPU: not on this thread.)
            DispatchQueue.global(qos: .userInitiated).async { [context] in
                guard Ops.hasTensorAttention(a, context) else { return }
                compile(Ops.attendPipelines(a, format: !narrow ? .floats : context.tuning.numerics.int8Attention ? .codes : .split,
                                            small: narrow && Ops.smallTileTokens(a, context) != nil))
                if a.qkNorm, a.rope != nil { compile(["qsa_prep_d\(a.headDim)_bf16"]) }     // the file; which format is quick
            }
        }
        if let a = attention, ops.decodeKernels == .tensor, Ops.stepAttentionSupported(a) {
            DispatchQueue.global(qos: .userInitiated).async {
                // (One file: which format is quick.)
                compile(["qsa_attend_step_all_d\(a.headDim)"] + (a.indexer == nil ? [] : ["qsa_attend_step_listed_d\(a.headDim)", "qsa_scores_step"]))
            }
        }
        if let moe, moe.expertKernels == .tensor, let format, moe.runsTensor(format) {
            // Which ones may take a question to the GPU (`hasLaneLayout`).
            DispatchQueue.global(qos: .userInitiated).async { [context] in compile(moe.tensorPipelines(format, context)) }
        }
    }
}
