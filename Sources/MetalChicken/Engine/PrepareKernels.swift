import Foundation

extension Model {
    /// Compiles, in the background, kernels that take long enough to notice in
    /// the first prompt: the TensorOps ones (0.2-0.35 s a file, Metal's
    /// TensorOps headers). Front ends call it before locking the weights,
    /// which takes longer; a step that needs one of them sooner waits for it,
    /// other kernels do not wait. An error is left for that step to report.
    public func prepareKernels() {
        var names: [String] = []
        if ops.linearKernels == .tensor { names += ["linear_split_rows", "linear_tensor_bf16", "linear_tensor_int4"] }
        let format = layers.lazy.compactMap { layer -> ExpertFormat? in
            if case .moe(let w) = layer.ffn { w.expertFormat } else { nil }
        }.first
        if let moe, moe.expertKernels == .tensor, let format, moe.runsTensor(format) {
            names += moe.tensorPipelines(format)
        }
        // By file, through the context: `Ops.pipeline` would hold its cache's
        // lock while compiling (it finds these compiled later).
        let files = Dictionary(grouping: names) { MetalContext.kernelIndex[$0]?.first ?? "" }
        for (_, names) in files {
            DispatchQueue.global(qos: .userInitiated).async { [context] in
                for name in names { _ = try? context.pipeline(function: name) }
            }
        }
    }
}
