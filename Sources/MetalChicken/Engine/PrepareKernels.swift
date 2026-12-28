import Foundation

extension Model {
    /// Compiles, in the background, kernels that take long enough to notice in
    /// the first prompt: the TensorOps expert tiles (0.2-0.35 s, Metal's
    /// TensorOps headers). Front ends call it before locking the weights,
    /// which takes longer; a step that needs a kernel sooner waits for it.
    /// An error is left for that step to report.
    public func prepareKernels() {
        guard let moe, moe.expertKernels == .tensor else { return }
        let format = layers.lazy.compactMap { layer -> ExpertFormat? in
            if case .moe(let w) = layer.ffn { w.expertFormat } else { nil }
        }.first
        guard let format, format.groupSize != nil else { return }
        let names = moe.tensorPipelines(format)
        DispatchQueue.global(qos: .userInitiated).async { [ops] in
            for name in names { _ = try? ops.pipeline(name) }
        }
    }
}
