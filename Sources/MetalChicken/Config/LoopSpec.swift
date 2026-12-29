import Foundation

/// Layers [firstLayer, firstLayer + layerCount) run `count` times per token
/// (Nemotron-Labs-Dory2.0). With h the output of the layers before and
/// state = h at first, pass k reads x = state + h (from the second pass on
/// normed, scaled, shifted and mixed with h), runs the layers, and moves the
/// state towards their output:
///   state += exit_k * sigmoid(P x + b) * softplus(alpha) * (y - state).
/// The layers after the loop read the last state. Every layer from
/// `firstLayer` on, those after the loop too (as in the last pass), is
/// conditioned on (pass, count): its norm's scale and shift, a low-rank
/// adapter on the normed input and a gate on its output, all linear in one
/// vector per pass. For a given count these are constants, worked out when
/// the model is loaded (`LoopWeights`).
///
/// Each pass has its own recurrent state and attention cache. (NVIDIA's
/// "last_loop" cache mode, one cache for all passes, would make results
/// depend on how a prompt is chunked, and is not offered.)
public struct LoopSpec: Sendable, Equatable {
    public var firstLayer: Int
    public var layerCount: Int
    /// Passes per token: the checkpoint's or its instance's, unless chosen at load.
    public var count: Int
    /// The largest count the conditioning was trained for.
    public var maxCount: Int
    /// Width of the conditioning vector.
    public var conditioningSize: Int
    /// Rank of the adapters; 0: none.
    public var adapterRank: Int = 0
    /// Later passes also read h itself, scaled per channel.
    public var inputMixing: Bool = false

    /// Layers run per token with `count` passes, of `layers` stored ones.
    public func layersRun(of layers: Int) -> Int { layers + (count - 1) * layerCount }
}

extension ModelArchitecture {
    /// The description the engine runs: the loop's layers written out once
    /// per pass, each with an index (so a state and a cache) of its own and
    /// `source` naming its weights. `loops`: passes (nil: `loop.count`).
    /// Models without a loop are returned as they are.
    public func unrolled(loops: Int? = nil) throws -> ModelArchitecture {
        guard var loop else {
            guard loops == nil else { throw ConfigError.unsupported("a loop count for \(modelType) (it has no loop)") }
            return self
        }
        let count = loops ?? loop.count, first = loop.firstLayer, after = first + loop.layerCount
        guard count >= 1, count <= loop.maxCount else {
            throw ConfigError.unsupported("\(count) loops (\(modelType) runs 1 to \(loop.maxCount))")
        }
        guard first > 0, loop.layerCount > 0, after <= layers.count else { throw ConfigError.badField("loop") }
        loop.count = count
        var out: [LayerSpec] = []
        func add(_ range: Range<Int>, pass: Int?) {
            for i in range {
                var l = layers[i]
                l.index = out.count
                l.source = i
                l.pass = pass
                out.append(l)
            }
        }
        add(0..<first, pass: nil)
        for k in 0..<count { add(first..<after, pass: k) }
        add(after..<layers.count, pass: count - 1)
        var a = self
        a.loop = loop
        a.layers = out
        return a
    }
}
