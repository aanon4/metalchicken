import Foundation

/// Which implementation of an operation runs. `reference` is the oracle
/// (mla/attention_ref, moe/*_ref, core's plain kernels); `fast` the tuned
/// simdgroup kernels, which run on every Apple GPU this engine supports;
/// `tensor` Metal 4 TensorOps on the GPU's neural accelerators (Apple10, M5),
/// which prefill chunks of 4-bit routed experts (moe/experts_tensor.metal)
/// and of BF16 / int4 linears (core/linear_tensor.metal) have so far: where
/// it does not apply they run `fast`.
/// Every selection point says what it does with each case, and
/// `KernelTuning.validate(for:)` says which devices and operations may pick it.
public enum KernelFamily: String, Sendable, Codable, CaseIterable {
    case reference, fast, tensor
}

/// Every kernel choice and tuning value in one place. A `MetalContext` holds
/// one: tile sizes become preprocessor macros of the compiled kernels, and
/// `Ops`, `MoEFFN` and `MLAAttention` take their defaults from it (tests may
/// still override those per object).
///
/// Values come from `builtIn(for:)`, then an optional JSON file (`resolve`).
/// Settings are split by whether they can change results:
/// - `numerics` choose kernels whose arithmetic differs (results agree within
///   tolerance, not bit for bit). All nodes of a cluster must use the same
///   values (`numericsFingerprint`).
/// - `performance` only change speed: every value gives identical bits
///   (each is covered by a bit-identity test). Each node may tune these
///   for itself.
public struct KernelTuning: Sendable, Equatable, Codable {
    public struct Numerics: Sendable, Equatable, Codable {
        /// Linear layers: `Ops.linear`.
        public var linearKernels: KernelFamily = .fast
        /// Linears of decode-sized steps, and the hyper-connection reads around
        /// them: `.tensor` runs them on the neural accelerators with float32
        /// accuracy (core/linear_decode; with `linearKernels` tensor).
        public var decodeKernels: KernelFamily = .fast
        /// Rows from which `linear` uses the tiled matrix kernel (`linear_mm`).
        public var matmulMinRows = 16
        /// With `linearKernels` tensor: the rows from which a BF16 or int4
        /// linear may run `linear_tensor`, and the rows x outputs from which
        /// it does (`Ops.usesTensorLinear`; rows rounded down to a power of
        /// two); below, per-row kernels. Wide: for weights with outputs x
        /// linearWideRatio <= inputs. (M5 Max, 17 shapes, 16-512 rows,
        /// weights read from memory.)
        public var tensorLinearMinRows = 9
        public var tensorLinearMinWork = 20480
        public var tensorLinearMinWorkWide = 6144
        /// Rows x outputs (rows as above) from which int4 linears take tiles of
        /// 64 rows (core/linear_tall; 0: never).
        public var tensorLinearTallFrom = 0
        /// ... and from which BF16 ones take one simdgroup per tile
        /// (linear_tensor_run in core/linear_tensor; 0: never).
        public var tensorLinearOneRunFrom = 0
        /// Decode linears with outputs x ratio <= inputs use `linear_wide`
        /// (0: never).
        public var linearWideRatio = 8
        /// Matrix-sized chunks (>= matmulMinRows) whose linear has at most
        /// this many outputs, and is wide by linearWideRatio, use
        /// `linear_wide` too (a 32-output tile would be mostly empty;
        /// M1 Pro, 512 rows: 4 x 8192 0.47 -> 0.12 ms). 0: never.
        public var matmulWideMaxOutputs = 8
        /// Attention: `MLAAttention`, and general attention (`Ops.attention`).
        public var attentionKernels: KernelFamily = .fast
        /// Attention: tokens of one sequence from which it runs over all keys
        /// at once (mla/attention_whole, attention/whole) rather than in
        /// 64-key blocks, where shapes allow. 0: never.
        public var attentionWholeFrom = 0
        /// General attention: tokens of one sequence (and at least
        /// `matmulMinRows`) from which it runs on the neural accelerators
        /// (attention/attend_tensor), where shapes allow and `tensorHalves` is 1 (queries, keys and values are rounded to
        /// halves). 0: never.
        public var attentionTensorFrom = 0
        /// Hyper-connection reads of matrix-sized chunks whose projections
        /// run on tensor kernels: the last block's write, norm, injection
        /// weights and split in one kernel, up projection and mix in another
        /// (hyper/hyper_tensor).
        public var hyperKernels: KernelFamily = .fast
        /// Gated DeltaNet recurrence: `Ops.deltaNet`. `.tensor`: chunks (from
        /// `deltaNetChunkFrom`) run on the neural accelerators, with their
        /// convolution, norms and gate (recurrent/deltanet_tensor).
        public var deltaNetKernels: KernelFamily = .fast
        /// Chunks of at least this many tokens run the fast DeltaNet
        /// recurrence in groups of 32 tokens on matrix units
        /// (recurrent/deltanet_chunked; `.tensor`: groups of 16) where shapes
        /// allow; 0: never.
        public var deltaNetChunkFrom = 16
        /// Mamba2 scan: `Ops.mamba2` (fast: state rows in registers).
        public var mamba2Kernels: KernelFamily = .fast
        /// Chunks of at least this many tokens run the fast Mamba2 scan in
        /// groups of 32 tokens on matrix units (recurrent/mamba2_chunked)
        /// where shapes allow; 0: never.
        public var mamba2ChunkFrom = 16
        /// Routed experts: `MoEFFN`.
        public var expertKernels: KernelFamily = .fast
        /// Tensor kernels multiply 16-bit activations: 2: each as a rounded
        /// half and the half that rounding left (float32 accuracy); 1: the
        /// rounded one only (faster, off by ~4e-4 of a product).
        public var tensorHalves = 2
        /// As `tensorHalves`, for the linears of generation steps (core/linear_decode), where that is 1: 1 takes 16 rows for
        /// the time of 8. A row has the same bits in a step of any size either way.
        public var decodeHalves = 2
        /// `decodeHalves` where it means anything.
        var decodeProducts: Int { tensorHalves == 1 ? decodeHalves : 2 }
        /// Bits per activation of int4 products in prompt chunks (rows of one sequence:
        /// `Ops.int8MinRows`), with `tensorHalves` 1: 16, halves as above, or 8, integers with a scale
        /// per 64 values (core/linear_int8, moe/experts_int8), where shapes allow.
        public var activationBits = 16
        /// `activationBits` where it means anything.
        var int8Activations: Bool { activationBits == 8 && tensorHalves == 1 }
        /// The most memory (MB) a model's large int4 linears may take in 8 bits, made beside the int4 ones when it is loaded, for
        /// those products (`LinearCodes`, core/linear_codes): a model that would need more has none. 0: never.
        public var linearCodesMB = 0
        /// `linearCodesMB` where it means anything.
        var linearCodes: Bool { linearCodesMB > 0 && int8Activations && linearKernels == .tensor }
        /// Bits of general attention's keys and values as cached, and of the queries and softmax weights of prompt
        /// chunks, with `tensorHalves` 1: 16, or 8, integers with a scale per head (attention/attend_int8,
        /// `AttentionCache.Format.codes`), where shapes allow.
        public var attentionBits = 16
        /// With `attentionBits` 8 and an indexer: positions from which a prompt chunk's attention takes tiles of 16 rows, not
        /// 32 (attention/attend_int8): more reading of keys several tokens picked, less of those they did not. 0: never.
        public var attentionSmallTilesFrom = 0
        /// `attentionBits` where it means anything.
        var int8Attention: Bool { attentionBits == 8 && tensorHalves == 1 }
        /// Bits per weight of the hyper-connections' projections (made from the BF16 ones when a model is loaded), with
        /// `tensorHalves` 1: 16, or 8, where shapes allow; prompt chunks then also hold the streams in BF16
        /// and multiply their normed values as integers (hyper/hyper_int8).
        public var hyperBits = 16
        /// `hyperBits` where it means anything.
        var int8Hyper: Bool { hyperBits == 8 && tensorHalves == 1 && hyperKernels == .tensor && decodeKernels == .tensor }
        /// Tokens from which routed experts run batched by expert; FP4: for
        /// experts in that format (with tensor kernels they are read in
        /// place, which pays earlier).
        public var batchedExpertMinTokens = 16
        public var batchedExpertMinTokensFP4 = 16
        /// Threads per row of the norm kernels (ROW_THREADS): it fixes the
        /// order of their sums.
        public var normThreads = 256
        /// Prompt chunk of sessions that do not say (`Model.makeSession`).
        public var prefillChunk = 1024
        /// Prompt chunk of servers that do not say (`Scheduler.Config`,
        /// `metalchicken serve`, the menu app): larger reads long prompts faster,
        /// but other requests' replies wait longer for each chunk.
        public var serveChunk = 256
        public init() {}
    }

    public struct Performance: Sendable, Equatable, Codable {
        /// Fused decode kernels (add_rms_norm, linear_swiglu_fast, mla_prepare).
        public var fusedDecode = true
        /// Router selection (the fast kernel is bit-identical to the reference).
        public var routerKernels: KernelFamily = .fast
        /// Tokens per head-batched attention threadgroup, at most.
        public var attentionTokensPerGroup = 8
        /// Head-batched attention: threadgroup count from which row tiles are paired.
        public var attentionPairedFrom = 32
        /// Head-batched attention: threadgroup count from which the narrow size is used.
        public var attentionNarrowFrom = 64
        /// Head-batched attention threads per threadgroup below / from `attentionNarrowFrom`.
        public var attentionWideThreads = 512
        public var attentionNarrowThreads = 256
        /// General attention's decode kernel (attention/decode): threadgroups wanted at least,
        /// reached by giving a KV head's query heads to several.
        public var attentionSplitMinThreadgroups = 32
        /// Batched expert tile: rows (slots) per threadgroup (EMM_ROWS).
        public var expertTileRows = 32
        /// Batched expert tile: k slice staged per step (EMM_K).
        public var expertTileK = 16
        /// Batched experts: thin tiles (16 rows) below this many slots per
        /// expert on average (0: never).
        public var expertThinBelow = 24
        /// Decode-sized steps from this many tokens on read an int4 expert that
        /// several of them chose once (moe/experts_shared); 0: never.
        public var expertSharedFrom = 0
        /// Matrix linears: the 64 x 64 tile (linear_mm64) from this many tiles
        /// (M1 Pro: 64; at 16-32 the 32 x 32 tile is faster).
        public var linearLargeTileFrom = 64
        /// A step's command buffers hold at most this many tokens x layers
        /// each (at least one layer; 0: one buffer per step). The GPU
        /// watchdog stops long command buffers (2048-token chunks did);
        /// 4096 keeps Qwen4 512-token chunks to ~0.5 s per buffer, and
        /// decode steps whole.
        public var commandBufferTokenLayers = 4096
        /// Served steps go to the GPU in pieces while the rest is encoded: this
        /// many layers first (`Batch.startStep`). 0: whole steps.
        public var startLayers = 0
        /// The scheduler drafts with the MTP head (2-token verify steps)
        /// while at most this many requests are decoding (0: never). The
        /// tokens are the same either way; a verify row costs about what a
        /// decode row does, so it pays only while steps are bandwidth-bound.
        public var speculativeMaxDecoding = 2
        /// The head's drafts per request and step, at most: after the first
        /// it runs again on its own output for each. Same tokens.
        public var headDrafts = 2
        /// More than one while at most this many requests are decoding, and for
        /// requests favoured by priority (0: never). Same tokens.
        public var secondDraftMaxDecoding = 0
        /// ... and more than two while at most this many are (or favoured): the
        /// head runs once more for each, which steps with many requests have
        /// little room to use.
        public var thirdDraftMaxDecoding = 0
        /// Drafts copied from a request's own text (`CopiedDrafts`) to check in
        /// a step, at most: how many are worth it depends on the step times. Same tokens.
        public var mostCopiedDrafts = 7
        /// Measure the model's step times by rows on this machine when serving
        /// starts, and check only drafts worth their time (`DraftPlanner`).
        /// Off: all are checked.
        public var measuresStepTimes = false
        /// Only the best-priority requests draft while at most this many have
        /// that priority and others are decoding (0: priorities do not
        /// matter for drafting). Same tokens.
        public var favouredMaxDecoding = 0
        /// ... and at least this many requests are decoding.
        public var favouredMinDecoding = 3
        /// Decode steps run independent kernels side by side (`Overlap`)
        /// instead of draining the GPU after each, on models that gain
        /// (`Model.overlappingLaunches`). Off where not measured.
        public var overlappingLaunches = false
        /// Decode linears: outputs per simdgroup of linear_fast (LIN_FAST_OUTS)
        /// and linear_swiglu_fast (LIN_GLU_OUTS). Fewer: more, shorter
        /// threadgroups, but x is read more often.
        public var linearFastOuts = 4
        public var linearSwigluOuts = 4
        /// linear_fast with 2 outputs per simdgroup, steps of 3 to 8 rows:
        /// the loop over the rows innermost (LIN_ROWS_INSIDE).
        public var linearRowsInside = false
        /// Vocabulary size from which `sample` spreads each row over the
        /// GPU's cores (core/sample_split) instead of one threadgroup per
        /// row. 0: never.
        public var sampleSplitFrom = 0
        /// Tokens whose scores the whole-key attention kernels should hold at
        /// once, however long the context (within their budget): with less than
        /// a tile's 32 rows they waste much of each. 0: what fits the split
        /// kernels' partials.
        public var attentionScoreTokens = 0
        /// Positions from which those kernels compute only the keys an indexer
        /// picked for some token of a tile. 0: never.
        public var attentionPickedFrom = 0
        public init() {}
    }

    public var numerics = Numerics()
    public var performance = Performance()

    public init(numerics: Numerics = Numerics(), performance: Performance = Performance()) {
        self.numerics = numerics
        self.performance = performance
    }

    /// The engine's defaults: measured on Apple M1 Pro (2026-12, perf steps 7-13).
    public static let defaults = KernelTuning()

    /// Measured on Apple M5 Max (32 GPU cores, 2026-12-27, `metalchicken tune` on
    /// Moonlight int4): 512-token prefill 1482 -> 1573 tok/s, decode at
    /// context 2000 91 -> 93 (performance settings: same bits as `defaults`).
    /// Routed experts and prefill linears on TensorOps (numerics settings,
    /// within tolerance of `fast`): 1573 -> 2160 -> 2380 tok/s. Prefill
    /// attention over all keys at once (also numerics): -> 2660.
    static let m5Max: KernelTuning = {
        var t = defaults
        t.numerics.expertKernels = .tensor
        t.numerics.linearKernels = .tensor
        t.numerics.decodeKernels = .tensor
        t.numerics.hyperKernels = .tensor
        t.numerics.deltaNetKernels = .tensor
        t.numerics.tensorHalves = 1
        t.numerics.decodeHalves = 1
        t.numerics.activationBits = 8
        t.numerics.attentionBits = 8
        t.numerics.attentionSmallTilesFrom = 8192
        t.numerics.hyperBits = 8
        t.numerics.linearCodesMB = 2048
        t.numerics.tensorLinearTallFrom = 1 << 20
        t.numerics.tensorLinearOneRunFrom = 1 << 19
        t.numerics.attentionWholeFrom = 16
        t.numerics.attentionTensorFrom = 24
        t.performance.expertTileRows = 16
        t.performance.attentionTokensPerGroup = 1
        t.performance.attentionPairedFrom = 126
        t.performance.attentionNarrowFrom = 63
        t.performance.attentionWideThreads = 1024
        t.performance.attentionNarrowThreads = 512
        t.performance.overlappingLaunches = true
        t.performance.linearFastOuts = 2
        t.performance.linearSwigluOuts = 1
        t.performance.linearRowsInside = true
        // 2026-12-29 (chunks of 10 to 200 tokens on Qwen4 int4-linears,
        // Moonlight, gpt-oss-20b, Dory2, Gemma 3 1B, Qwen3.5-0.8B).
        t.numerics.matmulMinRows = 24
        t.numerics.batchedExpertMinTokens = 24
        t.numerics.batchedExpertMinTokensFP4 = 13
        t.numerics.deltaNetChunkFrom = 16
        t.numerics.mamba2ChunkFrom = 40
        t.numerics.normThreads = 512
        t.numerics.prefillChunk = 2048
        t.numerics.serveChunk = 2048
        t.performance.speculativeMaxDecoding = 16   // +4% at 16
        t.performance.headDrafts = 4
        t.performance.secondDraftMaxDecoding = 10
        t.performance.thirdDraftMaxDecoding = 5      // no gain at 6, -4% at 10
        t.performance.mostCopiedDrafts = 31          // editing code 319 -> 424 tok/s; replayed, no gain past it
        t.performance.measuresStepTimes = true
        t.performance.favouredMaxDecoding = 2
        t.performance.sampleSplitFrom = 16384
        t.performance.startLayers = 2                // Qwen4, one chat: the GPU waits 0.55 ms less per step; 1 and 4 the same
        t.performance.expertSharedFrom = 3           // two rows: no difference
        t.performance.attentionScoreTokens = 64
        t.performance.attentionPickedFrom = 6144
        return t
    }()

    /// The values measured for a device and the chip they were measured on:
    /// chips without an entry take `defaults`. Entries for other chips go
    /// here as they are measured on that hardware (`metalchicken tune`).
    static func measured(for device: DeviceInfo) -> (tuning: KernelTuning, chip: String) {
        switch (device.generation, device.tier) {
        case (5, .max): (m5Max, "Apple M5 Max")
        default: (defaults, "Apple M1 Pro")
        }
    }

    /// Built-in values for a device: the measured ones within its limits.
    public static func builtIn(for device: DeviceInfo) -> KernelTuning {
        var t = measured(for: device).tuning
        // Hard limits, not tuning: never ask for more threads than the device has.
        let maxThreads = device.maxThreadsPerThreadgroup / 32 * 32
        if !device.supports("apple10"), t.numerics.expertKernels == .tensor { t.numerics.expertKernels = .fast }
        if !device.supports("apple10"), t.numerics.linearKernels == .tensor { t.numerics.linearKernels = .fast }
        if !device.supports("apple10"), t.numerics.decodeKernels == .tensor { t.numerics.decodeKernels = .fast }
        if !device.supports("apple10") { t.numerics.attentionTensorFrom = 0 }
        if !device.supports("apple10"), t.numerics.hyperKernels == .tensor { t.numerics.hyperKernels = .fast }
        if !device.supports("apple10"), t.numerics.deltaNetKernels == .tensor { t.numerics.deltaNetKernels = .fast }
        t.performance.attentionWideThreads = min(t.performance.attentionWideThreads, maxThreads)
        t.performance.attentionNarrowThreads = min(t.performance.attentionNarrowThreads, maxThreads)
        return t
    }

    /// Preprocessor macros for the kernel sources.
    public var kernelMacros: [String: NSObject] {
        ["ROW_THREADS": "\(numerics.normThreads)u" as NSString,
         "XT_HALVES": "\(numerics.tensorHalves)" as NSString,
         "XD_HALVES": "\(numerics.decodeProducts)" as NSString,
         "EMM_ROWS": "\(performance.expertTileRows)u" as NSString,
         "EMM_K": "\(performance.expertTileK)u" as NSString,
         "LIN_FAST_OUTS": "\(performance.linearFastOuts)u" as NSString,
         "LIN_GLU_OUTS": "\(performance.linearSwigluOuts)u" as NSString,
         "LIN_ROWS_INSIDE": (performance.linearRowsInside ? "1" : "0") as NSString]
    }

    public enum TuningError: Error, CustomStringConvertible, Equatable {
        case invalid(String)
        case badFile(String)
        public var description: String {
            switch self {
            case .invalid(let m): "invalid kernel tuning: \(m)"
            case .badFile(let m): "bad kernel tuning file: \(m)"
            }
        }
    }

    /// Checks values against what the kernels and this device support.
    public func validate(for device: DeviceInfo) throws {
        let p = performance, n = numerics
        func require(_ ok: Bool, _ what: String) throws { if !ok { throw TuningError.invalid(what) } }
        for (name, k) in [("attentionKernels", n.attentionKernels), ("mamba2Kernels", n.mamba2Kernels),
                          ("routerKernels", p.routerKernels)] {
            try require(k != .tensor, "\(name): no tensor kernels yet")
        }
        for (name, k) in [("expertKernels", n.expertKernels), ("linearKernels", n.linearKernels), ("decodeKernels", n.decodeKernels),
                          ("hyperKernels", n.hyperKernels), ("deltaNetKernels", n.deltaNetKernels)] {
            try require(k != .tensor || device.supports("apple10"),
                        "\(name) tensor: needs a GPU with neural accelerators (apple10)")
        }
        try require(n.matmulMinRows >= 1, "matmulMinRows must be >= 1")
        // Decode steps of a few tokens must give the bits of one at a time.
        try require(n.tensorLinearMinRows > 8, "tensorLinearMinRows must be > 8")
        try require(n.tensorHalves == 1 || n.tensorHalves == 2, "tensorHalves \(n.tensorHalves): 1 or 2")
        try require(n.decodeHalves == 1 || n.decodeHalves == 2, "decodeHalves \(n.decodeHalves): 1 or 2")
        try require(n.activationBits == 8 || n.activationBits == 16, "activationBits \(n.activationBits): 8 or 16")
        try require(n.attentionBits == 8 || n.attentionBits == 16, "attentionBits \(n.attentionBits): 8 or 16")
        try require(n.attentionSmallTilesFrom >= 0, "attentionSmallTilesFrom \(n.attentionSmallTilesFrom): 0 or more")
        try require(n.hyperBits == 8 || n.hyperBits == 16, "hyperBits \(n.hyperBits): 8 or 16")
        try require(n.linearCodesMB >= 0, "linearCodesMB must be >= 0")
        try require(n.tensorLinearMinWork >= 1 && n.tensorLinearMinWorkWide >= 1, "tensorLinearMinWork(Wide) must be >= 1")
        try require(n.tensorLinearTallFrom >= 0 && n.tensorLinearOneRunFrom >= 0, "tensorLinearTallFrom and tensorLinearOneRunFrom must be >= 0")
        try require(n.batchedExpertMinTokens >= 1 && n.batchedExpertMinTokensFP4 >= 1, "batchedExpertMinTokens(FP4) must be >= 1")
        try require(n.linearWideRatio >= 0, "linearWideRatio must be >= 0")
        try require(n.matmulWideMaxOutputs >= 0, "matmulWideMaxOutputs must be >= 0")
        try require(n.attentionWholeFrom >= 0, "attentionWholeFrom must be >= 0")
        try require(n.attentionTensorFrom == 0 || n.attentionTensorFrom >= Ops.wholeMinTokens && device.supports("apple10"),
                    "attentionTensorFrom \(n.attentionTensorFrom): 0, or at least \(Ops.wholeMinTokens) on a GPU with neural accelerators (apple10)")
        try require(n.deltaNetChunkFrom >= 0, "deltaNetChunkFrom must be >= 0")
        try require(n.mamba2ChunkFrom >= 0, "mamba2ChunkFrom must be >= 0")
        try require(p.attentionTokensPerGroup >= 1, "attentionTokensPerGroup must be >= 1")
        try require(p.attentionSplitMinThreadgroups >= 1, "attentionSplitMinThreadgroups must be >= 1")
        try require(p.attentionPairedFrom >= 1 && p.attentionNarrowFrom >= 1, "attention thresholds must be >= 1")
        for (name, threads) in [("attentionWideThreads", p.attentionWideThreads),
                                ("attentionNarrowThreads", p.attentionNarrowThreads)] {
            try require(threads >= 32 && threads % 32 == 0 && threads <= device.maxThreadsPerThreadgroup,
                        "\(name) \(threads): a multiple of 32, at most \(device.maxThreadsPerThreadgroup)")
        }
        // moe/experts_mm.metal: 4 threads per row, simdgroups own 16-row blocks;
        // k slices of whole 8-element words (32 and above spill registers on M1 Pro).
        try require([16, 32, 64].contains(p.expertTileRows), "expertTileRows \(p.expertTileRows): 16, 32 or 64")
        try require([8, 16, 32].contains(p.expertTileK), "expertTileK \(p.expertTileK): 8, 16 or 32")
        try require(p.expertThinBelow >= 0, "expertThinBelow must be >= 0")
        try require(p.expertSharedFrom >= 0, "expertSharedFrom must be >= 0")
        for (name, outs) in [("linearFastOuts", p.linearFastOuts), ("linearSwigluOuts", p.linearSwigluOuts)] {
            try require([1, 2, 4].contains(outs), "\(name) \(outs): 1, 2 or 4")
        }
        try require(n.normThreads >= 32 && n.normThreads & (n.normThreads - 1) == 0 && n.normThreads <= device.maxThreadsPerThreadgroup,
                    "normThreads \(n.normThreads): a power of two from 32 to \(device.maxThreadsPerThreadgroup)")
        try require(n.prefillChunk >= 1 && n.serveChunk >= 1, "prefillChunk and serveChunk must be >= 1")
        try require(p.sampleSplitFrom >= 0, "sampleSplitFrom must be >= 0")
        try require(p.attentionScoreTokens >= 0, "attentionScoreTokens must be >= 0")
        try require(p.attentionPickedFrom >= 0, "attentionPickedFrom must be >= 0")
        try require(p.linearLargeTileFrom >= 1, "linearLargeTileFrom must be >= 1")
        try require(p.commandBufferTokenLayers >= 0, "commandBufferTokenLayers must be >= 0")
        try require(p.startLayers >= 0, "startLayers must be >= 0")
        try require(p.speculativeMaxDecoding >= 0, "speculativeMaxDecoding must be >= 0")
        try require((1...7).contains(p.headDrafts), "headDrafts must be in 1...7")
        try require(p.secondDraftMaxDecoding >= 0, "secondDraftMaxDecoding must be >= 0")
        try require(p.thirdDraftMaxDecoding >= 0, "thirdDraftMaxDecoding must be >= 0")
        try require((1...31).contains(p.mostCopiedDrafts), "mostCopiedDrafts must be in 1...31")
        try require(p.favouredMaxDecoding >= 0, "favouredMaxDecoding must be >= 0")
        try require(p.favouredMinDecoding >= 2, "favouredMinDecoding must be at least 2")
    }

    /// Built-in values, overlaid with a JSON file if one applies: the file
    /// named by METALCHICKEN_TUNING, else `defaultFile(for:)` if it exists.
    /// Returns the tuning and a note of where it came from.
    public static func resolve(for device: DeviceInfo,
                               environment: [String: String] = ProcessInfo.processInfo.environment)
        throws -> (tuning: KernelTuning, source: String) {
        var t = builtIn(for: device)
        var source = "built-in (measured on \(measured(for: device).chip))"
        let file = environment["METALCHICKEN_TUNING"].map { URL(fileURLWithPath: $0) }
            ?? defaultFile(for: device)
        if let file, environment["METALCHICKEN_TUNING"] != nil || FileManager.default.fileExists(atPath: file.path) {
            t = try t.overlaid(with: Data(contentsOf: file))
            source = "built-in + \(file.path)"
        }
        try t.validate(for: device)
        return (t, source)
    }

    /// Per-machine file written by `metalchicken tune`:
    /// ~/Library/Application Support/MetalChicken/tuning/<device identifier>.json
    public static func defaultFile(for device: DeviceInfo) -> URL? {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
            .appendingPathComponent("MetalChicken/tuning/\(device.identifier).json")
    }

    /// These values with the keys present in `json` replaced, e.g.
    /// {"performance": {"expertTileK": 8}}. Unknown keys are an error (typos
    /// must not be silently ignored).
    public func overlaid(with json: Data) throws -> KernelTuning {
        guard let patch = try JSONSerialization.jsonObject(with: json) as? [String: Any] else {
            throw TuningError.badFile("not a JSON object")
        }
        let base = try JSONSerialization.jsonObject(with: JSONEncoder().encode(self)) as! [String: Any]
        func merge(_ a: [String: Any], _ b: [String: Any], path: String) throws -> [String: Any] {
            var out = a
            for (k, v) in b {
                guard let old = a[k] else { throw TuningError.badFile("unknown key '\(path)\(k)'") }
                if let oldObj = old as? [String: Any] {
                    guard let newObj = v as? [String: Any] else { throw TuningError.badFile("'\(path)\(k)' must be an object") }
                    out[k] = try merge(oldObj, newObj, path: path + k + ".")
                } else {
                    out[k] = v
                }
            }
            return out
        }
        let merged = try merge(base, patch, path: "")
        do {
            return try JSONDecoder().decode(KernelTuning.self, from: JSONSerialization.data(withJSONObject: merged))
        } catch {
            throw TuningError.badFile("bad value: \(error)")
        }
    }

    /// Pretty JSON of all values (the format `overlaid(with:)` reads).
    public var json: String {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        return String(decoding: try! e.encode(self), as: UTF8.self)
    }
}
