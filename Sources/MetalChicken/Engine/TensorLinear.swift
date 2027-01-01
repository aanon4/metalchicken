import Metal

/// Prefill linears on the GPU's neural accelerators (core/linear_tensor.metal;
/// int4 weights: core/linear_lanes.metal and linear_tall.metal).
extension Ops {
    /// kXLTile in core/linear_tensor.metal: a threadgroup's rows and outputs.
    static let tensorLinearTile = 32
    /// Rows a tile may read, whatever is past the call's (kTallRows in core/linear_tall.metal).
    static let tensorTileRows = 64

    /// Whether `linear_tensor` can run on this weight: the accelerators take
    /// 16-bit weights (F32 ones keep `linear_mm`), and the kernel whole
    /// groups of 32 inputs and at least a tile of outputs.
    func takesTensorLinear(_ w: GPUTensor) -> Bool {
        let tile = Self.tensorLinearTile
        guard linearKernels == .tensor, w.shape[0] >= tile, w.shape[1] % tile == 0 else { return false }
        if let q = w.int4 { return q.groupSize == tile && w.rowStride % tile == 0 }
        return w.dtype == .bf16
    }

    /// Whether `linear` on this weight runs `linear_tensor`: from rows x
    /// outputs of `tensorLinearMinWork` (`...Wide` for weights `linear_wide`
    /// would take, which is slower), whatever the inputs: the time of a small
    /// call grows with them, as the per-row kernels' does.
    func usesTensorLinear(_ w: GPUTensor, rows: Int) -> Bool {
        let n = linearClass(rows: rows).tensorRows
        return n > 0 && takesTensorLinear(w)
            && n * w.shape[0] >= (usesWideLinear(w) ? tensorLinearMinWorkWide : tensorLinearMinWork)
    }

    /// Two launches: the rows of x as halves, then the product. `p` is the
    /// call's parameters as the other linear kernels take them. Only the
    /// product with `ready`: x's rows, split before.
    func tensorLinear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                      params p: LinearParams, ready: SplitRows? = nil) throws {
        if let ready { return try tensorProduct(enc, ready, weight: w, out: out, params: p) }
        let split = try splitRows(rows: Int(p.rows), inDim: Int(p.inDim))
        try encodeSplit(enc, x: x, into: split, params: p)
        try tensorProduct(enc, split, weight: w, out: out, params: p)
    }

    /// Split rows: the halves (`tensorHalves` per value), each row's power of
    /// two and its groups' sums. Beside them room for the rows in 8 bits
    /// (`int8Rows`), if the settings have such products.
    struct SplitRows {
        let halves, scale, sums: BufferSlice
        private let rowBytes, groups: Int
        /// The rows as codes and their scales (include/int8.h).
        fileprivate let codes: Codes?
        fileprivate struct Codes {
            let values, scales: BufferSlice
            /// Rows and values per row that are written: of what the halves hold now.
            final class Written { var rows = 0, width = 0 }
            let written = Written()
            func from(_ row: Int, _ width: Int) -> Codes {
                Codes(values: values.advanced(byBytes: row * width), scales: scales.advanced(byBytes: row * (width / 64) * 4))
            }
        }

        /// In a buffer of their own.
        init(_ context: MetalContext, rows: Int, inDim: Int, from buffers: BufferSource? = nil) throws {
            let n = context.tuning.numerics
            self.init(try (buffers ?? context).floatBuffer(count: Self.bytes(rows: rows, inDim: inDim, n) / 4), rows: rows, inDim: inDim, n)
        }

        init(_ buffer: MTLBuffer, rows: Int, inDim: Int, _ n: KernelTuning.Numerics) {
            (rowBytes, groups) = (inDim * 2 * n.tensorHalves, inDim / Ops.tensorLinearTile)
            halves = BufferSlice(buffer)
            scale = halves.advanced(byBytes: Self.held(rows) * rowBytes)
            sums = scale.advanced(byBytes: Self.held(rows) * 4)
            let values = sums.advanced(byBytes: Self.held(rows) * groups * 4)
            codes = Self.hasCodes(inDim, n) ? Codes(values: values, scales: values.advanced(byBytes: Self.held(rows) * inDim)) : nil
        }
        private static func hasCodes(_ inDim: Int, _ n: KernelTuning.Numerics) -> Bool { n.int8Activations && inDim % 64 == 0 }

        /// A tile reads whole, whatever is past the rows.
        private static func held(_ rows: Int) -> Int { max(rows, Ops.tensorTileRows) }
        static func bytes(rows: Int, inDim: Int, _ n: KernelTuning.Numerics) -> Int {
            held(rows) * (inDim * 2 * n.tensorHalves + 4 + inDim / Ops.tensorLinearTile * 4 + (hasCodes(inDim, n) ? inDim + inDim / 16 : 0))
        }

        /// The rows from `row` on.
        func from(_ row: Int) -> SplitRows { SplitRows(self, row) }
        /// Codes in the halves' place and their scales in the powers' (`AttentionScratch.qSplit`), from `row` on.
        func codesInPlace(from row: Int, width: Int) -> SplitRows { SplitRows(self, row, bytes: row * width) }
        private init(_ s: SplitRows, _ row: Int, bytes: Int? = nil) {
            (rowBytes, groups) = (s.rowBytes, s.groups)
            halves = s.halves.advanced(byBytes: bytes ?? row * rowBytes)
            scale = s.scale.advanced(byBytes: row * 4)
            sums = s.sums.advanced(byBytes: row * groups * 4)
            codes = s.codes?.from(row, groups * Ops.tensorLinearTile)
        }
    }

    /// A block's input as split rows, which all its linears share: written
    /// already (`ready`: by the hyper-connection read, whose power of two bounds a row's
    /// length, sqrt of the sum of squares, as well as its values), or by the first that needs them.
    struct InputRows {
        let split: SplitRows
        let ready: Bool
        /// A power of two that suits the rows, if their values have a known bound (`Ops.decodeLinear`; else 0).
        var power: Float = 0
    }

    /// x's split rows if one of `weights` reads them (nil: each linear sees to itself).
    func inputSplit(_ enc: MTLComputeCommandEncoder, _ input: InputRows?, x: BufferSlice, rows: Int,
                    for weights: [GPUTensor?]) throws -> SplitRows? {
        let readers = weights.compactMap { $0 }.filter { usesTensorLinear($0, rows: rows) }
        guard let input, let w = readers.first else { return nil }
        if !input.ready { try encodeSplit(enc, x: x, into: input.split, rows: rows, width: w.shape[1]) }
        return input.split
    }

    /// `linear_one_split`: one output of rows split before.
    func takesOneSplit(_ w: GPUTensor) -> Bool {
        w.shape[0] == 1 && w.shape[1] % Self.tensorLinearTile == 0 && w.int4 == nil && (w.dtype == .bf16 || w.dtype == .f32)
    }
    func linearOne(_ enc: MTLComputeCommandEncoder, _ s: SplitRows, weight w: GPUTensor, out: BufferSlice, rows: Int) throws {
        enc.setComputePipelineState(try weightPipeline("linear_one_split", w))
        for (i, b) in [s.halves, w.slice, out].enumerated() { bind(enc, b, i) }
        set(enc, UInt32(w.shape[1]), index: 3)
        bind(enc, s.scale, 4)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Whether linears over one input all read its split rows, so that
    /// nothing needs it in float32.
    func readsOnlySplit(_ weights: [GPUTensor?], rows: Int) -> Bool {
        weights.allSatisfy { $0.map { usesTensorLinear($0, rows: rows) } ?? true }
    }

    /// Where a call's split rows go (in the model's `tensorScratch`: until the next call).
    func splitRows(rows: Int, inDim: Int) throws -> SplitRows {
        let n = context.tuning.numerics
        return SplitRows(try tensorScratch(bytes: SplitRows.bytes(rows: rows, inDim: inDim, n)), rows: rows, inDim: inDim, n)
    }

    /// x's rows [rows, width], side by side, as halves.
    func encodeSplit(_ enc: MTLComputeCommandEncoder, x: BufferSlice, into s: SplitRows, rows: Int, width: Int) throws {
        let n = UInt32(width)
        try encodeSplit(enc, x: x, into: s, params: LinearParams(rows: UInt32(rows), inDim: n, outDim: n, inStride: n,
                                                                 outStride: n, wStride: n, groupShift: 0))
    }

    /// x's rows as halves.
    func encodeSplit(_ enc: MTLComputeCommandEncoder, x: BufferSlice, into s: SplitRows, params p: LinearParams) throws {
        enc.setComputePipelineState(try pipeline("linear_split_rows"))
        bind(enc, x, 0)
        bind(enc, s.halves, 1)
        bind(enc, s.scale, 2)
        bind(enc, s.sums, 3)
        set(enc, p, index: 4)
        s.codes?.written.rows = 0
        enc.launchFirst(MTLSize(width: Int(p.rows), height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Rows of one sequence, and outputs, from which int4 products take activations in 8 bits.
    static let int8MinRows = 64, int8MinOutputs = 512

    /// Whether products of `rows` rows of `width` values may: by the sequences' class of
    /// rows, as `usesTensorLinear`.
    func takesInt8Rows(_ rows: Int, width: Int) -> Bool {
        context.tuning.numerics.int8Activations && width % 64 == 0 && linearClass(rows: rows).tensorRows >= Self.int8MinRows && context.hasInt8Layout
    }

    /// Whether `tensorProduct` on this weight does.
    func usesInt8(_ w: GPUTensor, rows: Int) -> Bool {
        w.int4?.groupSize == 32 && w.shape[0] >= Self.int8MinOutputs && w.shape[0] % 4 == 0 && takesInt8Rows(rows, width: w.shape[1])
    }

    /// Split rows as codes and their scales (core/linear_int8.metal), once for all who read them.
    func int8Rows(_ enc: MTLComputeCommandEncoder, _ s: SplitRows, rows: Int, width: Int) throws -> (values: BufferSlice, scales: BufferSlice) {
        guard let c = s.codes else { preconditionFailure("split rows without room for codes") }
        if c.written.rows == 0 {
            (c.written.rows, c.written.width) = (rows, width)
            enc.setComputePipelineState(try pipeline("int8_rows"))
            for (i, b) in [s.halves, c.values, c.scales].enumerated() { bind(enc, b, i) }
            set(enc, UInt32(width), index: 3)
            bind(enc, s.scale, 4)
            enc.launchFirst(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        precondition(c.written.rows >= rows && c.written.width == width, "codes of other rows")
        return (c.values, c.scales)
    }

    /// Where a kernel that makes rows for w's product alone writes them: as split rows or, if the product
    /// takes 8 bits, as their codes at once (`kind`; nothing then reads the halves).
    func rowsTarget(_ s: SplitRows, for w: GPUTensor, rows: Int) -> (kind: String, values: BufferSlice, scales: BufferSlice) {
        guard usesInt8(w, rows: rows), let c = s.codes else { return ("split", s.halves, s.scale) }
        (c.written.rows, c.written.width) = (rows, w.shape[1])
        return ("codes", c.values, c.scales)
    }

    /// The product's kernel and its tile's rows. Int4 weights go through the
    /// matrix registers where their layout is known; up to 16 rows take a
    /// lower tile, whose rows get the same bits.
    static func tensorProductKernel(int4: Bool, rows: Int, _ context: MetalContext) -> (name: String, tileRows: Int) {
        guard int4 else { return ("linear_tensor_bf16", tensorLinearTile) }
        guard context.hasLaneLayout else { return ("linear_tensor_int4", tensorLinearTile) }
        return rows <= 16 ? ("linear_lanes_r16_int4", 16) : ("linear_lanes_r32_int4", 32)
    }

    /// Whether an int4 product takes tiles of 64 rows: from enough rows x outputs
    /// to keep the GPU busy with them, by the sequences' class of rows (as `usesTensorLinear`),
    /// since these sum in another order.
    func usesTallTiles(_ w: GPUTensor, rows: Int) -> Bool {
        tensorLinearTallFrom > 0 && w.int4 != nil && linearClass(rows: rows).tensorRows * w.shape[0] >= tensorLinearTallFrom
    }

    /// Whether a BF16 product takes a simdgroup per tile, likewise (`linear_tensor_run`).
    func usesOneRun(_ w: GPUTensor, rows: Int) -> Bool {
        tensorLinearOneRunFrom > 0 && w.int4 == nil && linearClass(rows: rows).tensorRows * w.shape[0] >= tensorLinearOneRunFrom
    }

    /// Split rows times w (`kernel`: for tests). `narrow`: the results in 16 bits (half), which only
    /// products in 8 bits of whole tiles can write.
    func tensorProduct(_ enc: MTLComputeCommandEncoder, _ s: SplitRows, weight w: GPUTensor, out: BufferSlice,
                       params p: LinearParams, kernel chosen: (name: String, tileRows: Int)? = nil, narrow halfOut: Bool = false) throws {
        let rows = Int(p.rows)
        precondition(!halfOut || (chosen == nil && usesInt8(w, rows: rows) && rows >= Self.tensorLinearTile), "no kernel for results in 16 bits")
        if chosen == nil, usesInt8(w, rows: rows) {
            let codes = try int8Rows(enc, s, rows: rows, width: Int(p.inDim)), tile = Self.tensorLinearTile
            let narrow = context.tuning.numerics.linearCodes ? w.int4?.codes : nil            // the weights in 8 bits too
            enc.setComputePipelineState(try pipeline(narrow != nil
                ? (rows < tile ? "linear_codes_short" : halfOut ? "linear_codes_half" : "linear_codes")
                : rows < tile ? "linear_int8_short_int4" : halfOut ? "linear_int8_int4_half" : "linear_int8_int4"))
            bind(enc, codes.values, 0)
            bind(enc, narrow?.codes ?? w.slice, 1)
            bind(enc, out, 2)
            set(enc, p, index: 3)
            if let narrow { bind(enc, narrow.scales, 4) } else { _ = bindScales(enc, w, index: 4) }
            bind(enc, codes.scales, 5)
            let across = 4 * tile                         // a threadgroup's 4 simdgroups: tiles side by side
            return enc.launchThreadgroups(MTLSize(width: (Int(p.outDim) + across - 1) / across, height: (rows + tile - 1) / tile, depth: 1),
                                          threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        let tall = chosen == nil && usesTallTiles(w, rows: rows), run = chosen == nil && usesOneRun(w, rows: rows)
        let kernel = chosen ?? (tall ? (rows < Self.tensorTileRows ? "linear_tall_short_int4" : "linear_tall_int4", Self.tensorTileRows)
            : run ? (rows < Self.tensorLinearTile ? "linear_tensor_run_short_bf16" : "linear_tensor_run_bf16", Self.tensorLinearTile)
            : Self.tensorProductKernel(int4: w.int4 != nil, rows: rows, context))
        enc.setComputePipelineState(try pipeline(kernel.name))
        bind(enc, s.halves, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, p, index: 3)
        _ = bindScales(enc, w, index: 4)
        bind(enc, s.scale, 5)
        bind(enc, s.sums, 6)
        let tile = Self.tensorLinearTile
        enc.launchThreadgroups(MTLSize(width: (Int(p.outDim) + tile - 1) / tile, height: (rows + kernel.tileRows - 1) / kernel.tileRows, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: tall || run ? 32 : 128, height: 1, depth: 1))   // kXLParts, kLLRuns simdgroups
    }
}
