import Metal

/// Prefill linears on the GPU's neural accelerators (core/linear_tensor.metal;
/// int4 weights: core/linear_lanes.metal).
extension Ops {
    /// kXLTile in core/linear_tensor.metal: a threadgroup's rows and outputs.
    static let tensorLinearTile = 32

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

    /// Split rows: the halves, each row's power of two and its groups' sums.
    struct SplitRows {
        let halves, scale, sums: BufferSlice

        /// A tile reads whole, whatever is past the rows.
        private static func held(_ rows: Int) -> Int { max(rows, Ops.tensorLinearTile) }
        static func bytes(rows: Int, inDim: Int) -> Int { held(rows) * (inDim * 4 + 4 + inDim / Ops.tensorLinearTile * 4) }

        init(_ buffer: MTLBuffer, rows: Int, inDim: Int) {
            halves = BufferSlice(buffer)
            scale = halves.advanced(byBytes: Self.held(rows) * inDim * 4)
            sums = scale.advanced(byBytes: Self.held(rows) * 4)
        }
    }

    /// Where a call's split rows go (in the model's `tensorScratch`: until the next call).
    func splitRows(rows: Int, inDim: Int) throws -> SplitRows {
        SplitRows(try tensorScratch(bytes: SplitRows.bytes(rows: rows, inDim: inDim)), rows: rows, inDim: inDim)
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
        enc.launchFirst(MTLSize(width: Int(p.rows), height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// The product's kernel and its tile's rows. Int4 weights go through the
    /// matrix registers where their layout is known; up to 16 rows take a
    /// lower tile, whose rows get the same bits.
    static func tensorProductKernel(int4: Bool, rows: Int, _ context: MetalContext) -> (name: String, tileRows: Int) {
        guard int4 else { return ("linear_tensor_bf16", tensorLinearTile) }
        guard context.hasLaneLayout else { return ("linear_tensor_int4", tensorLinearTile) }
        return rows <= 16 ? ("linear_lanes_r16_int4", 16) : ("linear_lanes_r32_int4", 32)
    }

    /// Split rows times w (`kernel`: for tests).
    func tensorProduct(_ enc: MTLComputeCommandEncoder, _ s: SplitRows, weight w: GPUTensor, out: BufferSlice,
                       params p: LinearParams, kernel chosen: (name: String, tileRows: Int)? = nil) throws {
        let rows = Int(p.rows)
        let kernel = chosen ?? Self.tensorProductKernel(int4: w.int4 != nil, rows: rows, context)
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
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))   // kXLParts, kLLRuns simdgroups
    }
}
