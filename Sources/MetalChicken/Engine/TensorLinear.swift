import Metal

/// Prefill linears on the GPU's neural accelerators (core/linear_tensor.metal).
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
    /// call's parameters as the other linear kernels take them.
    func tensorLinear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                      params p: LinearParams) throws {
        let rows = Int(p.rows), inDim = Int(p.inDim)
        let held = max(rows, Self.tensorLinearTile)      // a tile reads whole, whatever is past the rows
        let splitBytes = held * inDim * 4, scaleBytes = held * 4
        let scratch = try tensorScratch(bytes: splitBytes + scaleBytes + held * (inDim / Self.tensorLinearTile) * 4)
        let split = BufferSlice(scratch), scale = split.advanced(byBytes: splitBytes)
        let sums = scale.advanced(byBytes: scaleBytes)
        enc.setComputePipelineState(try pipeline("linear_split_rows"))
        bind(enc, x, 0)
        bind(enc, split, 1)
        bind(enc, scale, 2)
        bind(enc, sums, 3)
        set(enc, p, index: 4)
        enc.launchFirst(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.setComputePipelineState(try weightPipeline("linear_tensor", w))
        bind(enc, split, 0)
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, p, index: 3)
        _ = bindScales(enc, w, index: 4)
        bind(enc, scale, 5)
        bind(enc, sums, 6)
        let tile = Self.tensorLinearTile
        enc.launchThreadgroups(MTLSize(width: (Int(p.outDim) + tile - 1) / tile, height: (rows + tile - 1) / tile, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))   // kXLParts simdgroups
    }
}
