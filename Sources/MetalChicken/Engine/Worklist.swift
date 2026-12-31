import Metal

/// moe/worklist.metal's parameters.
struct WorklistParams {
    var tokens, topK, experts, shared, gateUpTilesX, downTilesX, tileRows: UInt32

    /// Launches: threadgroups and threads.
    var bits: (Int, Int) { ((Int(tokens) + 31) / 32, 128) }
    var tiles: (Int, Int) { (1, max(256, (Int(experts) + 31) / 32 * 32)) }     // a thread per expert
    var slots: (Int, Int) { (Int(experts + shared), 32) }
}

extension MoEFFN {
    /// Every expert's slots, its tiles and the tile kernels' sizes from `indices`.
    func worklistSteps(_ enc: MTLComputeCommandEncoder, _ ops: Ops, _ p: WorklistParams, scratch s: MoEScratch) -> [LaunchStep] {
        [("moe_worklist_bits", [s.indices, s.slotBits], p.bits),
         ("moe_worklist_tiles", [s.slotBits, s.slotRanges, s.tiles, s.dispatchArgs], p.tiles),
         ("moe_worklist_slots", [s.slotBits, s.slotRanges, s.indices, s.slotList, s.slotRow], p.slots)].map { name, buffers, size in {
            enc.setComputePipelineState(try ops.pipeline(name))
            for (i, b) in buffers.enumerated() { ops.bind(enc, BufferSlice(b), i) }
            ops.set(enc, p, index: buffers.count)
            enc.launchThreadgroups(MTLSize(width: size.0, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: size.1, height: 1, depth: 1))
        } }
    }
}
