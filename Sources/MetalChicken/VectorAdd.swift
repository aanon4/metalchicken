import Metal

/// Milestone-1 smoke test: runs the trivial `vector_add` kernel.
public func gpuVectorAdd(_ a: [Float], _ b: [Float], context: MetalContext) throws -> [Float] {
    precondition(a.count == b.count, "inputs must have equal length")
    let n = a.count
    if n == 0 { return [] }
    let bytes = n * MemoryLayout<Float>.stride
    let device = context.device

    guard let bufA = device.makeBuffer(bytes: a, length: bytes, options: .storageModeShared),
          let bufB = device.makeBuffer(bytes: b, length: bytes, options: .storageModeShared),
          let bufOut = device.makeBuffer(length: bytes, options: .storageModeShared)
    else { throw MetalChickenError.bufferAllocationFailed(bytes) }

    let pipeline = try context.pipeline(file: "basic", function: "vector_add")
    guard let cmd = context.queue.makeCommandBuffer(),
          let enc = cmd.makeComputeCommandEncoder()
    else { throw MetalChickenError.commandBufferFailed("could not create command buffer/encoder") }

    var count = UInt32(n)
    enc.setComputePipelineState(pipeline)
    enc.setBuffer(bufA, offset: 0, index: 0)
    enc.setBuffer(bufB, offset: 0, index: 1)
    enc.setBuffer(bufOut, offset: 0, index: 2)
    enc.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 3)
    let tg = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
    enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    if let error = cmd.error {
        throw MetalChickenError.commandBufferFailed(error.localizedDescription)
    }
    let ptr = bufOut.contents().bindMemory(to: Float.self, capacity: n)
    return Array(UnsafeBufferPointer(start: ptr, count: n))
}
