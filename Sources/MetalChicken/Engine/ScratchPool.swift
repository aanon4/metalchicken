import Metal

/// Where a block's scratch gets its buffers: new ones of its own, or a `ScratchPool`'s.
public protocol BufferSource {
    func floatBuffer(count: Int) throws -> MTLBuffer
}
extension MetalContext: BufferSource {}

/// Buffers that the blocks of a step take turns with. A block's scratch means nothing once the block has run, and
/// blocks run one after another, so all of them can use the same memory (Qwen4, chunks of 2048 tokens: 1.35 GB of
/// scratch in ~0.5). Only for what no later block, and no CPU work, reads or writes: a buffer that must outlive its block
/// comes from the context.
///
/// Every block is planned first, then made. Buffers stay whole (no two lie in the same memory), so Metal goes on
/// keeping encoders that use one in order. They may be longer than asked for: do not size work by `length`.
final class ScratchPool {
    private let context: MetalContext
    private let shares: Bool
    private var bytes: [Int] = []                   // largest first
    private(set) var buffers: [MTLBuffer] = []
    private let stub: MTLBuffer

    /// `shares` false (tests): every block gets buffers of its own.
    init(_ context: MetalContext, shares: Bool = true) throws {
        (self.context, self.shares) = (context, shares)
        stub = try context.floatBuffer(count: 1)
    }

    private final class Planner: BufferSource {
        var bytes: [Int] = []
        let stub: MTLBuffer
        init(_ stub: MTLBuffer) { self.stub = stub }
        func floatBuffer(count: Int) -> MTLBuffer { bytes.append(max(count, 1) * 4); return stub }
    }

    private final class Taker: BufferSource {
        var free: [MTLBuffer]                       // smallest first
        init(_ all: [MTLBuffer]) { free = all.reversed() }
        func floatBuffer(count: Int) -> MTLBuffer {
            guard let i = free.firstIndex(where: { $0.length >= max(count, 1) * 4 }) else { preconditionFailure("a block's scratch was not planned") }
            return free.remove(at: i)
        }
    }

    /// Notes what `make` asks for (what it returns is of no use): its k-th largest buffer needs the pool's k-th.
    func plan<T>(_ make: (BufferSource) throws -> T) throws {
        precondition(buffers.isEmpty, "plan every block before making one")
        let p = Planner(stub)
        _ = try make(p)
        for (k, b) in p.bytes.sorted(by: >).enumerated() {
            if k < bytes.count { bytes[k] = max(bytes[k], b) } else { bytes.append(b) }
        }
    }

    /// The block's scratch, in the smallest buffers that hold each: enough are there, as larger ones serve small requests too.
    func make<T>(_ make: (BufferSource) throws -> T) throws -> T {
        guard shares else { return try make(context) }
        if buffers.isEmpty { buffers = try bytes.map { try context.floatBuffer(count: $0 / 4) } }
        return try make(Taker(buffers))
    }
}

extension Batch {
    /// Tests: before every piece of work, fills all that the blocks share with junk, so that anything read there
    /// from an earlier block shows.
    func spoilScratch(_ enc: MTLComputeCommandEncoder) throws {
        guard let junk = scratchJunk else { return }
        for b in scratchPool.buffers {
            for at in stride(from: 0, to: b.length, by: junk.length) {
                try model.ops.copy(enc, BufferSlice(junk), to: BufferSlice(b, offset: at), count: min(junk.length, b.length - at) / 4)
            }
        }
    }
}
