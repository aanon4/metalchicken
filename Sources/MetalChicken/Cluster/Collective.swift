import Foundation
import Metal

/// Cross-node operations. The engine calls these at sync points, when the GPU
/// work producing the data has completed. Implementations must combine in a
/// fixed order (rank order) so every node gets bit-identical results.
public protocol Collective: AnyObject, Sendable {
    var rank: Int { get }
    var worldSize: Int { get }
    /// Element-wise sum of `count` floats at `slice` across all ranks; the
    /// result replaces `slice` on every rank.
    func allReduceSum(_ slice: BufferSlice, count: Int) throws
}

public enum CollectiveError: Error, CustomStringConvertible {
    case timeout(rank: Int, seconds: Double)
    public var description: String {
        switch self {
        case .timeout(let r, let s): "rank \(r): collective timed out after \(s) s waiting for other ranks"
        }
    }
}

/// Single machine: identity.
public final class LocalCollective: Collective, @unchecked Sendable {
    public init() {}
    public var rank: Int { 0 }
    public var worldSize: Int { 1 }
    public func allReduceSum(_ slice: BufferSlice, count: Int) throws {}
}

/// N ranks inside one process, used to test partitioned execution without a
/// cluster. Each rank must run on its own thread (ranks block on each other).
/// Data goes through CPU memory. A rank that waits longer than `timeout` for
/// the others throws, so a missing rank fails fast instead of hanging.
public final class InProcessGroup: @unchecked Sendable {
    public let worldSize: Int
    public let timeout: Double
    private var slots: [[Float]]
    private let condition = NSCondition()
    private var arrived = 0
    private var generation = 0
    private var broken = false

    public init(worldSize: Int, timeout: Double = 30) {
        precondition(worldSize >= 1)
        self.worldSize = worldSize
        self.timeout = timeout
        slots = Array(repeating: [], count: worldSize)
    }

    public func collective(rank: Int) -> Collective { Member(group: self, rank: rank) }

    /// Blocks until all ranks arrive. Once any rank times out the group is
    /// broken and every later wait throws immediately.
    func barrier(rank: Int) throws {
        condition.lock()
        defer { condition.unlock() }
        if broken { throw CollectiveError.timeout(rank: rank, seconds: timeout) }
        let gen = generation
        arrived += 1
        if arrived == worldSize {
            arrived = 0
            generation += 1
            condition.broadcast()
            return
        }
        let deadline = Date(timeIntervalSinceNow: timeout)
        while gen == generation && !broken {
            if !condition.wait(until: deadline) { broken = true; condition.broadcast() }
        }
        if gen == generation { throw CollectiveError.timeout(rank: rank, seconds: timeout) }
    }

    func allReduceSum(rank: Int, _ slice: BufferSlice, count: Int) throws {
        let p = (slice.buffer.contents() + slice.offset).bindMemory(to: Float.self, capacity: count)
        let mine = Array(UnsafeBufferPointer(start: p, count: count))
        // Ranks write their slots concurrently: under the lock (writing
        // elements of one array from several threads is a data race, found
        // by the thread sanitizer). The reads below follow the barrier.
        condition.lock()
        slots[rank] = mine
        condition.unlock()
        try barrier(rank: rank)
        // Every rank sums in rank order: identical bits everywhere.
        var sum = slots[0]
        precondition(slots.allSatisfy { $0.count == count }, "all-reduce size mismatch across ranks")
        for r in 1..<worldSize {
            let s = slots[r]
            for i in 0..<count { sum[i] += s[i] }
        }
        sum.withUnsafeBufferPointer { p.update(from: $0.baseAddress!, count: count) }
        try barrier(rank: rank)   // nobody refills a slot before everyone has read it
    }

    final class Member: Collective, @unchecked Sendable {
        let group: InProcessGroup
        let rank: Int
        init(group: InProcessGroup, rank: Int) { self.group = group; self.rank = rank }
        var worldSize: Int { group.worldSize }
        func allReduceSum(_ slice: BufferSlice, count: Int) throws { try group.allReduceSum(rank: rank, slice, count: count) }
    }
}
