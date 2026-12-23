import Foundation

/// What this node computes. Every unit of work belongs to exactly one node, so
/// the element-wise sum of all nodes' partial outputs is the full result
/// (Layout A: KV replicated on every node, two all-reduces per layer). A
/// single machine owns everything.
///
/// Across `worldSize` nodes:
/// - attention heads, dense-FFN and shared-expert intermediate units are split
///   into contiguous, balanced ranges;
/// - routed experts are not split: each expert lives whole on one node, the
///   experts being divided into contiguous ranges.
public struct PartitionPlan: Sendable, Equatable, CustomStringConvertible {
    public let rank: Int
    public let worldSize: Int

    public init(rank: Int, worldSize: Int) {
        precondition(worldSize >= 1 && rank >= 0 && rank < worldSize, "rank \(rank) out of range for \(worldSize)")
        self.rank = rank
        self.worldSize = worldSize
    }

    /// The single-machine plan: owns everything.
    public static let single = PartitionPlan(rank: 0, worldSize: 1)

    /// All ranks of a group, in rank order.
    public static func group(worldSize: Int) -> [PartitionPlan] {
        (0..<worldSize).map { PartitionPlan(rank: $0, worldSize: worldSize) }
    }

    /// Contiguous, balanced split of 0..<n into `ways` parts. Parts may be
    /// empty when n < ways.
    public static func split(_ n: Int, ways: Int, part: Int) -> Range<Int> {
        (n * part / ways)..<(n * (part + 1) / ways)
    }

    /// Owned attention heads.
    public func heads(_ numHeads: Int) -> Range<Int> { Self.split(numHeads, ways: worldSize, part: rank) }

    /// Owned slice of a dense-FFN or shared-expert intermediate dimension.
    public func intermediate(_ size: Int) -> Range<Int> { Self.split(size, ways: worldSize, part: rank) }

    /// Owned routed experts (each whole).
    public func experts(_ numExperts: Int) -> Range<Int> { Self.split(numExperts, ways: worldSize, part: rank) }

    public var description: String { "rank \(rank)/\(worldSize)" }
}
