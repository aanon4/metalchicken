import Foundation

/// One engine step, as produced by the scheduler and consumed by the engine
/// on every node (in a cluster, ingress sends the same manifest to all nodes).
/// Requests appear in a fixed order; that order defines token rows.
public struct StepManifest: Sendable, Equatable, Codable {
    public struct Entry: Sendable, Equatable, Codable {
        public enum Logits: String, Sendable, Codable { case none, last, all }
        public let requestID: Int
        public let tokens: [Int]
        /// Position of the first token; must equal the request's cached length.
        public let startPosition: Int
        public let logits: Logits

        public init(requestID: Int, tokens: [Int], startPosition: Int, logits: Logits = .last) {
            self.requestID = requestID
            self.tokens = tokens
            self.startPosition = startPosition
            self.logits = logits
        }

        public var positions: Range<Int> { startPosition..<(startPosition + tokens.count) }
    }

    public let step: Int
    public let entries: [Entry]

    public init(step: Int, entries: [Entry]) {
        self.step = step
        self.entries = entries
    }

    public var tokenCount: Int { entries.reduce(0) { $0 + $1.tokens.count } }
}

public enum ManifestError: Error, CustomStringConvertible, Equatable {
    case empty
    case unsupported(String)
    case wrongRequest(expected: Int, got: Int)
    case positionMismatch(requestID: Int, cached: Int, manifest: Int)

    public var description: String {
        switch self {
        case .empty: "manifest has no tokens"
        case .unsupported(let m): "manifest not supported yet: \(m)"
        case .wrongRequest(let e, let g): "manifest is for request \(g), session holds request \(e)"
        case .positionMismatch(let r, let c, let m):
            "request \(r): manifest starts at position \(m) but \(c) tokens are cached"
        }
    }
}
