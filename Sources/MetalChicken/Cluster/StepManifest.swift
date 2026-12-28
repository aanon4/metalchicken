import Foundation

/// One engine step, as produced by the scheduler and consumed by the engine
/// on every node (in a cluster, ingress sends the same manifest to all nodes).
/// Requests appear in a fixed order; that order defines token rows.
///
/// Plain data (Codable): what to run, how to sample, which requests start
/// and end. Engine state (sessions, buffers) never appears in it; a node
/// whose state disagrees with a manifest refuses it.
public struct StepManifest: Sendable, Equatable, Codable {
    public struct Entry: Sendable, Equatable, Codable {
        public enum Logits: String, Sendable, Codable { case none, last, all }

        /// How to sample an entry's last rows (on the GPU).
        public struct Sample: Sendable, Equatable, Codable {
            /// nil: greedy.
            public var params: SamplingParams?
            /// Log-probabilities with this many alternatives (nil: none).
            public var logprobs: Int?
            /// Allowed token ids per sampled row (one bit each; nil: all),
            /// or empty for none (`TokenConstraint`).
            public var masks: [[UInt32]?]

            public init(params: SamplingParams? = nil, logprobs: Int? = nil, masks: [[UInt32]?] = []) {
                self.params = params
                self.logprobs = logprobs
                self.masks = masks
            }
        }

        public let requestID: Int
        public let tokens: [Int]
        /// Position of the first token; must equal the request's cached length.
        public let startPosition: Int
        /// Logits returned to the caller (`Session.run`, `Batch.run`).
        public let logits: Logits
        /// Sample a token after the last row (`StepRunner`): nil: none.
        public var sample: Sample?
        /// tokens = [last, draft] or [last, draft, second draft]: every row
        /// sampled; the engine keeps each draft while the sample before it
        /// equals it (then the next sample follows), and rolls the request
        /// back to after the last token kept.
        public var verify: Bool
        /// Return the MTP head's draft of the token after the last one kept.
        public var draft: Bool
        /// With `draft` or `verify`: also a draft of the token after that
        /// one.
        public var secondDraft: Bool
        /// ... only if the head gives the first at least this probability.
        public var secondDraftFrom: Double
        /// The token after `tokens`, when the caller knows it (a prompt's
        /// next chunk): the MTP head's input for the last row.
        public var next: Int?
        /// Save the sequence's state after this entry in the prefix cache,
        /// keyed by its tokens so far and `next` (an unsampled entry ending
        /// at a chunk boundary).
        public var snapshot: Bool

        public init(requestID: Int, tokens: [Int], startPosition: Int, logits: Logits = .last,
                    sample: Sample? = nil, verify: Bool = false, draft: Bool = false, next: Int? = nil,
                    snapshot: Bool = false, secondDraft: Bool = false, secondDraftFrom: Double = 0) {
            self.secondDraftFrom = secondDraftFrom
            self.secondDraft = secondDraft
            self.requestID = requestID
            self.tokens = tokens
            self.startPosition = startPosition
            self.logits = logits
            self.sample = sample
            self.verify = verify
            self.draft = draft
            self.next = next
            self.snapshot = snapshot
        }

        public var positions: Range<Int> { startPosition..<(startPosition + tokens.count) }

        enum CodingKeys: String, CodingKey { case requestID, tokens, startPosition, logits, sample, verify, draft, next, snapshot, secondDraft, secondDraftFrom }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            requestID = try c.decode(Int.self, forKey: .requestID)
            tokens = try c.decode([Int].self, forKey: .tokens)
            startPosition = try c.decode(Int.self, forKey: .startPosition)
            logits = try c.decode(Logits.self, forKey: .logits)
            sample = try c.decodeIfPresent(Sample.self, forKey: .sample)
            verify = try c.decodeIfPresent(Bool.self, forKey: .verify) ?? false
            draft = try c.decodeIfPresent(Bool.self, forKey: .draft) ?? false
            next = try c.decodeIfPresent(Int.self, forKey: .next)
            snapshot = try c.decodeIfPresent(Bool.self, forKey: .snapshot) ?? false
            secondDraft = try c.decodeIfPresent(Bool.self, forKey: .secondDraft) ?? false
            secondDraftFrom = try c.decodeIfPresent(Double.self, forKey: .secondDraftFrom) ?? 0
        }
    }

    /// A request beginning: a fresh session, or one restored from the
    /// prefix cache to the state after `prefix.dropLast()` (`prefix` is a
    /// key from `StepRunner.cachedPrefix`; a restore that fails starts
    /// empty: see `StepRunner.position(of:)`), or (`resume`) a paused
    /// request continuing where it was paused.
    public struct Start: Sendable, Equatable, Codable {
        public let requestID: Int
        public let prefix: [Int]
        public let resume: Bool
        public init(requestID: Int, prefix: [Int] = [], resume: Bool = false) {
            self.requestID = requestID
            self.prefix = prefix
            self.resume = resume
        }
        enum CodingKeys: String, CodingKey { case requestID, prefix, resume }
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            requestID = try c.decode(Int.self, forKey: .requestID)
            prefix = try c.decodeIfPresent([Int].self, forKey: .prefix) ?? []
            resume = try c.decodeIfPresent(Bool.self, forKey: .resume) ?? false
        }
    }

    public let step: Int
    public let entries: [Entry]
    /// Requests that begin here (before the entries run; `StepRunner.reserve`
    /// made room for each).
    public var starts: [Start]
    /// Requests that end here (before the entries run): their sessions
    /// (or paused states) are freed.
    public var releases: [Int]
    /// Running requests paused here (after releases, before starts): their
    /// state is saved and their sessions freed, until a start resumes them.
    public var pauses: [Int]

    public init(step: Int, entries: [Entry], starts: [Start] = [], releases: [Int] = [], pauses: [Int] = []) {
        self.step = step
        self.entries = entries
        self.starts = starts
        self.releases = releases
        self.pauses = pauses
    }

    public var tokenCount: Int { entries.reduce(0) { $0 + $1.tokens.count } }

    enum CodingKeys: String, CodingKey { case step, entries, starts, releases, pauses }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        step = try c.decode(Int.self, forKey: .step)
        entries = try c.decode([Entry].self, forKey: .entries)
        starts = try c.decodeIfPresent([Start].self, forKey: .starts) ?? []
        releases = try c.decodeIfPresent([Int].self, forKey: .releases) ?? []
        pauses = try c.decodeIfPresent([Int].self, forKey: .pauses) ?? []
    }
}

/// A request id alone starts a fresh session.
extension StepManifest.Start: ExpressibleByIntegerLiteral {
    public init(integerLiteral id: Int) { self.init(requestID: id) }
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
