import Foundation

// The interface between front ends (the HTTP server, later a GUI or a
// cluster ingress) and generation: requests and events in token ids.
// Text, chat templates, stop strings, reasoning and tool calls stay on the
// front end's side; models, sessions and kernels on the backend's.

/// Why a request finished.
public enum FinishReason: Sendable, Hashable {
    /// Generated a stop token (the last token delivered), or its
    /// constraint allows nothing more.
    case stop
    /// Generated maxNewTokens tokens.
    case length
    case cancelled
    /// The Mac has no memory for a longer sequence, and pausing others did not help.
    case outOfMemory
}

/// What a backend reports, from its stepping thread.
public enum GenerationEvent: Sendable, Equatable {
    /// A generated token, with its log-probabilities if the request asked.
    case token(request: Int, token: Int, logprobs: TokenLogprobs? = nil)
    case finished(request: Int, reason: FinishReason)
}

/// Limits a request's tokens (constrained decoding): the backend samples
/// only tokens the current mask allows and advances the constraint with
/// each token it emits. Masks have one bit per token id (bit i % 32 of
/// word i / 32) over the backend's `vocabularySize`, and must treat the
/// request's stop tokens as the request does (allowed only where it may
/// end). A mask with no bit set ends the request (.stop).
///
/// Used by one thread at a time (the backend's stepping thread), and
/// never concurrently with itself. `GrammarMatcher` is one.
public protocol TokenConstraint: AnyObject {
    /// Tokens allowed next.
    func mask() -> [UInt32]
    /// Tokens allowed after `token` (nil: `token` is not allowed now); the
    /// state does not change (speculative verify rows).
    func mask(after token: Int) -> [UInt32]?
    /// Whether `token` is allowed next.
    func allows(_ token: Int) -> Bool
    /// Advances by `token`; false (state unchanged) if it is not allowed.
    func accept(_ token: Int) -> Bool
}

/// One request, in token ids.
public struct GenerationRequest: @unchecked Sendable {   // constraint: handed over, then used by the backend only
    public var prompt: [Int]
    public var maxNewTokens: Int
    /// nil: greedy.
    public var sampling: SamplingParams?
    /// Also stop at the model's end-of-sequence tokens (`eosTokenIDs`).
    public var stopAtEOS: Bool
    public var stopTokens: Set<Int>
    /// Log-probabilities with this many alternatives
    /// (0...TokenLogprobs.maxTop; nil: none).
    public var logprobs: Int?
    public var constraint: (any TokenConstraint)?
    /// Lower runs first (backends that pause requests for better ones).
    public var priority: Int
    /// Where the prompt's lead-in to the reply starts (a token index; chat
    /// templates: "<|im_start|>assistant..."): a later prompt that continues
    /// the conversation repeats the tokens before it, whatever it makes of the
    /// reply. A backend that saves states saves one there. nil: not known.
    public var replyStart: Int?

    public init(prompt: [Int], maxNewTokens: Int, sampling: SamplingParams? = nil, stopAtEOS: Bool = true,
                stopTokens: Set<Int> = [], logprobs: Int? = nil, constraint: (any TokenConstraint)? = nil,
                priority: Int = 0, replyStart: Int? = nil) {
        self.replyStart = replyStart
        self.priority = priority
        self.prompt = prompt
        self.maxNewTokens = maxNewTokens
        self.sampling = sampling
        self.stopAtEOS = stopAtEOS
        self.stopTokens = stopTokens
        self.logprobs = logprobs
        self.constraint = constraint
    }
}

/// What a front end needs from generation. `Scheduler` is the local
/// backend. Events go to the handler the backend was made with.
public protocol GenerationBackend: AnyObject, Sendable {
    /// Token ids are 0..<vocabularySize (masks cover them all).
    var vocabularySize: Int { get }
    /// Most tokens in a request (prompt + generated - 1).
    var maxContext: Int { get }
    var eosTokenIDs: [Int] { get }
    /// Queues a request (any thread); returns its id. Throws
    /// `EngineError.contextFull` if it cannot fit.
    func submit(_ request: GenerationRequest) throws -> Int
    /// Cancels a request at the next step (any thread); it then finishes
    /// with .cancelled.
    func cancel(_ id: Int)
    /// Requests waiting and running (any thread).
    var counts: (waiting: Int, running: Int) { get }
    /// Runs one step (one thread); false when there was no work.
    @discardableResult func step() throws -> Bool
}
