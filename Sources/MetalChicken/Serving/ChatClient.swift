import Foundation

/// One exchange of a chat: what the user wrote and the model's reply so far.
public struct ChatTurn: Identifiable, Equatable, Sendable {
    public enum State: Equatable, Sendable {
        case running, done
        /// The context (or token limit) was full before the reply ended.
        case full
        case stopped
        case failed(String)
    }
    public let id: UUID
    public let user: String
    public var reasoning = ""
    public var answer = ""
    /// Tokens of the reasoning so far, as the server counts them.
    public private(set) var thinkingTokens = 0
    public var state = State.running
    public let asked: Date
    /// When the answer began, or the reply ended without one.
    public private(set) var answered: Date?

    public init(user: String, at now: Date = Date()) { id = UUID(); self.user = user; asked = now }

    /// Seconds from the question to the answer (so far).
    public func wait(until now: Date = Date()) -> TimeInterval { max(0, (answered ?? now).timeIntervalSince(asked)) }

    public mutating func end(_ s: State, at now: Date = Date()) {
        state = s
        answered = answered ?? now
    }

    public mutating func add(_ e: ChatClient.Event, at now: Date = Date()) {
        switch e {
        case .thinkingTokens(let n): thinkingTokens = n
        case .reasoning(let s): reasoning += s
        case .content(let s): (answer, answered) = (answer + s, answered ?? now)
        case .finished(let why): end(why == "length" ? .full : .done, at: now)
        }
    }

    /// The request's messages for a chat: every turn with an answer, and the
    /// last one's question. Turns without an answer (failed, or stopped while
    /// thinking) are left out with their question: templates may refuse two
    /// user messages in a row.
    public static func messages(_ turns: [ChatTurn]) -> [[String: String]] {
        var out: [[String: String]] = []
        for (i, t) in turns.enumerated() {
            let last = i == turns.count - 1
            guard last || !t.answer.isEmpty else { continue }
            out.append(["role": "user", "content": t.user])
            guard !last else { break }
            var reply = ["role": "assistant", "content": t.answer]
            if !t.reasoning.isEmpty { reply["reasoning_content"] = t.reasoning }
            out.append(reply)
        }
        return out
    }
}

/// Streams replies from `CompletionServer`'s /v1/chat/completions: for front
/// ends that talk to the model a helper serves.
public struct ChatClient: Sendable {
    public enum Event: Equatable, Sendable {
        case reasoning(String), content(String)
        /// How many tokens of reasoning there are so far.
        case thinkingTokens(Int)
        /// The reply ended: "stop", "length", ...
        case finished(String)
    }

    public struct Failure: Error, LocalizedError, Equatable {
        public let message: String
        public var errorDescription: String? { message }
    }

    /// The API's base, ".../v1".
    public let endpoint: URL
    public var temperature = 0.7
    public var topP = 0.95

    public init(endpoint: URL) { self.endpoint = endpoint }

    /// The first token may take long (weights being locked again, a long
    /// prompt, other requests first): no short timeout.
    private static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 3600
        return URLSession(configuration: c)
    }()

    /// The reply to `messages`, with the chat template's variables `template`
    /// (`ThinkingMode.set`); ending the iteration (or cancelling its task)
    /// closes the connection, which cancels the request.
    public func reply(to messages: [[String: String]], template: [String: ModelOption.Value] = [:]) -> AsyncThrowingStream<Event, Error> {
        AsyncThrowingStream { out in
            let task = Task {
                do {
                    var r = URLRequest(url: endpoint.appendingPathComponent("chat/completions"))
                    r.httpMethod = "POST"
                    r.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    var body: [String: Any] = ["messages": messages, "stream": true, "temperature": temperature, "top_p": topP,
                                               "stream_options": ["continuous_usage_stats": true]]
                    if !template.isEmpty { body["chat_template_kwargs"] = template.mapValues(\.json) }
                    r.httpBody = try JSONSerialization.data(withJSONObject: body)
                    let (bytes, response) = try await Self.session.bytes(for: r)
                    guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                        var body = Data()
                        for try await b in bytes { body.append(b) }
                        throw Failure(message: Self.error(in: body) ?? "The server refused the request.")
                    }
                    var ended = false
                    for try await line in bytes.lines where line.hasPrefix("data: ") {
                        let data = Data(line.dropFirst("data: ".count).utf8)
                        if let m = Self.error(in: data) { throw Failure(message: m) }
                        for e in Self.events(in: data) {
                            if case .finished = e { ended = true }
                            out.yield(e)
                        }
                    }
                    // E.g. the model was unloaded or switched.
                    guard ended else { throw Failure(message: "The model stopped before the reply was finished.") }
                    out.finish()
                } catch { out.finish(throwing: error) }
            }
            out.onTermination = { _ in task.cancel() }
        }
    }

    static func error(in data: Data) -> String? {
        let o = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        return (o?["error"] as? [String: Any])?["message"] as? String
    }

    /// The events of one chat.completion.chunk.
    static func events(in data: Data) -> [Event] {
        guard let o = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let c = (o["choices"] as? [[String: Any]])?.first else { return [] }
        let delta = c["delta"] as? [String: Any] ?? [:]
        var out: [Event] = []
        let details = (o["usage"] as? [String: Any])?["completion_tokens_details"] as? [String: Any]
        if let n = details?["reasoning_tokens"] as? Int, n > 0 { out.append(.thinkingTokens(n)) }
        if let s = delta["reasoning_content"] as? String, !s.isEmpty { out.append(.reasoning(s)) }
        if let s = delta["content"] as? String, !s.isEmpty { out.append(.content(s)) }
        if let f = c["finish_reason"] as? String { out.append(.finished(f)) }
        return out
    }
}
