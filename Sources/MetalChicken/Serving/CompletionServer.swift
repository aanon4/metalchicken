import Foundation
import Network

/// A local HTTP server for text completions, OpenAI-style, in front of a
/// `GenerationBackend` (a local `Scheduler`, or anything speaking token
/// ids): text, templates, stop strings, reasoning, tool calls and grammars
/// stay here.
///
/// - `POST /v1/completions` with `prompt` (text, or an array of token ids),
///   `max_tokens` (default 16), `stream` (server-sent events, ending with
///   `data: [DONE]`), `temperature` (default 1, as OpenAI; 0: greedy),
///   `top_p`, `top_k` (0 or -1: off), `seed` (random if absent; sampled
///   responses report it), `stop` (a string or up to 16, matched on the
///   text and cut from it; streams hold back text that may start one) and
///   `ignore_eos`, `logprobs` (0-20 alternatives: OpenAI's legacy
///   tokens / token_logprobs / top_logprobs / text_offset). `n` or
///   `best_of` above 1, `echo` and `suffix` are refused rather than
///   ignored. Text prompts get the model's BOS token, as `metalchicken
///   generate`.
/// - `POST /v1/chat/completions` (with a chat template: see
///   `ChatTemplate`): `messages` (text content: a string or text parts;
///   tools, tool calls and tool messages are refused for now),
///   `max_completion_tokens` or `max_tokens` (default: the rest of the
///   context), the sampling fields and `stop` as above (stop strings apply
///   to the content), `reasoning_effort`, `enable_thinking` and
///   `chat_template_kwargs` (passed to the template), `logprobs` and
///   `top_logprobs` (0-20; `logprobs.content`: the content's tokens).
///   Reasoning (from `<think>` to `</think>`, or from a prompt ending in
///   `<think>`) comes back as `reasoning_content`, streamed as its own
///   deltas. `stream_options` {"continuous_usage_stats": true} (vLLM's
///   name) puts the token counts so far into every chunk as `usage`.
/// - Log-probabilities are the raw model's (log softmax of the logits:
///   no temperature or filters), for the tokens whose text the response
///   holds (not reasoning, tool calls or a final stop token); -inf is
///   sent as -9999. Streamed chunks carry those of the tokens their text
///   completes.
/// - `GET /v1/models` lists the one model.
///
/// One request per connection (`Connection: close`). A client that
/// disconnects cancels its request. `run()` drives the backend on the
/// calling thread.
public final class CompletionServer: @unchecked Sendable {
    public struct Config: Sendable {
        /// Address to listen on; the default accepts local connections only.
        public var host: String
        /// 0: any free port (see `port` after `start()`).
        public var port: UInt16
        /// The model's name in responses.
        public var modelName: String

        public init(host: String = "127.0.0.1", port: UInt16 = 8080, modelName: String) {
            self.host = host
            self.port = port
            self.modelName = modelName
        }
    }

    public let config: Config
    /// Where requests go (token ids in, events out).
    public let backend: any GenerationBackend
    public let tokenizer: any Tokenizer
    /// nil: /v1/chat/completions answers 404.
    public let chatTemplate: ChatTemplate?
    /// How chat responses divide into reasoning, content and tool calls.
    let output: ChatOutputFormat
    /// The port listened on, once `start()` returns.
    public private(set) var port: UInt16 = 0
    /// One line per finished request, and server errors.
    public var log: (@Sendable (String) -> Void)?

    private let router: Router
    private var listener: NWListener?
    private let wakeup = NSCondition()
    private var stopping = false              // guarded by wakeup
    private var nextCompletion = 0            // guarded by router.lock
    /// The tokens as bytes, for grammars: built on the first constrained request.
    private var vocabulary: TokenVocabulary?  // guarded by router.lock

    /// Requests finished so far, by reason.
    public var finishedCounts: [FinishReason: Int] {
        router.lock.lock(); defer { router.lock.unlock() }
        return router.finished
    }

    /// A server over the backend `makeBackend` returns, given the handler
    /// its events must go to.
    public init(backend makeBackend: (@escaping (GenerationEvent) -> Void) throws -> any GenerationBackend,
                tokenizer: any Tokenizer, chatTemplate: ChatTemplate? = nil, config: Config) throws {
        self.config = config
        self.tokenizer = tokenizer
        self.chatTemplate = chatTemplate
        output = ChatOutputFormat(tokenizer: tokenizer, template: chatTemplate)
        let router = Router()
        self.router = router
        backend = try makeBackend(router.deliver)
    }

    /// A server over a local `Scheduler` for `model`.
    public convenience init(model: Model, tokenizer: any Tokenizer, chatTemplate: ChatTemplate? = nil,
                            config: Config, scheduler: Scheduler.Config) throws {
        try self.init(backend: { try Scheduler(model: model, config: scheduler, onEvent: $0) },
                      tokenizer: tokenizer, chatTemplate: chatTemplate, config: config)
    }

    /// Starts listening (returns once the port is open).
    public func start() throws {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        guard let port = NWEndpoint.Port(rawValue: config.port) else { throw ServerError.badAddress(config.host) }
        params.requiredLocalEndpoint = .hostPort(host: NWEndpoint.Host(config.host), port: port)
        let listener = try NWListener(using: params)
        let ready = DispatchSemaphore(value: 0)
        let failure = Locked<Error?>(nil)
        listener.stateUpdateHandler = { state in
            switch state {
            case .ready: ready.signal()
            case .failed(let e), .waiting(let e):
                failure.set(e)
                ready.signal()
            default: break
            }
        }
        listener.newConnectionHandler = { [weak self] conn in
            guard let self else { conn.cancel(); return }
            Connection(conn, server: self).start()
        }
        listener.start(queue: DispatchQueue(label: "chicken.listener"))
        guard ready.wait(timeout: .now() + 10) == .success else {
            listener.cancel()
            throw ServerError.listenFailed("timed out")
        }
        if let e = failure.get() {
            listener.cancel()
            throw ServerError.listenFailed("\(e)")
        }
        self.port = listener.port?.rawValue ?? config.port
        self.listener = listener
    }

    /// Runs backend steps until `stop()`, sleeping while there is no work.
    /// If a step throws, every open request gets an error, the listener
    /// stops and the error is rethrown.
    public func run() throws {
        var active = false
        while true {
            wakeup.lock()
            if active && !stopping && backend.counts == (0, 0) {
                wakeup.unlock()
                active = false
                _ = onActivity?(false)
                continue
            }
            while !stopping && backend.counts == (0, 0) { wakeup.wait() }
            let stop = stopping
            wakeup.unlock()
            if stop { return }
            if !active {
                if let why = onActivity?(true) ?? nil {
                    log?("requests refused: \(why)")
                    refuseOpenRequests(why)
                    // Lets the backend drop them, before anything runs.
                    _ = try backend.step()
                    continue
                }
                active = true
            }
            do {
                try backend.step()
            } catch {
                log?("error: step failed: \(error)")
                listener?.cancel()
                router.failAll("generation failed: \(error)")
                throw error
            }
        }
    }

    /// Called on `run()`'s thread: true before the first step after a
    /// time without work (steps wait for it to return), false when the
    /// last request has finished. Set before `run()`. For true it may
    /// return why the work cannot start: the open requests are then refused
    /// (503) and the next one asks again.
    public var onActivity: ((Bool) -> String?)?

    private func refuseOpenRequests(_ message: String) {
        router.lock.lock()
        let all = router.handlers
        router.handlers = [:]
        for id in all.keys { backend.cancel(id) }
        router.lock.unlock()
        for c in all.values { c.fail(message, status: 503) }
    }

    /// Fails every open request with `message` (after `stop()` and once
    /// `run()` has returned: nothing will finish them).
    public func failOpenRequests(_ message: String) {
        router.failAll(message)
    }

    /// Stops listening and makes `run()` return after the current step.
    public func stop() {
        listener?.cancel()
        wakeup.lock()
        stopping = true
        wakeup.signal()
        wakeup.unlock()
    }

    func wake() {
        wakeup.lock()
        wakeup.signal()
        wakeup.unlock()
    }

    // MARK: - Requests

    struct CompletionRequest {
        var prompt: [Int]
        var maxTokens: Int
        var stream: Bool
        var ignoreEOS: Bool
        var sampling: SamplingParams?
        var stops: [String]
        /// Chat: generation starts inside reasoning (the prompt ends in <think>).
        var chat = false
        var startsInReasoning = false
        /// Chat streams: every chunk carries the token counts so far.
        var streamUsage = false
        /// Chat with tools: the model's calls become tool_calls.
        var tools = false
        /// Log-probabilities with this many alternatives (nil: none).
        var logprobs: Int? = nil
        /// Constrained decoding (response_format, forced tool calls).
        var grammar: Grammar? = nil
        /// Lower runs first (a backend may pause worse requests for it).
        var priority = 0
        /// See `GenerationRequest.replyStart`.
        var replyStart: Int? = nil
    }

    public static let maxStopStrings = 16

    /// Validates a /v1/completions body.
    func parseCompletion(_ body: Data) -> Swift.Result<CompletionRequest, ServerError> {
        guard let any = try? JSONSerialization.jsonObject(with: body), let o = any as? [String: Any] else {
            return .failure(.badRequest("body must be a JSON object"))
        }
        func absent(_ k: String) -> Bool { o[k] == nil || o[k] is NSNull }
        var prompt: [Int]
        if let text = o["prompt"] as? String {
            do { prompt = try tokenizer.encode(text, addBOS: true) } catch {
                return .failure(.badRequest("could not tokenize prompt: \(error)"))
            }
        } else if let ids = o["prompt"] as? [Int] {
            let vocab = backend.vocabularySize
            guard ids.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
                return .failure(.badRequest("prompt token ids must be in 0..<\(vocab)"))
            }
            prompt = ids
        } else {
            return .failure(.badRequest("prompt must be a string or an array of token ids"))
        }
        guard !prompt.isEmpty else { return .failure(.badRequest("prompt is empty")) }
        if !absent("echo"), (o["echo"] as? Bool) != false { return .failure(.badRequest("echo is not supported")) }
        if !absent("suffix") { return .failure(.badRequest("suffix is not supported")) }
        var logprobs: Int? = nil
        if !absent("logprobs") {
            guard let n = o["logprobs"] as? Int, !isJSONBool(o["logprobs"]), (0...TokenLogprobs.maxTop).contains(n) else {
                return .failure(.badRequest("logprobs must be an integer in 0...\(TokenLogprobs.maxTop)"))
            }
            logprobs = n
        }
        return parseOptions(o, prompt: prompt, maxTokensKeys: ["max_tokens"], defaultMaxTokens: 16).map {
            var r = $0
            r.logprobs = logprobs
            return r
        }
    }

    /// Parses the fields completions and chat share.
    func parseOptions(_ o: [String: Any], prompt: [Int], maxTokensKeys: [String],
                      defaultMaxTokens: Int) -> Swift.Result<CompletionRequest, ServerError> {
        func absent(_ k: String) -> Bool { o[k] == nil || o[k] is NSNull }
        var maxTokens = defaultMaxTokens
        if let key = maxTokensKeys.first(where: { !absent($0) }) {
            guard let n = o[key] as? Int, n >= 1 else {
                return .failure(.badRequest("\(key) must be a positive integer"))
            }
            maxTokens = n
        }
        var temperature = 1.0, topP = 1.0, topK = 0
        var seed = SamplingParams.randomSeed()
        if !absent("temperature") {
            guard let t = o["temperature"] as? Double, t >= 0, t.isFinite else {
                return .failure(.badRequest("temperature must be a number at least 0"))
            }
            temperature = t
        }
        if !absent("top_p") {
            guard let p = o["top_p"] as? Double, p > 0, p <= 1 else {
                return .failure(.badRequest("top_p must be in (0, 1]"))
            }
            topP = p
        }
        if !absent("top_k") {
            guard let k = o["top_k"] as? Int, k >= -1 else {
                return .failure(.badRequest("top_k must be a positive integer (0 or -1: off)"))
            }
            topK = max(0, k)
        }
        if !absent("seed") {
            guard let n = o["seed"] as? Int else { return .failure(.badRequest("seed must be an integer")) }
            seed = UInt64(bitPattern: Int64(n))
        }
        var stops: [String] = []
        if !absent("stop") {
            if let one = o["stop"] as? String { stops = [one] }
            else if let many = o["stop"] as? [String] { stops = many }
            else { return .failure(.badRequest("stop must be a string or an array of strings")) }
            guard stops.count <= Self.maxStopStrings, stops.allSatisfy({ !$0.isEmpty }) else {
                return .failure(.badRequest("stop takes up to \(Self.maxStopStrings) non-empty strings"))
            }
        }
        for k in ["n", "best_of"] where !absent(k) {
            guard (o[k] as? Int) == 1 else { return .failure(.badRequest("\(k) must be 1")) }
        }
        var priority = 0
        if !absent("priority") {
            guard let n = o["priority"] as? Int, (-1_000_000...1_000_000).contains(n) else {
                return .failure(.badRequest("priority must be an integer (lower runs first)"))
            }
            priority = n
        }
        let sampling = temperature == 0 ? nil
            : SamplingParams(temperature: Float(temperature), topK: topK, topP: Float(topP), seed: seed)
        return .success(CompletionRequest(prompt: prompt, maxTokens: maxTokens, stream: (o["stream"] as? Bool) ?? false,
                                          ignoreEOS: (o["ignore_eos"] as? Bool) ?? false, sampling: sampling,
                                          stops: stops, priority: priority))
    }

    /// Validates a /v1/chat/completions body and renders its prompt.
    func parseChat(_ body: Data) -> Swift.Result<CompletionRequest, ServerError> {
        guard let template = chatTemplate else { return .failure(.badRequest("this model has no chat template")) }
        guard let any = try? JSONSerialization.jsonObject(with: body), let o = any as? [String: Any],
              let ordered = (try? JSONObject.parse(body)) as? JSONObject else {
            return .failure(.badRequest("body must be a JSON object"))
        }
        func absent(_ k: String) -> Bool { o[k] == nil || o[k] is NSNull }
        guard let given = ordered["messages"] as? [Any], !given.isEmpty else {
            return .failure(.badRequest("messages must be a non-empty array"))
        }
        func present(_ v: Any?) -> Bool { v != nil && !(v is NSNull) }
        let noTools = "this model's chat template does not take tools"
        var messages: [Any] = []
        for (i, m) in given.enumerated() {
            guard let m = m as? JSONObject, let role = m["role"] as? String else {
                return .failure(.badRequest("messages[\(i)] must be an object with a role"))
            }
            if role == "function" || present(m["function_call"]) {
                return .failure(.badRequest("messages[\(i)]: function messages are not supported (use tools)"))
            }
            if (role == "tool" || present(m["tool_calls"])) && !output.takesTools {
                return .failure(.badRequest(noTools))
            }
            // Arguments come as JSON text (OpenAI); the template takes objects.
            var message = m
            if present(m["tool_calls"]) {
                guard let calls = m["tool_calls"] as? [Any] else {
                    return .failure(.badRequest("messages[\(i)].tool_calls must be an array"))
                }
                var parsed: [Any] = []
                for (j, c) in calls.enumerated() {
                    guard let c = c as? JSONObject, var fn = c["function"] as? JSONObject, fn["name"] is String else {
                        return .failure(.badRequest("messages[\(i)].tool_calls[\(j)] needs a function with a name"))
                    }
                    if let text = fn["arguments"] as? String, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        guard let args = try? JSONObject.parse(Data(text.utf8)), args is JSONObject else {
                            return .failure(.badRequest("messages[\(i)].tool_calls[\(j)].function.arguments must be a JSON object"))
                        }
                        fn = fn.setting("arguments", args)
                    }
                    parsed.append(c.setting("function", fn))
                }
                message = message.setting("tool_calls", parsed)
            }
            // Harmony templates read an assistant's reasoning as `thinking`,
            // and test `content` for markup whenever the key is there (a
            // null content, as clients send with calls, would fail).
            if case .harmony = output {
                if role == "assistant", !present(m["thinking"]), let r = m["reasoning_content"] as? String {
                    message = message.setting("thinking", r)
                }
                if message.pairs.contains(where: { $0.0 == "content" && $0.1 is NSNull }) {
                    message = JSONObject(message.pairs.filter { $0.0 != "content" })
                }
            }
            messages.append(message)
            let content = m["content"]
            if let parts = content as? [Any] {
                for p in parts {
                    guard let p = p as? JSONObject, p["type"] as? String == "text", p["text"] is String else {
                        return .failure(.badRequest("messages[\(i)]: only text content parts are supported"))
                    }
                }
            } else if !(content == nil || content is NSNull || content is String) {
                return .failure(.badRequest("messages[\(i)].content must be a string or an array of text parts"))
            }
        }
        if !absent("functions") { return .failure(.badRequest("functions are not supported (use tools)")) }
        var tools: [Any]? = nil
        if !absent("tools") {
            guard let list = ordered["tools"] as? [Any] else { return .failure(.badRequest("tools must be an array")) }
            if !list.isEmpty {
                guard output.takesTools else { return .failure(.badRequest(noTools)) }
                for (i, t) in list.enumerated() {
                    guard let t = t as? JSONObject, (t["type"] as? String ?? "function") == "function",
                          let fn = t["function"] as? JSONObject, fn["name"] is String else {
                        return .failure(.badRequest("tools[\(i)] must be {\"type\": \"function\", \"function\": {\"name\": ...}}"))
                    }
                }
                tools = list
            }
        }
        var choice = ChatGrammar.Choice.auto
        if !absent("tool_choice") {
            switch o["tool_choice"] {
            case let s as String where s == "auto": break
            case let s as String where s == "none": tools = nil
            case let s as String where s == "required": choice = .required
            case let c as [String: Any]:
                guard (c["type"] as? String) == "function", let fn = c["function"] as? [String: Any],
                      let name = fn["name"] as? String else {
                    return .failure(.badRequest("tool_choice must be {\"type\": \"function\", \"function\": {\"name\": ...}}"))
                }
                choice = .function(name)
            default:
                return .failure(.badRequest("tool_choice must be \"auto\", \"none\", \"required\" or a named function"))
            }
            if choice != .auto && tools == nil { return .failure(.badRequest("tool_choice \(choice == .required ? "required" : "with a function") needs tools")) }
        }
        var parallel = true
        if !absent("parallel_tool_calls") {
            guard isJSONBool(o["parallel_tool_calls"]), let b = o["parallel_tool_calls"] as? Bool else {
                return .failure(.badRequest("parallel_tool_calls must be a boolean"))
            }
            parallel = b
        }
        var logprobs: Int? = nil
        if !absent("logprobs") {
            guard isJSONBool(o["logprobs"]), let on = o["logprobs"] as? Bool else {
                return .failure(.badRequest("logprobs must be a boolean"))
            }
            if on { logprobs = 0 }
        }
        if !absent("top_logprobs") {
            guard let n = o["top_logprobs"] as? Int, !isJSONBool(o["top_logprobs"]),
                  (0...TokenLogprobs.maxTop).contains(n) else {
                return .failure(.badRequest("top_logprobs must be an integer in 0...\(TokenLogprobs.maxTop)"))
            }
            guard logprobs != nil else { return .failure(.badRequest("top_logprobs needs logprobs: true")) }
            logprobs = n
        }
        var format: ChatGrammar.ResponseFormat? = nil
        if !absent("response_format") {
            guard let f = ordered["response_format"] as? JSONObject, let type = f["type"] as? String else {
                return .failure(.badRequest("response_format must be an object with a type"))
            }
            switch type {
            case "text": break
            case "json_object": format = .jsonObject
            case "json_schema":
                guard let js = f["json_schema"] as? JSONObject, let schema = js["schema"], !(schema is NSNull) else {
                    return .failure(.badRequest("response_format json_schema needs json_schema.schema"))
                }
                format = .jsonSchema(schema)
            default:
                return .failure(.badRequest("response_format type must be text, json_object or json_schema"))
            }
        }
        var options: [String: Any] = [:]
        if !absent("chat_template_kwargs") {
            guard let kwargs = ordered["chat_template_kwargs"] as? JSONObject else {
                return .failure(.badRequest("chat_template_kwargs must be an object"))
            }
            for (k, v) in kwargs.pairs { options[k] = v }
        }
        if !absent("reasoning_effort") {
            guard let e = o["reasoning_effort"] as? String else {
                return .failure(.badRequest("reasoning_effort must be a string"))
            }
            options["reasoning_effort"] = e
        }
        if !absent("enable_thinking") {
            guard let b = o["enable_thinking"] as? Bool else { return .failure(.badRequest("enable_thinking must be a boolean")) }
            options["enable_thinking"] = b
        }
        var streamUsage = false
        if !absent("stream_options") {
            guard let s = o["stream_options"] as? [String: Any] else { return .failure(.badRequest("stream_options must be an object")) }
            if let v = s["continuous_usage_stats"], !(v is NSNull) {
                guard isJSONBool(v), let b = v as? Bool else {
                    return .failure(.badRequest("stream_options.continuous_usage_stats must be a boolean"))
                }
                streamUsage = b
            }
        }
        let prompt: [Int], replyStart: Int?
        do {
            (prompt, replyStart) = try template.prompt(messages: messages, tools: tools, tokenizer: tokenizer, options: options)
        } catch let e as JinjaError {
            return .failure(.badRequest("chat template: \(e)"))
        } catch {
            return .failure(.badRequest("could not tokenize the chat: \(error)"))
        }
        guard !prompt.isEmpty else { return .failure(.badRequest("the chat template rendered nothing")) }
        // The default length: what the context has left (a prompt that
        // fills it is refused by the backend's submit).
        let room = max(1, backend.maxContext - prompt.count + 1)
        let markers = output.reasoningMarkers
        // Whether the prompt ends with `token` and then only whitespace.
        func endsWith(_ token: Int) -> Bool {
            guard let i = prompt.lastIndex(of: token) else { return false }
            return tokenizer.decode(Array(prompt[(i + 1)...]), skipSpecialTokens: false).allSatisfy(\.isWhitespace)
        }
        // Inside reasoning: the prompt ends with the open marker (QwQ and
        // R1 write "<think>\n"). The model may open reasoning itself where
        // the template can switch thinking (Qwen3's enable_thinking) and
        // the prompt did not just close it ("<think>\n\n</think>\n\n").
        let startsInReasoning = markers.map { endsWith($0.open) } ?? false
        let mayOpenReasoning = markers.map { m in
            !startsInReasoning && template.source.contains("enable_thinking") && !endsWith(m.close)
        } ?? false
        let grammar: Grammar?
        do {
            grammar = try ChatGrammar.grammar(format: format, tools: tools, choice: choice, parallel: parallel,
                                              output: output, reasoningClose: startsInReasoning ? markers?.close : nil,
                                              reasoningOpen: mayOpenReasoning ? markers : nil)
        } catch {
            return .failure(.badRequest(format != nil && choice == .auto ? "response_format: \(error)" : "tools: \(error)"))
        }
        return parseOptions(o, prompt: prompt, maxTokensKeys: ["max_completion_tokens", "max_tokens"],
                            defaultMaxTokens: room).map { r in
            var r = r
            r.chat = true
            r.replyStart = replyStart
            r.tools = tools != nil
            r.logprobs = logprobs
            r.startsInReasoning = startsInReasoning
            r.streamUsage = streamUsage
            r.grammar = grammar
            return r
        }
    }

    /// Submits a completion and registers its handler before any event for
    /// it can arrive.
    func submit(_ r: CompletionRequest, handler: (String) -> Completion) throws -> Completion {
        router.lock.lock()
        defer { router.lock.unlock() }
        let c = handler((r.chat ? "chatcmpl-" : "cmpl-") + "\(nextCompletion)")
        nextCompletion += 1
        var constraint: GrammarMatcher? = nil
        if let g = r.grammar {
            if vocabulary == nil {
                vocabulary = TokenVocabulary(tokenizer: tokenizer, size: backend.vocabularySize, controls: output.controlTokens)
            }
            // Stop tokens as the request's: end-of-sequence unless ignored.
            constraint = GrammarMatcher(grammar: g, vocabulary: vocabulary!,
                                        stopTokens: r.ignoreEOS ? [] : Set(backend.eosTokenIDs))
        }
        let id = try backend.submit(GenerationRequest(prompt: r.prompt, maxNewTokens: r.maxTokens, sampling: r.sampling,
                                                      stopAtEOS: !r.ignoreEOS, logprobs: r.logprobs,
                                                      constraint: constraint, priority: r.priority, replyStart: r.replyStart))
        c.requestID = id
        router.handlers[id] = c
        defer { wake() }
        return c
    }

    func modelsBody() -> Data {
        json(["object": "list", "data": [["id": config.modelName, "object": "model", "owned_by": "metalchicken"]]])
    }
}

public enum ServerError: Error, CustomStringConvertible {
    case badAddress(String)
    case listenFailed(String)
    case badRequest(String)

    public var description: String {
        switch self {
        case .badAddress(let a): "bad address \(a)"
        case .listenFailed(let why): "could not listen: \(why)"
        case .badRequest(let why): why
        }
    }
}

/// Whether a JSONSerialization value is true / false (not a number:
/// both come back as NSNumber, and 0 / 1 also cast to Bool).
func isJSONBool(_ v: Any?) -> Bool {
    guard let v else { return false }
    return CFGetTypeID(v as CFTypeRef) == CFBooleanGetTypeID()
}

func json(_ o: Any) -> Data {
    (try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys, .withoutEscapingSlashes])) ?? Data()
}

final class Locked<T>: @unchecked Sendable {
    private var value: T
    private let lock = NSLock()
    init(_ v: T) { value = v }
    func get() -> T { lock.lock(); defer { lock.unlock() }; return value }
    func set(_ v: T) { lock.lock(); value = v; lock.unlock() }
}

/// Routes backend events (on the stepping thread) to request handlers.
final class Router: @unchecked Sendable {
    let lock = NSLock()
    var handlers: [Int: Completion] = [:]                 // guarded by lock
    var finished: [FinishReason: Int] = [:]               // guarded by lock

    func deliver(_ e: GenerationEvent) {
        switch e {
        case .token(let id, let token, let lp):
            lock.lock()
            let c = handlers[id]
            lock.unlock()
            c?.token(token, logprobs: lp)
        case .finished(let id, let reason):
            lock.lock()
            let c = handlers.removeValue(forKey: id)
            finished[reason, default: 0] += 1
            lock.unlock()
            c?.finished(reason)
        }
    }

    func failAll(_ message: String) {
        lock.lock()
        let all = handlers.values
        handlers = [:]
        lock.unlock()
        for c in all { c.fail(message) }
    }
}

/// One completion's response: streamed events or one JSON body. All state
/// lives on its connection's queue.
final class Completion: @unchecked Sendable {
    let id: String
    let conn: NWConnection
    let queue: DispatchQueue
    let stream: Bool
    let tokenizer: any Tokenizer
    let modelName: String
    /// Chat responses (chat.completion objects); `parser` splits the text
    /// into reasoning, content and tool calls.
    let chat: Bool
    let parser: ChatOutputParser?
    let promptTokens: Int
    /// Every chat chunk carries `usage`.
    let streamUsage: Bool
    let seed: UInt64?
    let created = Int(Date().timeIntervalSince1970)
    let log: (@Sendable (String) -> Void)?
    var requestID: Int?
    /// Ends the backend's request (a stop string was generated).
    var cancelRequest: (() -> Void)?
    private let stops: [[Unicode.Scalar]]
    private let longestStop: Int
    private let start = Date()
    private var firstToken: Date?
    private var tokens: [Int] = []
    /// Generated tokens by part: reasoning, then content (stop strings and
    /// `sentScalars` refer to content).
    private var reasoningTokens: [Int] = []
    private var contentTokens: [Int] = []
    /// Log-probabilities requested (alternatives), those of contentTokens,
    /// and how many of them were sent.
    private let logprobTop: Int?
    private var contentLogprobs: [TokenLogprobs] = []
    private var sentLogprobs = 0
    private var textEnds: [Int] = []   // textEnd(k), once computed
    /// The tool part (calls): parsed when the response ends.
    private var toolTokens: [Int] = []
    private var lastPart: ChatOutputParser.Part = .content
    private var sentReasoning = 0
    private var sentRole = false
    private var sentScalars = 0
    private var checkedFrom = 0      // no stop string starts before this scalar
    private(set) var done = false

    init(id: String, conn: NWConnection, queue: DispatchQueue, stream: Bool, tokenizer: any Tokenizer,
         modelName: String, chat: Bool = false, output: ChatOutputFormat? = nil, startsInReasoning: Bool = false,
         tools: Bool = false,
         promptTokens: Int, streamUsage: Bool = false, seed: UInt64?, stops: [String], logprobs: Int? = nil,
         log: (@Sendable (String) -> Void)?) {
        self.id = id
        logprobTop = logprobs
        self.chat = chat
        parser = chat ? output.map { ChatOutputParser(format: $0, tokenizer: tokenizer,
                                                      startsInReasoning: startsInReasoning, tools: tools) } : nil
        self.conn = conn
        self.queue = queue
        self.stream = stream
        self.tokenizer = tokenizer
        self.modelName = modelName
        self.promptTokens = promptTokens
        self.streamUsage = streamUsage
        self.seed = seed
        self.stops = stops.map { Array($0.unicodeScalars) }
        longestStop = self.stops.map(\.count).max() ?? 0
        self.log = log
    }

    func token(_ t: Int, logprobs lp: TokenLogprobs? = nil) {
        queue.async { [self] in
            guard !done else { return }
            if firstToken == nil { firstToken = Date() }
            tokens.append(t)
            if let parser {
                let (part, ended) = parser.feed(t)
                lastPart = part
                switch part {
                case .hidden:
                    if ended && stream { sendReasoning(final: true) }
                    return
                case .reasoning:
                    reasoningTokens.append(t)
                    if stream { sendReasoning(final: false) }
                    return
                case .tool:
                    toolTokens.append(t)
                    return
                case .content: break
                }
            }
            contentTokens.append(t)
            if logprobTop != nil, let lp { contentLogprobs.append(lp) }
            let text = visible()
            if let cut = stopMatch(text) {
                done = true
                cancelRequest?()
                respond(text[..<cut], finish: "stop")
                return
            }
            guard stream else { return }
            let end = sendableEnd(text)
            if end > sentScalars {
                let lp = logprobsUpTo(end, final: false)
                send(chunk(Self.string(text[sentScalars..<end]), finish: nil, logprobs: lp))
                sentScalars = end
            }
        }
    }

    func finished(_ reason: FinishReason) {
        queue.async { [self] in
            guard !done else { return }
            if reason == .outOfMemory {
                log?("\(id): no memory to go on after \(tokens.count) tokens")
                fail("not enough free memory on this Mac to continue after \(tokens.count) tokens: "
                     + "close other programs or start a shorter conversation", status: 503)
                return
            }
            done = true
            switch reason {
            case .outOfMemory: break
            case .stop: respond(visible()[...], finish: "stop", stopToken: true)
            case .length: respond(visible()[...], finish: "length")
            case .cancelled:
                log?("\(id): cancelled after \(tokens.count) tokens")
                conn.cancel()
            }
        }
    }

    func fail(_ message: String, status: Int = 500) {
        queue.async { [self] in
            guard !done else { return }
            done = true
            if stream {
                close(with: HTTPResponse.event(json(["error": ["message": message, "type": "server_error"]])))
            } else {
                close(with: HTTPResponse.error(status, message))
            }
        }
    }

    /// The generated text (content, for chat) so far, special tokens
    /// skipped. Completions continue the prompt's text (a sentencepiece
    /// decoder keeps the first token's leading space); chat content and
    /// reasoning are texts of their own (decoded as transformers decodes
    /// new tokens).
    private func visible() -> [Unicode.Scalar] {
        Array(tokenizer.decode(contentTokens, skipSpecialTokens: true, continuation: !chat).unicodeScalars)
    }

    private func reasoningText() -> [Unicode.Scalar] {
        Array(tokenizer.decode(reasoningTokens, skipSpecialTokens: true, continuation: false).unicodeScalars)
    }

    /// Streams new reasoning text (all of it if `final`, else not a
    /// trailing partial character).
    private func sendReasoning(final: Bool) {
        let text = reasoningText()
        var end = text.count
        if !final { while end > sentReasoning && text[end - 1] == "\u{FFFD}" { end -= 1 } }
        guard end > sentReasoning else { return }
        send(chatChunk(["reasoning_content": Self.string(text[sentReasoning..<end])], finish: nil))
        sentReasoning = end
    }

    /// Where the earliest stop string starts, if one is complete in `text`.
    private func stopMatch(_ text: [Unicode.Scalar]) -> Int? {
        guard longestStop > 0 else { return nil }
        var best: Int? = nil
        for stop in stops where stop.count <= text.count {
            var i = max(0, checkedFrom)
            while i + stop.count <= text.count, i < (best ?? Int.max) {
                if text[i..<(i + stop.count)].elementsEqual(stop) { best = i; break }
                i += 1
            }
        }
        // Later text may still change a partial character at the end.
        checkedFrom = max(0, text.count - longestStop - 4)
        return best
    }

    /// How much of `text` can be sent: not a trailing partial character
    /// (U+FFFD), nor an ending that may be the start of a stop string.
    private func sendableEnd(_ text: [Unicode.Scalar]) -> Int {
        var end = text.count
        while end > sentScalars && text[end - 1] == "\u{FFFD}" { end -= 1 }
        var hold = 0
        for stop in stops {
            for h in stride(from: min(stop.count - 1, end), to: hold, by: -1)
            where text[(end - h)..<end].elementsEqual(stop[0..<h]) {
                hold = h
                break
            }
        }
        return max(sentScalars, end - hold)
    }

    /// The tool calls (OpenAI form) and any text that did not parse as calls.
    private func toolCalls(stopToken: Bool) -> (calls: [[String: Any]]?, rest: String) {
        guard let parser else { return (nil, "") }
        let (parsed, text) = parser.finish(toolTokens: toolTokens, endsWithStop: stopToken && lastPart == .tool)
        guard let calls = parsed else { return (nil, text) }
        return (calls.map { c in
            ["id": "call_" + Self.randomID(), "type": "function", "function": ["name": c.name, "arguments": c.arguments]]
        }, "")
    }

    private static func randomID() -> String {
        let chars = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        return String((0..<24).map { _ in chars.randomElement()! })
    }

    /// Sends the response's end: the rest of `text` (a stream) or all of it.
    private func respond(_ text: ArraySlice<Unicode.Scalar>, finish reason: String, stopToken: Bool = false) {
        let (calls, unparsed) = toolCalls(stopToken: stopToken)
        let why = calls != nil && reason == "stop" ? "tool_calls" : reason
        let secs = Date().timeIntervalSince(start)
        let ttft = firstToken.map { $0.timeIntervalSince(start) } ?? secs
        log?("\(id): \(promptTokens) prompt + \(tokens.count) tokens, \(why), first token "
             + String(format: "%.2f s, total %.2f s", ttft, secs) + (seed.map { ", seed \($0)" } ?? ""))
        // Content tokens with log-probabilities: those whose text starts
        // within the response's (not a final stop token).
        let lpEnd = text.count, lpLast = contentLogprobs.count - (stopToken && lastPart == .content && !contentTokens.isEmpty ? 1 : 0)
        if stream {
            let rest = text.count > sentScalars ? Self.string(text[(text.startIndex + sentScalars)...]) : ""
            var d = Data()
            let lp = logprobsUpTo(lpEnd, final: true, last: lpLast)
            if chat {
                if parser?.inReasoning == true { sendReasoning(final: true) }
                let content = rest + unparsed
                if !content.isEmpty || lp != nil {
                    d.append(HTTPResponse.event(chatChunk(["content": content], finish: nil, logprobs: lp)))
                }
                if let calls {
                    let indexed = calls.enumerated().map { i, c in c.merging(["index": i]) { a, _ in a } }
                    d.append(HTTPResponse.event(chatChunk(["tool_calls": indexed], finish: nil)))
                }
                d.append(HTTPResponse.event(chatChunk([:], finish: why)))
            } else {
                d.append(HTTPResponse.event(chunk(rest, finish: why, logprobs: lp)))
            }
            d.append(Data("data: [DONE]\n\n".utf8))
            close(with: d)
        } else if chat {
            let content = Self.string(text) + unparsed
            var message: [String: Any] = ["role": "assistant",
                                          "content": calls != nil && content.isEmpty ? NSNull() : content]
            if let calls { message["tool_calls"] = calls }
            message["reasoning_content"] = parser.map { !$0.format.hasReasoning || (reasoningTokens.isEmpty && !$0.enteredReasoning) } ?? true
                ? NSNull() : Self.string(reasoningText()[...])
            var body: [String: Any] = [
                "id": id, "object": "chat.completion", "created": created, "model": modelName,
                "choices": [["index": 0, "message": message,
                             "logprobs": logprobsUpTo(lpEnd, final: true, last: lpLast) ?? NSNull(),
                             "finish_reason": why]],
                "usage": ["prompt_tokens": promptTokens, "completion_tokens": tokens.count,
                          "total_tokens": promptTokens + tokens.count]]
            if let seed { body["seed"] = seed }
            close(with: HTTPResponse.full(200, body: json(body)))
        } else {
            var body: [String: Any] = [
                "id": id, "object": "text_completion", "created": created, "model": modelName,
                "choices": [["index": 0, "text": Self.string(text),
                             "logprobs": logprobsUpTo(lpEnd, final: true, last: lpLast) ?? NSNull(),
                             "finish_reason": why]],
                "usage": ["prompt_tokens": promptTokens, "completion_tokens": tokens.count,
                          "total_tokens": promptTokens + tokens.count]]
            if let seed { body["seed"] = seed }
            close(with: HTTPResponse.full(200, body: json(body)))
        }
    }

    /// Where content token k's text ends in the visible text (scalars; a
    /// trailing partial character does not count).
    private func textEnd(_ k: Int) -> Int {
        while textEnds.count <= k {
            let j = textEnds.count
            var t = Array(tokenizer.decode(Array(contentTokens[...j]), skipSpecialTokens: true,
                                           continuation: !chat).unicodeScalars)
            while t.last == "\u{FFFD}" { t.removeLast() }
            textEnds.append(t.count)
        }
        return textEnds[k]
    }

    /// The log-probabilities (response form) of the content tokens not yet
    /// sent whose text ends by scalar `end` (final: whose text starts
    /// before it, up to token `last`); nil if none were asked or none are due.
    private func logprobsUpTo(_ end: Int, final: Bool, last: Int? = nil) -> Any? {
        guard let top = logprobTop else { return nil }
        let first = sentLogprobs
        var k = first, start = first == 0 ? 0 : textEnd(first - 1)
        let limit = min(last ?? contentLogprobs.count, contentLogprobs.count)
        var offsets: [Int] = []
        while k < limit {
            let e = textEnd(k)
            if final ? start >= end && e > start : e > end { break }
            offsets.append(start)
            start = e
            k += 1
        }
        sentLogprobs = k
        if k == first && (!final || stream) { return nil }
        func value(_ x: Float) -> Double { x.isFinite ? Double(x) : -9999 }
        func text(_ t: Int) -> String { String(decoding: tokenizer.tokenBytes(t), as: UTF8.self) }
        let range = first..<k
        if chat {
            func entry(_ t: Int, _ lp: Float) -> [String: Any] {
                ["token": text(t), "logprob": value(lp), "bytes": tokenizer.tokenBytes(t).map(Int.init)]
            }
            return ["content": range.map { i -> [String: Any] in
                let lp = contentLogprobs[i]
                var e = entry(contentTokens[i], lp.logprob)
                e["top_logprobs"] = lp.top.prefix(top).map { entry($0.token, $0.logprob) }
                return e
            }, "refusal": NSNull()] as [String: Any]
        }
        return [
            "tokens": range.map { text(contentTokens[$0]) },
            "token_logprobs": range.map { value(contentLogprobs[$0].logprob) },
            "top_logprobs": range.map { i in
                Dictionary(contentLogprobs[i].top.prefix(top).map { (text($0.token), value($0.logprob)) },
                           uniquingKeysWith: { a, _ in a })
            },
            "text_offset": offsets,
        ] as [String: Any]
    }

    private static func string(_ s: ArraySlice<Unicode.Scalar>) -> String {
        var v = String.UnicodeScalarView()
        v.append(contentsOf: s)
        return String(v)
    }

    private func chunk(_ text: String, finish: String?, logprobs: Any? = nil) -> Data {
        if chat { return chatChunk(["content": text], finish: finish, logprobs: logprobs) }
        var o: [String: Any] = [
            "id": id, "object": "text_completion", "created": created, "model": modelName,
            "choices": [["index": 0, "text": text, "logprobs": logprobs ?? NSNull(),
                         "finish_reason": finish.map { $0 as Any } ?? NSNull()]]]
        if finish != nil, let seed { o["seed"] = seed }
        return json(o)
    }

    /// A chat.completion.chunk; the first one also carries the role.
    private func chatChunk(_ delta: [String: Any], finish: String?, logprobs: Any? = nil) -> Data {
        var delta = delta
        if !sentRole {
            delta["role"] = "assistant"
            sentRole = true
        }
        var o: [String: Any] = [
            "id": id, "object": "chat.completion.chunk", "created": created, "model": modelName,
            "choices": [["index": 0, "delta": delta, "logprobs": logprobs ?? NSNull(),
                         "finish_reason": finish.map { $0 as Any } ?? NSNull()]]]
        if streamUsage {
            o["usage"] = ["prompt_tokens": promptTokens, "completion_tokens": tokens.count,
                          "total_tokens": promptTokens + tokens.count,
                          "completion_tokens_details": ["reasoning_tokens": reasoningTokens.count]] as [String: Any]
        }
        if finish != nil, let seed { o["seed"] = seed }
        return json(o)
    }

    private func send(_ json: Data) {
        conn.send(content: HTTPResponse.event(json), completion: .contentProcessed { _ in })
    }

    private func close(with data: Data) {
        let conn = self.conn
        conn.send(content: data, completion: .contentProcessed { _ in conn.cancel() })
    }
}

/// One client connection: reads a request, answers it, watches for the
/// client going away.
final class Connection: @unchecked Sendable {
    let conn: NWConnection
    let queue = DispatchQueue(label: "chicken.connection")
    unowned let server: CompletionServer
    private var parser = HTTPRequestParser()
    private var continued = false
    private var completion: Completion?

    init(_ conn: NWConnection, server: CompletionServer) {
        self.conn = conn
        self.server = server
    }

    func start() {
        conn.stateUpdateHandler = { [self] state in
            switch state {
            case .failed, .cancelled: gone()
            default: break
            }
        }
        conn.start(queue: queue)
        readRequest()
    }

    private func readRequest() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [self] data, _, complete, error in
            if let data, !data.isEmpty {
                switch parser.feed(data) {
                case .needMore:
                    if parser.expectsContinue && !continued {
                        continued = true
                        conn.send(content: Data("HTTP/1.1 100 Continue\r\n\r\n".utf8), completion: .contentProcessed { _ in })
                    }
                case .request(let r):
                    handle(r)
                    return
                case .error(let status, let message):
                    respond(HTTPResponse.error(status, message))
                    return
                }
            }
            if complete || error != nil { conn.cancel(); return }
            readRequest()
        }
    }

    /// After the request: any end of input means the client went away.
    private func watch() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [self] _, _, complete, error in
            if complete || error != nil { gone(); return }
            watch()
        }
    }

    private func gone() {
        guard let c = completion, !c.done, let id = c.requestID else { return }
        completion = nil
        server.backend.cancel(id)
        server.wake()
    }

    private func respond(_ data: Data) {
        conn.send(content: data, completion: .contentProcessed { [conn] _ in conn.cancel() })
    }

    private func handle(_ r: HTTPRequest) {
        switch (r.method, r.path) {
        case ("GET", "/v1/models"):
            respond(HTTPResponse.full(200, body: server.modelsBody()))
        case ("POST", "/v1/chat/completions") where server.chatTemplate == nil:
            respond(HTTPResponse.error(404, "this model has no chat template"))
        case ("POST", "/v1/completions"), ("POST", "/v1/chat/completions"):
            switch r.path == "/v1/completions" ? server.parseCompletion(r.body) : server.parseChat(r.body) {
            case .failure(let e):
                respond(HTTPResponse.error(400, e.description))
            case .success(let req):
                do {
                    let c = try server.submit(req) { id in
                        Completion(id: id, conn: conn, queue: queue, stream: req.stream, tokenizer: server.tokenizer,
                                   modelName: server.config.modelName, chat: req.chat, output: server.output,
                                   startsInReasoning: req.startsInReasoning,
                                   tools: req.tools, promptTokens: req.prompt.count, streamUsage: req.streamUsage,
                                   seed: req.sampling?.seed, stops: req.stops, logprobs: req.logprobs,
                                   log: server.log)
                    }
                    let server = self.server
                    c.cancelRequest = { [id = c.requestID!] in
                        server.backend.cancel(id)
                        server.wake()
                    }
                    completion = c
                    if req.stream { conn.send(content: HTTPResponse.eventStreamHead(), completion: .contentProcessed { _ in }) }
                    watch()
                } catch {
                    respond(HTTPResponse.error(400, "\(error)"))
                }
            }
        case (_, "/v1/models"), (_, "/v1/completions"), (_, "/v1/chat/completions"):
            respond(HTTPResponse.error(405, "method not allowed"))
        default:
            respond(HTTPResponse.error(404, "no such endpoint: \(r.path)"))
        }
    }
}
