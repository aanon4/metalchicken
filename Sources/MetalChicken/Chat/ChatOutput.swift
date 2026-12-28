import Foundation

/// How a chat model's generated tokens divide into reasoning, content and
/// tool calls.
public enum ChatOutputFormat: Sendable, Equatable {
    /// Reasoning between `<think>` / `</think>` special tokens, calls in
    /// Qwen4's format (`ToolCallFormat`); either may be absent.
    case tagged(reasoning: ReasoningMarkers?, tools: ToolCallFormat?)
    /// OpenAI's harmony messages (gpt-oss).
    case harmony(HarmonyFormat)
    /// Messages addressed to recipients, calls as `<atem:function_calls>`
    /// blocks (Muse Glimmer).
    case recipients(RecipientFormat)

    /// The format of `template`'s responses with this tokenizer.
    public init(tokenizer: any Tokenizer, template: ChatTemplate?) {
        if let template, let h = HarmonyFormat(tokenizer: tokenizer, template: template) {
            self = .harmony(h)
            return
        }
        if let template, let f = RecipientFormat(tokenizer: tokenizer, template: template) {
            self = .recipients(f)
            return
        }
        self = .tagged(reasoning: ReasoningMarkers(tokenizer: tokenizer),
                       tools: template.flatMap { ToolCallFormat(tokenizer: tokenizer, template: $0) })
    }

    /// Whether requests may carry tools (the model writes calls we parse).
    public var takesTools: Bool {
        switch self {
        case .tagged(_, let tools): tools != nil
        case .harmony, .recipients: true
        }
    }

    /// Whether responses may carry reasoning.
    public var hasReasoning: Bool {
        switch self {
        case .tagged(let reasoning, _): reasoning != nil
        case .harmony, .recipients: true
        }
    }

    /// The tokens the format's grammars name as whole tokens.
    public var controlTokens: Set<Int> {
        switch self {
        case .tagged(let r, let t): Set([r?.open, r?.close, t?.open, t?.close].compactMap { $0 })
        case .harmony(let h): Set([h.start, h.end, h.message, h.channel, h.call, h.ret, h.constrain].compactMap { $0 })
        case .recipients(let f): [f.start, f.message, f.eom, f.eot]
        }
    }

    public var reasoningMarkers: ReasoningMarkers? {
        if case .tagged(let r, _) = self { return r }
        return nil
    }
}

/// OpenAI's harmony format (gpt-oss), as its chat template writes it and
/// the model answers: messages `<|start|>ROLE` + header + `<|message|>` +
/// body + `<|end|>` (or `<|call|>` / `<|return|>`, which end the response).
/// The header holds `<|channel|>NAME` (analysis: reasoning; final: the
/// answer; commentary: calls and preambles) and, for a call, the recipient
/// `to=functions.NAME` (before or after the channel) and `<|constrain|>json`
/// or a bare content type. The prompt ends with `<|start|>assistant`, so a
/// response starts inside its first header.
public struct HarmonyFormat: Sendable, Equatable {
    public let start, end, message, channel, call, ret: Int
    public let constrain: Int?

    public init(start: Int, end: Int, message: Int, channel: Int, call: Int, ret: Int, constrain: Int?) {
        (self.start, self.end, self.message, self.channel, self.call, self.ret, self.constrain)
            = (start, end, message, channel, call, ret, constrain)
    }

    /// The format, if the tokenizer has harmony's special tokens and the
    /// template writes channels.
    public init?(tokenizer: any Tokenizer, template: ChatTemplate) {
        guard template.source.contains("<|channel|>"),
              let start = tokenizer.specialID("<|start|>"), let end = tokenizer.specialID("<|end|>"),
              let message = tokenizer.specialID("<|message|>"), let channel = tokenizer.specialID("<|channel|>"),
              let call = tokenizer.specialID("<|call|>"), let ret = tokenizer.specialID("<|return|>") else { return nil }
        self.init(start: start, end: end, message: message, channel: channel, call: call, ret: ret,
                  constrain: tokenizer.specialID("<|constrain|>"))
    }

    /// A message header's channel and recipient (header text decoded with
    /// its special tokens).
    static func parseHeader(_ text: String) -> (channel: String?, recipient: String?) {
        func first(_ re: NSRegularExpression) -> String? {
            let ns = text as NSString
            guard let m = re.firstMatch(in: text, range: NSRange(location: 0, length: ns.length)) else { return nil }
            return ns.substring(with: m.range(at: 1))
        }
        return (first(channelPattern), first(recipientPattern))
    }
    private static let channelPattern = try! NSRegularExpression(pattern: #"<\|channel\|>\s*([^\s<]+)"#)
    private static let recipientPattern = try! NSRegularExpression(pattern: #"to=([^\s<]+)"#)
}

/// Muse Glimmer's messages, as its chat template writes them and the model
/// answers: `<|start|>assistant to=RECIPIENT<|message|>` + body + `<|eom|>`
/// (more messages follow) or `<|eot|>` (the turn ends: a stop token).
/// Recipients: `self` (reasoning), `commentary` (updates shown to the user)
/// and `user` (the answer) are content; any other is a tool, its body one
/// call: `<atem:function_calls>\n<atem:invoke name="NAME">\n` + parameters
/// `<atem:parameter name="KEY">VALUE</atem:parameter>\n` +
/// `</atem:invoke>\n</atem:function_calls>` (names attribute-escaped;
/// strings and scalars as written, lists and objects JSON). Parallel calls
/// are consecutive messages. The prompt ends with `<|start|>assistant`, so
/// a response starts inside its first header.
public struct RecipientFormat: Sendable, Equatable {
    public let start, message, eom, eot: Int

    public init(start: Int, message: Int, eom: Int, eot: Int) {
        (self.start, self.message, self.eom, self.eot) = (start, message, eom, eot)
    }

    /// The format, if the tokenizer has its special tokens and the template
    /// writes recipients and atem calls.
    public init?(tokenizer: any Tokenizer, template: ChatTemplate) {
        let src = template.source
        guard src.contains("<atem:function_calls>"), src.contains("to="),
              let start = tokenizer.specialID("<|start|>"), let message = tokenizer.specialID("<|message|>"),
              let eom = tokenizer.specialID("<|eom|>"), let eot = tokenizer.specialID("<|eot|>") else { return nil }
        self.init(start: start, message: message, eom: eom, eot: eot)
    }

    /// A header's recipient (header text decoded with its special tokens).
    static func recipient(_ header: String) -> String? {
        let ns = header as NSString
        guard let m = recipientPattern.firstMatch(in: header, range: NSRange(location: 0, length: ns.length)) else { return nil }
        return ns.substring(with: m.range(at: 1))
    }
    private static let recipientPattern = try! NSRegularExpression(pattern: #"to=([^\s<]+)"#)

    /// One call message's body, or nil if it is not one atem call. Values
    /// that parse as JSON are JSON, others strings (as Qwen4's parser).
    static func parseCall(_ body: String) -> ToolCallFormat.Call? {
        let ns = body as NSString
        guard let m = callPattern.firstMatch(in: body, range: NSRange(location: 0, length: ns.length)) else { return nil }
        let name = unescapeAttribute(ns.substring(with: m.range(at: 1)))
        let inner = ns.substring(with: m.range(at: 2)), innerNS = inner as NSString
        let rest = parameterPattern.stringByReplacingMatches(in: inner, range: NSRange(location: 0, length: innerNS.length),
                                                             withTemplate: "")
        guard rest.allSatisfy(\.isWhitespace) else { return nil }
        var args = JDict([])
        for p in parameterPattern.matches(in: inner, range: NSRange(location: 0, length: innerNS.length)) {
            let key = unescapeAttribute(innerNS.substring(with: p.range(at: 1)))
            let raw = innerNS.substring(with: p.range(at: 2))
            let value = (try? JinjaObject.parse(Data(raw.utf8))).map { JValue(any: $0) } ?? .string(raw)
            args.set(.string(key), value)
        }
        guard !name.isEmpty, let json = try? JRenderer.json(.dict(args), indent: nil, level: 0, item: ", ", key: ": ",
                                                             sortKeys: false, ascii: false) else { return nil }
        return ToolCallFormat.Call(name: name, arguments: json)
    }
    private static let callPattern = try! NSRegularExpression(
        pattern: #"\A\s*<atem:function_calls>\s*<atem:invoke name="([^"]*)">(.*?)</atem:invoke>\s*</atem:function_calls>\s*\z"#,
        options: [.dotMatchesLineSeparators])
    private static let parameterPattern = try! NSRegularExpression(
        pattern: #"<atem:parameter name="([^"]*)">(.*?)</atem:parameter>"#, options: [.dotMatchesLineSeparators])

    /// The template's esc_attr, undone (and done, for grammars).
    static func unescapeAttribute(_ s: String) -> String {
        s.replacingOccurrences(of: "&lt;", with: "<").replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"").replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&amp;", with: "&")
    }
    static func escapeAttribute(_ s: String) -> String {
        s.replacingOccurrences(of: "<|", with: "< |").replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "\"", with: "&quot;").replacingOccurrences(of: "'", with: "&#39;")
            .replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;")
    }
}

/// Splits one chat response's tokens, as they arrive, into its parts.
public final class ChatOutputParser {
    public enum Part: Sendable, Equatable {
        case reasoning, content, tool
        /// Markup: marker tokens, harmony headers and message ends.
        case hidden
    }

    public let format: ChatOutputFormat
    /// The request carries tools: calls are parsed (else, in the tagged
    /// format, call tokens are content; harmony calls come back as text).
    public let tools: Bool
    public private(set) var inReasoning: Bool
    /// Reasoning was entered (even if empty).
    public private(set) var enteredReasoning: Bool

    // Tagged.
    private var reasoningEnded = false
    private var sawContent = false
    private var inTools = false
    // Harmony and recipients: the current message's header (nil: in a
    // body) and part.
    private var header: [Int]? = []
    private var bodyPart: Part = .content
    private struct HarmonyCall { var name: String; var raw: [Int]; var body: [Int] }
    private var calls: [HarmonyCall] = []

    /// Harmony headers are decoded to read their channel and recipient.
    let tokenizer: any Tokenizer

    public init(format: ChatOutputFormat, tokenizer: any Tokenizer, startsInReasoning: Bool = false, tools: Bool) {
        self.format = format
        self.tokenizer = tokenizer
        self.tools = tools
        let starts = startsInReasoning && format.reasoningMarkers != nil
        inReasoning = starts
        enteredReasoning = starts
    }

    /// The part `t` belongs to, and whether it ended a stretch of reasoning.
    public func feed(_ t: Int) -> (part: Part, endedReasoning: Bool) {
        switch format {
        case .tagged(let markers, let toolFormat):
            if let markers {
                if inReasoning {
                    if t == markers.close {
                        inReasoning = false
                        reasoningEnded = true
                        return (.hidden, true)
                    }
                    return (.reasoning, false)
                }
                if t == markers.open && !reasoningEnded && !sawContent {
                    inReasoning = true
                    enteredReasoning = true
                    return (.hidden, false)
                }
            }
            if tools, let tf = toolFormat, inTools || t == tf.open {
                inTools = true
                return (.tool, false)
            }
            // Whitespace between the reasoning and the answer (Qwen3 writes
            // "</think>\n\n") is not content: the templates strip it too.
            if reasoningEnded && !sawContent
                && tokenizer.decode([t], skipSpecialTokens: false).allSatisfy(\.isWhitespace) {
                return (.hidden, false)
            }
            sawContent = true
            return (.content, false)
        case .harmony(let h):
            if var hd = header {
                if t == h.message {
                    let text = tokenizer.decode(hd, skipSpecialTokens: false)
                    let (channel, recipient) = HarmonyFormat.parseHeader(text)
                    if let r = recipient {
                        bodyPart = .tool
                        let name = r.hasPrefix("functions.") ? String(r.dropFirst("functions.".count)) : r
                        calls.append(HarmonyCall(name: name, raw: hd + [t], body: []))
                    } else if channel == "analysis" {
                        bodyPart = .reasoning
                        inReasoning = true
                        enteredReasoning = true
                    } else {
                        bodyPart = .content
                    }
                    header = nil
                } else {
                    if t == h.start { hd = [] }
                    hd.append(t)
                    header = hd
                }
                return (.hidden, false)
            }
            if t == h.end || t == h.call || t == h.ret {
                header = []
                if bodyPart == .tool { calls[calls.count - 1].raw.append(t) }
                let ended = bodyPart == .reasoning
                inReasoning = false
                return (.hidden, ended)
            }
            if bodyPart == .tool {
                calls[calls.count - 1].raw.append(t)
                calls[calls.count - 1].body.append(t)
            }
            return (bodyPart, false)
        case .recipients(let f):
            if var hd = header {
                if t == f.message {
                    switch RecipientFormat.recipient(tokenizer.decode(hd, skipSpecialTokens: false)) {
                    case "self"?:
                        bodyPart = .reasoning
                        inReasoning = true
                        enteredReasoning = true
                    case nil, "user"?, "commentary"?:
                        bodyPart = .content
                    case let name?:
                        bodyPart = .tool
                        calls.append(HarmonyCall(name: name, raw: hd + [t], body: []))
                    }
                    header = nil
                } else {
                    if t == f.start { hd = [] }
                    hd.append(t)
                    header = hd
                }
                return (.hidden, false)
            }
            // A message ends at <|eom|> / <|eot|>, or (unended) at a new <|start|>.
            if t == f.eom || t == f.eot || t == f.start {
                header = t == f.start ? [t] : []
                let ended = bodyPart == .reasoning
                inReasoning = false
                return (.hidden, ended)
            }
            if bodyPart == .tool {
                calls[calls.count - 1].raw.append(t)
                calls[calls.count - 1].body.append(t)
            }
            return (bodyPart, false)
        }
    }

    /// At the response's end: the calls in its tool part, or that part as
    /// text (special tokens kept) if they do not parse or the request had
    /// no tools. `toolTokens`: the tokens `feed` put in the tool part;
    /// `endsWithStop`: the last of them is the stop token that ended the
    /// response (tagged format).
    public func finish(toolTokens: [Int], endsWithStop: Bool) -> (calls: [ToolCallFormat.Call]?, text: String) {
        switch format {
        case .tagged(_, let toolFormat):
            guard let tf = toolFormat, !toolTokens.isEmpty else { return (nil, "") }
            return tf.finish(toolTokens, endsWithStop: endsWithStop, tokenizer: tokenizer)
        case .harmony(let h):
            guard !calls.isEmpty else { return (nil, "") }
            let raw = tokenizer.decode(calls.flatMap(\.raw).filter { $0 != h.call && $0 != h.ret },
                                       skipSpecialTokens: false)
            guard tools else { return (nil, raw) }
            var out: [ToolCallFormat.Call] = []
            for c in calls {
                let text = tokenizer.decode(c.body, skipSpecialTokens: false).trimmingCharacters(in: .whitespacesAndNewlines)
                guard (try? JinjaObject.parse(Data(text.utf8))) is JinjaObject else { return (nil, raw) }
                out.append(ToolCallFormat.Call(name: c.name, arguments: text))
            }
            return (out, "")
        case .recipients:
            guard !calls.isEmpty else { return (nil, "") }
            let raw = tokenizer.decode(calls.flatMap(\.raw), skipSpecialTokens: false)
            guard tools else { return (nil, raw) }
            var out: [ToolCallFormat.Call] = []
            for c in calls {
                guard let call = RecipientFormat.parseCall(tokenizer.decode(c.body, skipSpecialTokens: false)) else {
                    return (nil, raw)
                }
                out.append(call)
            }
            return (out, "")
        }
    }
}
