import Foundation

/// A model's chat template: `chat_template.jinja` in the model directory,
/// else `chat_template` in tokenizer_config.json (a string, or a list of
/// named templates: "default" or the first), rendered as transformers'
/// apply_chat_template does (messages, add_generation_prompt, tools and
/// documents None, the tokenizer's bos_token / eos_token, plus options such
/// as enable_thinking or reasoning_effort).
///
/// Token ids come segment by segment (`JinjaTemplate.Segment`): template
/// text with special tokens recognized, `| data` values with them off, no
/// BOS added. A template without `data` is one segment: the rendered text
/// tokenized as transformers does it.
public struct ChatTemplate: Sendable {
    public let template: JinjaTemplate
    public let source: String
    public let bosToken: String?
    public let eosToken: String?

    public init(source: String, bosToken: String? = nil, eosToken: String? = nil) throws {
        template = try JinjaTemplate(source)
        self.source = source
        self.bosToken = bosToken
        self.eosToken = eosToken
    }

    /// The directory's template, or nil if it has none.
    public static func load(directory: URL) throws -> ChatTemplate? {
        var config: [String: Any] = [:]
        let configURL = directory.appendingPathComponent("tokenizer_config.json")
        if FileManager.default.fileExists(atPath: configURL.path) {
            guard let o = try JSONObject.parseDictionaries(Data(contentsOf: configURL)) as? [String: Any] else {
                throw ChatTemplateError.badConfig("tokenizer_config.json is not an object")
            }
            config = o
        }
        func token(_ key: String) -> String? {
            if let s = config[key] as? String { return s }
            return (config[key] as? [String: Any])?["content"] as? String
        }
        let file = directory.appendingPathComponent("chat_template.jinja")
        var source: String?
        if FileManager.default.fileExists(atPath: file.path) {
            source = try String(contentsOf: file, encoding: .utf8)
        } else if let s = config["chat_template"] as? String {
            source = s
        } else if let list = config["chat_template"] as? [[String: Any]] {
            let named = list.first { ($0["name"] as? String) == "default" } ?? list.first
            source = named?["template"] as? String
        }
        guard let source else { return nil }
        do {
            return try ChatTemplate(source: source, bosToken: token("bos_token"), eosToken: token("eos_token"))
        } catch {
            throw ChatTemplateError.badTemplate("\(error)")
        }
    }

    /// Renders `messages` (JSON-like: dictionaries or `JinjaObject`s) and
    /// `tools` (nil: None, as transformers without tools).
    public func render(messages: [Any], tools: [Any]? = nil, addGenerationPrompt: Bool = true,
                       options: [String: Any] = [:], now: Date? = nil) throws -> [JinjaTemplate.Segment] {
        var context: [String: Any] = [
            "messages": messages, "add_generation_prompt": addGenerationPrompt,
            "tools": tools.map { $0 as Any } ?? NSNull(), "documents": NSNull(),
            "bos_token": bosToken.map { $0 as Any } ?? NSNull(), "eos_token": eosToken.map { $0 as Any } ?? NSNull(),
        ]
        for (k, v) in options { context[k] = v }
        return try template.render(context, now: now)
    }

    /// The token ids of a prompt that asks for a reply, and where its lead-in
    /// to the reply starts ("<|im_start|>assistant..."; the prompt without
    /// `add_generation_prompt` ends there), or nil if that is not on a token's
    /// edge or the template writes no such lead-in.
    public func prompt(messages: [Any], tools: [Any]? = nil, tokenizer: any Tokenizer,
                       options: [String: Any] = [:]) throws -> (tokens: [Int], replyStart: Int?) {
        let now = Date()
        func encode(_ s: JinjaTemplate.Segment, _ text: String) throws -> [Int] {
            try tokenizer.encode(text, addBOS: false, allowSpecial: s.allowSpecial)
        }
        let all = try render(messages: messages, tools: tools, options: options, now: now)
        let tokens = try all.flatMap { try encode($0, $0.text) }
        guard let without = try? render(messages: messages, tools: tools, addGenerationPrompt: false, options: options, now: now),
              !without.isEmpty, without.count <= all.count,
              zip(without.dropLast(), all).allSatisfy({ $0.text == $1.text && $0.allowSpecial == $1.allowSpecial }) else { return (tokens, nil) }
        let i = without.count - 1, same = without[i], full = all[i]
        guard same.allowSpecial == full.allowSpecial, full.text.utf8.starts(with: same.text.utf8) else { return (tokens, nil) }
        var lead = try encode(full, String(decoding: full.text.utf8.dropFirst(same.text.utf8.count), as: UTF8.self))
        for s in all[(i + 1)...] { lead += try encode(s, s.text) }
        guard !lead.isEmpty, lead.count < tokens.count, tokens.suffix(lead.count) == lead[...] else { return (tokens, nil) }
        return (tokens, tokens.count - lead.count)
    }

    /// The prompt's token ids.
    public func encode(messages: [Any], tools: [Any]? = nil, tokenizer: any Tokenizer, addGenerationPrompt: Bool = true,
                       options: [String: Any] = [:]) throws -> [Int] {
        try render(messages: messages, tools: tools, addGenerationPrompt: addGenerationPrompt, options: options).flatMap {
            try tokenizer.encode($0.text, addBOS: false, allowSpecial: $0.allowSpecial)
        }
    }
}

public enum ChatTemplateError: Error, CustomStringConvertible {
    case badConfig(String)
    case badTemplate(String)

    public var description: String {
        switch self {
        case .badConfig(let why): "bad tokenizer config: \(why)"
        case .badTemplate(let why): "bad chat template: \(why)"
        }
    }
}

/// Where reasoning ends in generated text: the tokenizer's `<think>` and
/// `</think>` special tokens, if it has both.
public struct ReasoningMarkers: Sendable, Equatable {
    public let open: Int
    public let close: Int

    public init(open: Int, close: Int) {
        self.open = open
        self.close = close
    }

    public init?(tokenizer: any Tokenizer) {
        guard let open = tokenizer.specialID("<think>"), let close = tokenizer.specialID("</think>") else { return nil }
        self.init(open: open, close: close)
    }
}
