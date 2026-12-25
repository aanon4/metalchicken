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
    public let bosToken: String?
    public let eosToken: String?

    public init(source: String, bosToken: String? = nil, eosToken: String? = nil) throws {
        template = try JinjaTemplate(source)
        self.bosToken = bosToken
        self.eosToken = eosToken
    }

    /// The directory's template, or nil if it has none.
    public static func load(directory: URL) throws -> ChatTemplate? {
        var config: [String: Any] = [:]
        let configURL = directory.appendingPathComponent("tokenizer_config.json")
        if FileManager.default.fileExists(atPath: configURL.path) {
            guard let o = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any] else {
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

    /// Renders `messages` (JSON-like: dictionaries or `JinjaObject`s).
    public func render(messages: [Any], addGenerationPrompt: Bool = true,
                       options: [String: Any] = [:]) throws -> [JinjaTemplate.Segment] {
        var context: [String: Any] = [
            "messages": messages, "add_generation_prompt": addGenerationPrompt,
            "tools": NSNull(), "documents": NSNull(),
            "bos_token": bosToken.map { $0 as Any } ?? NSNull(), "eos_token": eosToken.map { $0 as Any } ?? NSNull(),
        ]
        for (k, v) in options { context[k] = v }
        return try template.render(context)
    }

    /// The prompt's token ids.
    public func encode(messages: [Any], tokenizer: any Tokenizer, addGenerationPrompt: Bool = true,
                       options: [String: Any] = [:]) throws -> [Int] {
        try render(messages: messages, addGenerationPrompt: addGenerationPrompt, options: options).flatMap {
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
        func special(_ s: String) -> Int? {
            guard let ids = try? tokenizer.encode(s, addBOS: false, allowSpecial: true), ids.count == 1,
                  let plain = try? tokenizer.encode(s, addBOS: false, allowSpecial: false), plain != ids else { return nil }
            return ids[0]
        }
        guard let open = special("<think>"), let close = special("</think>") else { return nil }
        self.init(open: open, close: close)
    }
}
