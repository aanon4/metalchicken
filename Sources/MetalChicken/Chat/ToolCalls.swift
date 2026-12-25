import Foundation

/// Tool calls as Qwen4 writes them (encoding_qwen4.py's
/// parse_assistant_response_ids, read, not run): `<tool_call>` and
/// `</tool_call>` control tokens around
/// `\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n`;
/// values that parse as JSON are JSON, others strings. Content is the text
/// before the first call; text between or after calls is dropped.
public struct ToolCallFormat: Sendable, Equatable {
    public let open: Int
    public let close: Int

    public init(open: Int, close: Int) {
        self.open = open
        self.close = close
    }

    /// The format, if the tokenizer has both control tokens and the chat
    /// template writes calls in it.
    public init?(tokenizer: any Tokenizer, template: ChatTemplate) {
        guard template.source.contains("<function="),
              let open = tokenizer.specialID("<tool_call>"), let close = tokenizer.specialID("</tool_call>") else { return nil }
        self.init(open: open, close: close)
    }

    public struct Call: Sendable, Equatable {
        public var name: String
        /// A JSON object, keys in the order written.
        public var arguments: String
    }

    /// The calls in `tokens` (from the first `open`), or nil if a call is
    /// unterminated or its markup does not parse.
    public func parse(_ tokens: [Int], tokenizer: any Tokenizer) -> [Call]? {
        var calls: [Call] = []
        var pos = tokens.firstIndex(of: open) ?? tokens.count
        while pos < tokens.count {
            guard let end = tokens[(pos + 1)...].firstIndex(of: close) else { return nil }
            let body = tokenizer.decode(Array(tokens[(pos + 1)..<end]), skipSpecialTokens: false)
            guard let call = Self.parseCall(body) else { return nil }
            calls.append(call)
            pos = tokens[(end + 1)...].firstIndex(of: open) ?? tokens.count
        }
        return calls
    }

    /// A response's tool section (from its first `open`): the calls, or the
    /// text as it came (special tokens kept) if they do not parse. A stop
    /// token that ended the response is not part of either.
    public func finish(_ tokens: [Int], endsWithStop: Bool, tokenizer: any Tokenizer) -> (calls: [Call]?, text: String) {
        let body = endsWithStop && tokens.count > 1 ? Array(tokens.dropLast()) : tokens
        if let calls = parse(body, tokenizer: tokenizer) { return (calls, "") }
        return (nil, tokenizer.decode(body, skipSpecialTokens: false))
    }

    // The encoder's _TOOLCALL_RE (fullmatch, DOTALL) and _PARAMETER_RE.
    private static let callPattern = try! NSRegularExpression(
        pattern: #"\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z"#, options: [.dotMatchesLineSeparators])
    private static let parameterPattern = try! NSRegularExpression(
        pattern: #"(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>"#, options: [.dotMatchesLineSeparators])

    /// One call's text between the control tokens.
    static func parseCall(_ body: String) -> Call? {
        let ns = body as NSString
        guard let m = callPattern.firstMatch(in: body, range: NSRange(location: 0, length: ns.length)) else { return nil }
        let name = ns.substring(with: m.range(at: 1))
        let inner = ns.substring(with: m.range(at: 2))
        let innerNS = inner as NSString
        var args = JDict([])
        for p in parameterPattern.matches(in: inner, range: NSRange(location: 0, length: innerNS.length)) {
            let key = innerNS.substring(with: p.range(at: 1))
            let raw = innerNS.substring(with: p.range(at: 2))
            let value = (try? JinjaObject.parse(Data(raw.utf8))).map { JValue(any: $0) } ?? .string(raw)
            args.set(.string(key), value)    // a repeated key keeps its place, takes the last value (Python dict)
        }
        guard let json = try? JRenderer.json(.dict(args), indent: nil, level: 0, item: ", ", key: ": ",
                                             sortKeys: false, ascii: false) else { return nil }
        return Call(name: name, arguments: json)
    }
}

extension Tokenizer {
    /// The id of a special token written as `text`, if it is one.
    func specialID(_ text: String) -> Int? {
        guard let ids = try? encode(text, addBOS: false, allowSpecial: true), ids.count == 1,
              let plain = try? encode(text, addBOS: false, allowSpecial: false), plain != ids else { return nil }
        return ids[0]
    }
}
