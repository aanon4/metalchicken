import Foundation
import Testing
@testable import MetalChicken

/// Qwen4 tool-call parsing (the encoder's regexes), on text and on the
/// real tokenizer's ids for calls our template wrote.
struct ToolCallTests {
    typealias Call = ToolCallFormat.Call

    @Test func parsesCallMarkup() {
        let body = "\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
            + "<parameter=opts>\n{\"unit\": \"C\", \"hours\": [1, 2.5]}\n</parameter>\n<parameter=note>\nline 1\nline 2\n</parameter>\n"
            + "<parameter=flag>\ntrue\n</parameter>\n<parameter=raw>\n18 apples\n</parameter>\n</function>\n"
        #expect(ToolCallFormat.parseCall(body) == Call(
            name: "get_weather",
            arguments: #"{"city": "São Paulo", "days": 3, "opts": {"unit": "C", "hours": [1, 2.5]}, "note": "line 1\nline 2", "flag": true, "raw": "18 apples"}"#))
        // No parameters; CRLF line ends; a repeated key keeps its place and takes the last value.
        #expect(ToolCallFormat.parseCall("\n<function=now>\n</function>\n") == Call(name: "now", arguments: "{}"))
        #expect(ToolCallFormat.parseCall("\r\n<function=f>\r\n<parameter=a>\r\n1\r\n</parameter>\r\n</function>\r\n")
            == Call(name: "f", arguments: #"{"a": 1}"#))
        #expect(ToolCallFormat.parseCall("\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nx\n</parameter>\n<parameter=a>\n2\n</parameter>\n</function>\n")
            == Call(name: "f", arguments: #"{"a": 2, "b": "x"}"#))
        // Not the format: nil.
        for bad in ["<function=f>\n</function>\n", "\n<function=f>\n</function>", "\n<function=f>\n</function>\nextra", "\nhello\n"] {
            #expect(ToolCallFormat.parseCall(bad) == nil, "\(bad)")
        }
    }

    /// Calls split by their control tokens: text between and after calls is
    /// dropped; an unterminated or malformed call fails the whole parse.
    @Test func splitsByControlTokens() {
        let tok = CompletionServerTests.ByteTokenizer(specials: ["<tool_call>": 300, "</tool_call>": 301])
        let format = ToolCallFormat(open: 300, close: 301)
        func ids(_ s: String) -> [Int] { try! tok.encode(s, addBOS: false, allowSpecial: true) }
        let one = "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        let two = "<tool_call>\n<function=b>\n</function>\n</tool_call>"
        #expect(format.parse(ids(one + "\n\nnoise " + two + "\n"), tokenizer: tok)
            == [Call(name: "a", arguments: #"{"x": 1}"#), Call(name: "b", arguments: "{}")])
        #expect(format.parse(ids(one + two.dropLast(12)), tokenizer: tok) == nil)
        #expect(format.parse(ids("<tool_call>\nnot a call\n</tool_call>"), tokenizer: tok) == nil)
        #expect(format.parse([], tokenizer: tok) == [])
        // At the end of a response: calls, or the text as it came, without
        // the stop token that ended it (here id 0, a NUL byte).
        let cut = ids(one + two.dropLast(12))
        #expect(format.finish(ids(one) + [0], endsWithStop: true, tokenizer: tok).calls == [Call(name: "a", arguments: #"{"x": 1}"#)])
        #expect(format.finish(cut + [0], endsWithStop: true, tokenizer: tok) == (nil, one + two.dropLast(12)))
        #expect(format.finish(cut, endsWithStop: false, tokenizer: tok) == (nil, one + two.dropLast(12)))
    }

    @Test(.enabled(if: TiktokenFixtures.available))
    func roundTripsTheTemplatesCalls() throws {
        let tok = TiktokenFixtures.tokenizers["qwen4-35b-a3b"]!
        let template = try ChatTemplate(source: String(contentsOf: TestPaths.root
            .appendingPathComponent("Sources/MetalChicken/ChatTemplates/qwen4.jinja"), encoding: .utf8))
        let format = try #require(ToolCallFormat(tokenizer: tok, template: template))
        let tools: [Any] = [["type": "function", "function": ["name": "get_weather"]]]
        let calls: [Any] = [
            ["id": "1", "function": ["name": "get_weather",
                                     "arguments": JinjaObject([("city", "Zürich"), ("days", 2), ("opts", JinjaObject([("u", "C")]))])]],
            ["id": "2", "function": ["name": "noop", "arguments": [String: Any]()]],
        ]
        let messages: [Any] = [["role": "user", "content": "hi"], ["role": "assistant", "content": "Checking.", "tool_calls": calls],
                               ["role": "tool", "tool_call_id": "1", "content": "sunny"]]
        let ids = try template.encode(messages: messages, tools: tools, tokenizer: tok, addGenerationPrompt: false)
        // The tools block's example call comes first.
        #expect(format.parse(ids, tokenizer: tok) == [
            Call(name: "{function-name}", arguments: #"{"{parameter-name}": "{parameter-value}"}"#),
            Call(name: "get_weather", arguments: #"{"city": "Zürich", "days": 2, "opts": {"u": "C"}}"#),
            Call(name: "noop", arguments: "{}"),
        ])
        // No format without the control tokens, or for a template that writes no calls.
        #expect(ToolCallFormat(tokenizer: tok, template: try ChatTemplate(source: "{{ messages }}")) == nil)
        #expect(ToolCallFormat(tokenizer: CompletionServerTests.ByteTokenizer(), template: template) == nil)
    }
}
