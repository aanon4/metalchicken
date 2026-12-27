import Foundation
import Testing
@testable import MetalChicken

/// Chat templates to token ids with the real tokenizers: Moonlight's
/// template as transformers tokenizes it, our Qwen4 template as Qwen4's
/// encoder does (segment by segment). Skip without the tokenizers.
@Suite(.enabled(if: TiktokenFixtures.available))
struct ChatTemplateTests {
    static let moonlightCases = ChatFixtures.jinja.indices.filter { ChatFixtures.jinja[$0]["name"] as? String == "moonlight" }

    @Test("Moonlight's template from its tokenizer config", arguments: moonlightCases)
    func moonlight(_ i: Int) throws {
        let c = ChatFixtures.jinja[i]
        let dir = TiktokenFixtures.dir("moonlight-16b-a3b")
        let template = try #require(try ChatTemplate.load(directory: dir))
        #expect(template.bosToken == "[BOS]" && template.eosToken == "[EOS]")
        let ctx = (c["context"] as! JinjaObject).context
        let tok = TiktokenFixtures.tokenizers["moonlight-16b-a3b"]!
        let ids = try template.encode(messages: ctx["messages"] as! [Any], tokenizer: tok,
                                      addGenerationPrompt: ctx["add_generation_prompt"] as! Bool)
        #expect(ids == (c["ids"] as! [Any]).map { $0 as! Int })
        #expect(try template.render(messages: ctx["messages"] as! [Any],
                                    addGenerationPrompt: ctx["add_generation_prompt"] as! Bool)
            .map(\.text).joined() == c["output"] as! String)
    }

    @Test("Qwen4's template gives the encoder's token ids", arguments: ChatFixtures.qwen4.indices)
    func qwen4(_ i: Int) throws {
        let c = ChatFixtures.qwen4[i]
        guard let expected = c["ids"] as? [Any] else { return }
        let template = try ChatTemplate(source: String(contentsOf: TestPaths.root
            .appendingPathComponent("Sources/MetalChicken/ChatTemplates/qwen4.jinja"), encoding: .utf8))
        var ctx = (c["context"] as! JinjaObject).context
        let messages = ctx.removeValue(forKey: "messages") as! [Any]
        let gen = ctx.removeValue(forKey: "add_generation_prompt") as? Bool ?? false
        let ids = try template.encode(messages: messages, tokenizer: TiktokenFixtures.tokenizers["qwen4-35b-a3b"]!,
                                      addGenerationPrompt: gen, options: ctx)
        #expect(ids == expected.map { $0 as! Int })
    }

    @Test func reasoningMarkers() throws {
        let qwen = TiktokenFixtures.tokenizers["qwen4-35b-a3b"]!
        let markers = try #require(ReasoningMarkers(tokenizer: qwen))
        #expect(try qwen.encode("<think>", addBOS: false, allowSpecial: true) == [markers.open])
        #expect(try qwen.encode("</think>", addBOS: false, allowSpecial: true) == [markers.close])
        #expect(qwen.isSpecial(markers.open) && qwen.isSpecial(markers.close))
    }

    @Test func loadsTemplateFiles() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("chat-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(try ChatTemplate.load(directory: dir) == nil)
        let config = dir.appendingPathComponent("tokenizer_config.json")
        try Data(#"{"bos_token": {"content": "<s>"}, "eos_token": "</s>", "chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D{{ bos_token }}"}]}"#.utf8).write(to: config)
        var t = try #require(try ChatTemplate.load(directory: dir))
        #expect(try t.render(messages: []).map(\.text).joined() == "D<s>")
        #expect(t.eosToken == "</s>")
        try Data("F{{ messages | length }}".utf8).write(to: dir.appendingPathComponent("chat_template.jinja"))
        t = try #require(try ChatTemplate.load(directory: dir))
        #expect(try t.render(messages: [["role": "user"]]).map(\.text).joined() == "F1")
    }
}
