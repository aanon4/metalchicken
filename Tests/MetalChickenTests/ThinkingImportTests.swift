import Foundation
import Testing
@testable import MetalChicken

/// Thinking modes found in chat templates (`ThinkingImport`).
@Suite struct ThinkingImportTests {
    static func draft(_ source: String) throws -> ThinkingImport { try ThinkingImport(ChatTemplate(source: source)) }
    static func set(_ name: String, _ k: String, _ v: ModelOption.Value) -> ThinkingMode { .init(name: name, set: [k: v]) }
    static let body = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% if m.reasoning_content %}<think>{{ m.reasoning_content }}{% endif %}{% endfor %}"

    /// The lines of published templates that matter, and what they offer.
    @Test func findsWhatTemplatesOffer() throws {
        // Qwen3, SmolLM3: a switch, on by default; Qwen3.5: off by default.
        let off = [Self.set("Off", "enable_thinking", .bool(false)), ThinkingMode(name: "On")]
        #expect(try Self.draft(Self.body + "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}").modes == off)
        let smol = try Self.draft("{%- if enable_thinking is not defined -%}{%- set enable_thinking = true -%}{%- endif -%}{%- if enable_thinking -%}{%- set reasoning_mode = '/think' -%}{%- else -%}{%- set reasoning_mode = '/no_think' -%}{%- endif -%}{{ reasoning_mode }}" + Self.body)
        #expect(smol.modes == off && smol.notes.isEmpty)
        #expect(try Self.draft(Self.body + "{% if enable_thinking is defined and enable_thinking is true %}<think>{% else %}<think></think>{% endif %}").modes
                == [ThinkingMode(name: "Off"), Self.set("On", "enable_thinking", .bool(true))])
        // Muse Glimmer: four levels, the default the last.
        let muse = try Self.draft("{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}{{- raise_exception('no') -}}{%- endif -%}{{ reasoning_effort_map[reasoning_effort] }}" + Self.body)
        #expect(muse.modes == [Self.set("Low", "reasoning_effort", .text("low")), Self.set("Medium", "reasoning_effort", .text("medium")),
                               Self.set("High", "reasoning_effort", .text("high")), ThinkingMode(name: "Extra High")])
        // gpt-oss: any word is printed.
        let gpt = try Self.draft("{%- if reasoning_effort is not defined %}{%- set reasoning_effort = 'medium' %}{%- endif %}{{- 'Reasoning: ' + reasoning_effort }}" + Self.body)
        #expect(gpt.modes == [Self.set("Low", "reasoning_effort", .text("low")), ThinkingMode(name: "Medium"),
                              Self.set("High", "reasoning_effort", .text("high"))])
        #expect(gpt.notes.contains { $0.contains("any word") })
        // Dory2: a switch and a level that is a switch of its own.
        let dory = try Self.draft("{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}{%- set medium_effort = medium_effort if medium_effort is defined else False %}{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else True %}" + Self.body + "{% if medium_effort %}{efficient}{% endif %}<think>{% if not enable_thinking %}</think>{% endif %}")
        #expect(dory.modes == [Self.set("Off", "enable_thinking", .bool(false)), Self.set("Medium", "medium_effort", .bool(true)), ThinkingMode(name: "High")])
        #expect(dory.notes.count == 1 && dory.notes[0].hasPrefix("medium_effort"))
    }

    /// Qwen4's bundled template: two variables for one thing, levels renamed.
    @Test func qwen4AsDeclared() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/MetalChicken/ChatTemplates/qwen4.jinja")
        let d = try Self.draft(String(contentsOf: url, encoding: .utf8))
        let inst = try #require(try InstanceBook.bundled.get().instance(named: "qwen4-35b-a3b"))
        #expect(d.modes == inst.thinking)
        #expect(d.notes.contains { $0.contains("\"xhigh\"") } && d.notes.contains { $0.hasPrefix("Medium, the default") })
    }

    @Test func nothingToChooseAndGuesses() throws {
        #expect(try Self.draft(Self.body).modes.isEmpty)
        // Only earlier turns change: not a mode. An attribute is no variable.
        #expect(try Self.draft(Self.body + "{% if preserve_thinking and messages | length > 1 %}x{% endif %}").modes.isEmpty)
        #expect(try ThinkingImport.candidates("{{ m.reasoning_content }}{{ thinking }}{{ m['x'].effort }}{{ low_effort or thinking }}") == ["thinking", "low_effort"])
        let no = try Self.draft(Self.body + "{% if disable_thinking %}</think>{% endif %}")
        #expect(no.modes == [Self.set("Off", "disable_thinking", .bool(true)), ThinkingMode(name: "On")] && no.notes.count == 1)
        // Two different ways off: said, not chosen between.
        let two = try Self.draft(Self.body + "{% if thinking is defined and not thinking %}a{% endif %}{% if enable_reasoning is defined and not enable_reasoning %}b{% endif %}")
        #expect(two.modes.isEmpty && two.notes.contains { $0.contains("several ways") })
        let budget = try Self.draft(Self.body + "{% if thinking_budget is defined and thinking_budget is number and thinking_budget > 1 %}{{ thinking_budget }}{% endif %}")
        #expect(budget.notes.contains { $0.contains("number of tokens") })
    }

    /// Every declared list is what the model's own template gives (models here).
    @Test func declaredModesAreFound() throws {
        for e in ModelCatalog(gpuBudget: .max).entries {
            guard let c = e.copies.first, let t = try ChatTemplate.load(directory: c.directory) else { continue }
            #expect(try ThinkingImport(t).modes == e.thinking, "\(e.id)")
        }
    }

    /// The drafted instance has them, read from the hub with little else.
    @Test func draftedInstancesHaveThem() throws {
        let dir = try ImportCommandTests.copy("synthetic-qwen3") { $0["model_type"] = "newcomer" }
        try (Self.body + "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}")
            .write(to: dir.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        let want = [Self.set("Off", "enable_thinking", .bool(false)), ThinkingMode(name: "On")]
        let r = try ImportCommandTests.run(dir)
        let inst = try ModelInstance(name: "some-model", json: Data(contentsOf: r.out.appendingPathComponent("Instances/some-model.json")))
        #expect(inst.thinking == want)
        var c = ImportCommand(source: "org/Some-Model")
        let hub = ImportCommandTests.FolderHub(dir)
        c.hub = hub
        nonisolated(unsafe) var lines: [String] = []
        #expect(try c.thinking { lines.append($0) } == .checked)
        #expect(lines.contains { $0.contains(#"{"name": "Off", "set": {"enable_thinking": false}}"#) })
        let sizes = try ImportCommand.templateFiles.map { try FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).path) ? Data(contentsOf: dir.appendingPathComponent($0)).count : 0 }
        #expect(hub.read == sizes.reduce(0, +))
    }
}
