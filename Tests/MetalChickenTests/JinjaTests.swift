import Foundation
import Testing
@testable import MetalChicken

/// Fixture cases from tools/reference/chat_fixtures.py, parsed keeping key
/// order (templates see dicts in their JSON order, as in Python).
enum ChatFixtures {
    static func load(_ file: String) -> [JinjaObject] {
        let url = TestPaths.reference("chat").appendingPathComponent(file)
        return try! JinjaObject.parse(Data(contentsOf: url)) as! [Any] as! [JinjaObject]
    }

    static let jinja = load("jinja_cases.json")
    static let qwen4 = load("qwen4_cases.json")
}

extension JinjaObject {
    /// A context for JinjaTemplate.render (top-level names only).
    var context: [String: Any] { Dictionary(pairs, uniquingKeysWith: { $1 }) }
}

struct JinjaTests {
    @Test("Renders as transformers' Jinja environment", arguments: ChatFixtures.jinja.indices)
    func matchesTransformers(_ i: Int) throws {
        let c = ChatFixtures.jinja[i]
        let source = c["template"] as! String
        let context = (c["context"] as! JinjaObject).context
        if let expected = c["output"] as? String {
            let t = try JinjaTemplate(source)
            #expect(try t.renderString(context) == expected, "\(source)")
        } else {
            #expect(throws: (any Error).self, "\(source) should fail: \(c["error"]!)") {
                try JinjaTemplate(source).renderString(context)
            }
        }
    }

    @Test("Raised errors carry the template's message")
    func raiseMessage() throws {
        #expect(throws: JinjaError.raised("stop here")) {
            try JinjaTemplate("a{{ raise_exception('stop here') }}").render([:])
        }
    }

    @Test("Data values are their own segments; template text merges")
    func segments() throws {
        let t = try JinjaTemplate("<a>{{ x | data }}{{ y | data }}<b>{{ 'c' }}<d>{{ z }}")
        let s = try t.render(["x": "one", "y": "two", "z": "three"])
        #expect(s == [.init("<a>", allowSpecial: true), .init("one", allowSpecial: false),
                      .init("two", allowSpecial: false), .init("<b>c<d>three", allowSpecial: true)])
    }

    static let qwen4Template = try! JinjaTemplate(String(contentsOf: TestPaths.root
        .appendingPathComponent("Sources/MetalChicken/ChatTemplates/qwen4.jinja"), encoding: .utf8))

    @Test("Qwen4 template gives the encoder's segments", arguments: ChatFixtures.qwen4.indices)
    func qwen4Segments(_ i: Int) throws {
        let c = ChatFixtures.qwen4[i]
        let context = (c["context"] as! JinjaObject).context
        if let expected = c["segments"] as? [Any] {
            let segs = expected.map { s -> JinjaTemplate.Segment in
                let p = s as! [Any]
                return .init(p[0] as! String, allowSpecial: p[1] as! Bool)
            }
            #expect(try Self.qwen4Template.render(context) == segs)
        } else {
            #expect(throws: JinjaError.self) { try Self.qwen4Template.render(context) }
        }
    }
}
