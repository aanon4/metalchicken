import Foundation

/// The thinking modes a chat template offers (an instance's "thinking"),
/// found by rendering: every variable named like thinking or effort is tried
/// with true, false and the usual level names, and what changes the prompt is
/// a mode. The one that changes nothing is the default. Names follow the chat
/// window's: Off, Low, Medium, High (whatever the template calls them), Off /
/// On for a switch. What rendering cannot settle is said in `notes`.
struct ThinkingImport {
    private(set) var modes: [ThinkingMode] = []
    private(set) var notes: [String] = []

    /// Level names templates use, by rank (0: no thinking).
    static let levels: [(name: String, rank: Double)] = [
        ("off", 0), ("none", 0), ("minimal", 1), ("low", 2), ("medium", 3), ("high", 4), ("xhigh", 5), ("max", 6)]
    static let labels: [Double: String] = [0: "Off", 1: "Minimal", 2: "Low", 3: "Medium", 4: "High", 5: "Extra High", 6: "Max"]
    /// Variables known to switch thinking; others named alike are a guess.
    static let switches: Set<String> = ["enable_thinking", "thinking", "enable_reasoning", "reasoning"]

    private typealias Prompt = [JinjaTemplate.Segment]
    private struct Found { var variable: String, value: ModelOption.Value, rank: Double, prompt: Prompt }

    init(_ template: ChatTemplate) throws {
        let now = Date(timeIntervalSince1970: 1_750_000_000)
        func render(_ set: [String: Any]) throws -> Prompt {
            try template.render(messages: [["role": "user", "content": "Hello"]], options: set, now: now)
        }
        let plain = try render([:])
        var found: [Found] = [], defaultRank: Double?
        for v in try Self.candidates(template.source) {
            func with(_ x: Any) -> Prompt? { try? render([v: x]) }
            let yes = with(true), no = with(false)
            // Levels: names told apart from a word that means nothing (nil:
            // refused). A template that prints the word takes any.
            let nonsense = "zqxj", other = with(nonsense)
            let prints = other?.contains { $0.text.contains(nonsense) } ?? false
            var named: [Found] = []
            for (name, rank) in Self.levels where !prints || ["low", "medium", "high"].contains(name) {
                guard let p = with(name), p != other, !named.contains(where: { $0.prompt == p }) else { continue }
                named.append(Found(variable: v, value: .text(name), rank: rank, prompt: p))
            }
            if !named.isEmpty {
                if let d = named.first(where: { $0.prompt == plain }) { defaultRank = d.rank }
                found += named.filter { $0.prompt != plain }
                if prints { notes.append("\(v): the template prints any word, so low, medium and high are assumed: check the model's documentation") }
            }
            // A switch.
            let on = yes.map { $0 != plain } ?? false, off = no.map { $0 != plain } ?? false
            if on || off, named.isEmpty || no != nil {
                if let level = Self.levels.first(where: { l in l.rank > 0 && v.split(separator: "_").contains { $0 == l.name } }) {
                    if on, let yes { found.append(Found(variable: v, value: .bool(true), rank: level.rank, prompt: yes)) }
                    notes.append("\(v): taken for \(Self.labels[level.rank]!) by its name: check")
                } else {
                    // no_thinking, disable_thinking: true is off.
                    let inverted = v.split(separator: "_").contains { ["no", "disable", "skip", "without"].contains($0) }
                    if on, let yes { found.append(Found(variable: v, value: .bool(true), rank: inverted ? 0 : 3.5, prompt: yes)) }
                    if off, let no { found.append(Found(variable: v, value: .bool(false), rank: inverted ? 3.5 : 0, prompt: no)) }
                    if on, !off { defaultRank = defaultRank ?? (inverted ? 3.5 : 0) }
                    if !Self.switches.contains(v) { notes.append("\(v): taken for a switch of thinking by its name: check") }
                }
            }
            if v.contains("budget"), let p = with(1024), p != plain, p != yes {
                notes.append("\(v): a number of tokens, which modes do not cover")
            }
        }
        // One of each prompt, from the variable that gives the most of them.
        let count = Dictionary(grouping: found, by: \.variable).mapValues(\.count)
        found = found.enumerated().sorted { (count[$0.element.variable]!, -$0.offset) > (count[$1.element.variable]!, -$1.offset) }.map(\.element)
        var seen: [Prompt] = [plain], kept: [Found] = []
        for f in found where !seen.contains(f.prompt) { seen.append(f.prompt); kept.append(f) }
        guard !kept.isEmpty else { return }

        // The default without a level of its own thinks in full: after
        // medium, before anything called high.
        let ranks = (kept.map { ($0.rank, [$0.variable: $0.value]) } + [(defaultRank ?? 3.5, [:])]).sorted { $0.0 < $1.0 }
        let active = ranks.filter { $0.0 > 0 }
        guard ranks.count - active.count <= 1 else {
            notes.append("several ways to turn thinking off, with different prompts: " + kept.filter { $0.rank == 0 }.map(\.variable).joined(separator: ", "))
            return
        }
        let names = Self.names(active.map(\.0), off: active.count < ranks.count)
        guard Set(names).count == names.count else {
            notes.append("levels that cannot be told apart by name: " + kept.map { "\($0.variable)=\($0.value)" }.joined(separator: ", "))
            return
        }
        modes = zip(ranks, (active.count < ranks.count ? ["Off"] : []) + names).map { ThinkingMode(name: $1, set: $0.1) }
        for m in modes {
            guard case .text(let s)? = m.set.values.first, let own = Self.levels.first(where: { $0.name == s }),
                  Self.labels[own.rank] != m.name else { continue }
            notes.append("\(m.name) is the template's \"\(s)\"")
        }
        if let d = defaultRank, let own = Self.labels[d], let shown = modes.first(where: \.set.isEmpty)?.name, d > 0, shown != own {
            notes.append("\(shown), the default, is the template's \"\(Self.levels.first { $0.rank == d }!.name)\"")
        }
    }

    /// Names for the levels that think, least first.
    static func names(_ ranks: [Double], off: Bool) -> [String] {
        if ranks.count == 1, off { return ["On"] }
        // Up to three levels fit Low, Medium, High where their own names go
        // past High (Qwen4: low, high, xhigh).
        if ranks.last! > 4, ranks.count <= 3, ranks.first! >= 2 { return Array(["Low", "Medium", "High"].suffix(ranks.count)) }
        return ranks.map { r in labels[r] ?? (ranks.contains(4) ? "Medium" : "High") }
    }

    /// Names the template reads that may be about thinking (never attributes:
    /// `message.reasoning_content`). Its own variables may be among them;
    /// setting those changes nothing.
    static func candidates(_ source: String) throws -> [String] {
        let t = try JLexer(source).tokens().map(\.tok)
        var out: [String] = []
        for (i, x) in t.enumerated() {
            guard case .name(let n) = x, i == 0 || t[i - 1] != .op("."), !out.contains(n) else { continue }
            if ["think", "reason", "effort"].contains(where: n.lowercased().contains) { out.append(n) }
        }
        return out
    }

    /// The modes as an instance file has them.
    var json: [[String: Any]] {
        modes.map { m in
            var o: [String: Any] = ["name": m.name]
            if !m.set.isEmpty { o["set"] = m.set.mapValues(\.json) }
            return o
        }
    }

    /// The modes, a line each, to paste into an instance file.
    var lines: [String] {
        modes.map { m in
            guard let (k, v) = m.set.first else { return "{\"name\": \"\(m.name)\"}" }
            if case .text(let s) = v { return "{\"name\": \"\(m.name)\", \"set\": {\"\(k)\": \"\(s)\"}}" }
            return "{\"name\": \"\(m.name)\", \"set\": {\"\(k)\": \(v)}}"
        }
    }

    /// Says what was found.
    func report(_ log: (String) -> Void) {
        if modes.isEmpty { log("thinking       nothing to choose") }
        for (i, l) in lines.enumerated() { log((i == 0 ? "thinking       " : "               ") + l + (modes[i].set.isEmpty ? "   (the default)" : "")) }
        for n in notes { log("thinking?      \(n)") }
    }
}
