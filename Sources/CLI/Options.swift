import Foundation

/// What each command takes: checked before it runs, so that a mistyped
/// option is an error, not ignored or read as text.
struct CommandOptions {
    enum Value { case none, text, count, number }     // count: 0, 1, ...; number: 0 or more
    var options: [String: Value] = [:]
    /// Words that are not options (after the command).
    var words = 0...1
    var repeatable: Set<String> = []

    static let commands: [String: CommandOptions] = [
        "info": .init(words: 0...0),
        "selftest": .init(words: 0...0),
        "models": .init(options: ["--all": .none, "--dir": .text], words: 0...0, repeatable: ["--dir"]),
        "instances": .init(options: ["--all": .none, "--dir": .text], words: 0...0, repeatable: ["--dir"]),
        "get": .init(options: ["--format": .text, "--draft-only": .none], words: 1...1),
        "convert": .init(options: ["--linears": .none, "--head": .none, "--fitted": .none, "--floats": .none, "--source": .text,
                                   "--chat-template": .text], words: 2...2),
        "inspect": .init(options: ["--json": .none], words: 1...1),
        "import": .init(options: ["--no-check": .none, "--output": .text, "--hide": .text, "--verbose": .none,
                                 "--thinking-only": .none], words: 1...1),
        "generate": .init(options: ["-n": .count, "--no-lock": .none, "--no-speculative": .none, "--draft-vocab": .count, "--draft-model": .text,
                                    "--loops": .count, "--temperature": .number, "--top-k": .count, "--top-p": .number, "--seed": .count],
                          words: 2...Int.max),
        "serve": .init(options: ["--host": .text, "--port": .count, "--context": .count, "--chunk": .count, "--sessions": .count,
                                 "--name": .text, "--no-lock": .none, "--no-speculative": .none, "--speculate": .count,
                                 "--draft-vocab": .count, "--draft-model": .text, "--no-prefix-cache": .none, "--prefix-cache-mb": .count,
                                 "--prefix-cache-disk-mb": .count, "--prefix-cache-dir": .text, "--no-preemption": .none,
                                 "--time-slice": .number, "--idle-unlock": .number, "--loops": .count], words: 1...1),
        "profile": .init(options: ["--chunk": .count, "--sessions": .text, "--loops": .count], words: 1...2),
        "tune": .init(options: ["--dry-run": .none, "--output": .text], words: 1...1),
        // tokenize: everything after the model is text.
    ]

    /// "-n", "--top-k"; not "-", "-5" or a quoted sentence.
    static func looksLikeOption(_ s: String) -> Bool {
        s.range(of: "^--?[A-Za-z][A-Za-z0-9-]*(=.*)?$", options: .regularExpression) != nil
    }

    /// What is wrong with `arguments` (after the command), nil if nothing.
    /// Words after a lone "--" are never options.
    func problem(_ arguments: [String]) -> String? {
        var i = 0, count = 0
        var seen: Set<String> = []
        while i < arguments.count {
            let a = arguments[i]
            i += 1
            if a == "--" { count += arguments.count - i; break }
            guard let kind = options[a] else {
                if Self.looksLikeOption(a) {
                    return "unknown option '\(a)'" + (options.isEmpty ? "" : " (options: \(options.keys.sorted().joined(separator: ", ")))")
                        + (words.upperBound == .max ? "; for text that starts with '-', put -- before it" : "")
                }
                count += 1
                continue
            }
            guard seen.insert(a).inserted || repeatable.contains(a) else { return "\(a) is given twice" }
            if kind == .none { continue }
            guard i < arguments.count, options[arguments[i]] == nil, arguments[i] != "--" else { return "\(a) needs a value" }
            let v = arguments[i]
            i += 1
            switch kind {
            case .count where UInt64(v) == nil || (a != "--seed" && Int(v) == nil):
                return "\(a) needs a whole number, not '\(v)'"
            case .number where !(Double(v).map { $0 >= 0 && $0.isFinite } ?? false):
                return "\(a) needs a number of 0 or more, not '\(v)'"
            default: break
            }
        }
        if count < words.lowerBound { return "missing argument (metalchicken help lists them)" }
        if count > words.upperBound { return "too many arguments" }
        return nil
    }
}
