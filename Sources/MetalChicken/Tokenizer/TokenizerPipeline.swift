import Foundation

/// The parts of a tokenizer.json pipeline around a BPE model that
/// `BPETokenizer` supports, parsed as the tokenizers library reads them.
/// Two kinds of BPE share the merge code:
/// - byte-level (GPT-2 family): ByteLevel pre-tokenizer, symbols are bytes
///   mapped to printable characters;
/// - sentencepiece-style (Llama 2, Mistral, TinyLlama): symbols are Unicode
///   scalars, spaces become "▁" (Metaspace or a Replace normalizer), and
///   with byte_fallback a scalar missing from the vocabulary becomes its
///   UTF-8 bytes as `<0xXX>` tokens.
enum TokenizerPipeline {
    enum Normalizer: Equatable {
        case nfc
        /// Prepends the string to non-empty text (tokenizers' Prepend).
        case prepend(String)
        case replace(String, String)

        static func parse(_ any: Any?) throws -> [Normalizer] {
            guard let any, !(any is NSNull) else { return [] }
            guard let d = any as? [String: Any], let type = d["type"] as? String else {
                throw TokenizerError.unsupported("normalizer")
            }
            switch type {
            case "NFC": return [.nfc]
            case "Prepend":
                guard let p = d["prepend"] as? String else { throw TokenizerError.badFormat("Prepend normalizer") }
                return [.prepend(p)]
            case "Replace":
                return [try TokenizerPipeline.plainReplace(d, what: "Replace normalizer")]
            case "Sequence":
                return try ((d["normalizers"] as? [Any]) ?? []).flatMap { try parse($0) }
            default:
                throw TokenizerError.unsupported("normalizer \(type)")
            }
        }

        static func apply(_ steps: [Normalizer], _ text: String) -> String {
            var t = text
            for s in steps {
                switch s {
                case .nfc: t = t.precomposedStringWithCanonicalMapping
                case .prepend(let p): if !t.isEmpty { t = p + t }
                case .replace(let a, let b): t = t.replacingOccurrences(of: a, with: b)
                }
            }
            return t
        }
    }

    /// Replace with a plain string pattern (regex patterns are refused).
    static func plainReplace(_ d: [String: Any], what: String) throws -> Normalizer {
        guard let p = (d["pattern"] as? [String: Any])?["String"] as? String, !p.isEmpty,
              let c = d["content"] as? String
        else { throw TokenizerError.unsupported("\(what) without a plain string pattern") }
        return .replace(p, c)
    }

    enum Prepend: String { case always, first, never }

    enum PreTokenizer {
        /// The whole (normalized) text between added tokens is one word.
        case none
        /// Splitting steps applied in order (each to every piece of the
        /// one before), then byte-level symbols.
        case byteLevel([SplitStep])
        /// Spaces become `replacement`; it is prepended to text that does
        /// not start with it (`first`: only text at the input's start, not
        /// text after an added token); `split` cuts before each replacement.
        case metaspace(replacement: String, prepend: Prepend, split: Bool)

        var isByteLevel: Bool { if case .byteLevel = self { true } else { false } }

        static func parse(_ any: Any?) throws -> PreTokenizer {
            guard let any, !(any is NSNull) else { return .none }
            guard let pt = any as? [String: Any], let type = pt["type"] as? String else {
                throw TokenizerError.unsupported("pre_tokenizer")
            }
            if type == "Metaspace" { return try metaspace(pt) }
            return .byteLevel(try BPETokenizer.preTokenizerSteps(pt))
        }

        static func split(_ text: String, _ steps: ArraySlice<SplitStep>, _ body: (String) throws -> Void) rethrows {
            guard let step = steps.first else { return try body(text) }
            let rest = steps.dropFirst()
            try step.pieces(text) { try split($0, rest, body) }
        }

        static func metaspace(_ d: [String: Any]) throws -> PreTokenizer {
            let r = (d["replacement"] as? String) ?? "\u{2581}"
            // Older files: add_prefix_space (true = always).
            let scheme = (d["prepend_scheme"] as? String)
                ?? ((d["add_prefix_space"] as? Bool) == false ? "never" : "always")
            guard let p = Prepend(rawValue: scheme), r.unicodeScalars.count == 1 else {
                throw TokenizerError.unsupported("Metaspace \(scheme)")
            }
            return .metaspace(replacement: r, prepend: p, split: (d["split"] as? Bool) ?? true)
        }

        /// The words of one stretch of text between added tokens;
        /// `atStart`: it begins the input.
        func words(_ text: String, atStart: Bool, _ body: (String) throws -> Void) rethrows {
            switch self {
            case .none:
                if !text.isEmpty { try body(text) }
            case .byteLevel(let steps):
                try Self.split(text, steps[...], body)
            case .metaspace(let r, let prepend, let split):
                var t = text.replacingOccurrences(of: " ", with: r)
                if !t.isEmpty, !t.hasPrefix(r), prepend == .always || (prepend == .first && atStart) {
                    t = r + t
                }
                guard split else { if !t.isEmpty { try body(t) }; return }
                // MergedWithNext: each replacement starts a new word.
                let mark = r.unicodeScalars.first!
                var word = String.UnicodeScalarView()
                for s in t.unicodeScalars {
                    if s == mark, !word.isEmpty { try body(String(word)); word = .init() }
                    word.append(s)
                }
                if !word.isEmpty { try body(String(word)) }
            }
        }
    }

    /// One splitting pre-tokenizer step (tokenizers' Split / Punctuation).
    enum SplitStep {
        /// Regex pieces, with the text between matches unless `gaps` is false.
        case regex(NSRegularExpression, gaps: Bool)
        /// Punctuation characters apart from the rest; `contiguous`: a run
        /// of them is one piece (behavior Contiguous), else one each (Isolated).
        case punctuation(contiguous: Bool)
        /// Numeric characters (Rust's char::is_numeric: Nd, Nl, No) apart
        /// from the rest, one each (individual_digits) or in runs (Digits).
        case digits(contiguous: Bool)

        func pieces(_ text: String, _ body: (String) throws -> Void) rethrows {
            switch self {
            case .regex(let r, let gaps):
                try regexPieces(r, text, gaps: gaps, body)
            case .punctuation(let contiguous):
                try Self.classPieces(text, contiguous: contiguous, Self.isPunctuation, body)
            case .digits(let contiguous):
                try Self.classPieces(text, contiguous: contiguous, Self.isNumeric, body)
            }
        }

        /// Characters of a class apart from the rest: runs of the class as
        /// one piece (`contiguous`) or one each; other text in runs.
        static func classPieces(_ text: String, contiguous: Bool, _ inClass: (Unicode.Scalar) -> Bool,
                                _ body: (String) throws -> Void) rethrows {
                var piece = String.UnicodeScalarView(), inPunct = false
                for s in text.unicodeScalars {
                    let p = inClass(s)
                    if !piece.isEmpty && (p != inPunct || (p && !contiguous)) {
                        try body(String(piece)); piece = .init()
                    }
                    piece.append(s)
                    inPunct = p
                }
                if !piece.isEmpty { try body(String(piece)) }
        }

        static func isNumeric(_ s: Unicode.Scalar) -> Bool {
            switch s.properties.generalCategory {
            case .decimalNumber, .letterNumber, .otherNumber: return true
            default: return false
            }
        }

        /// tokenizers' is_punc: ASCII punctuation (symbols such as $ + < = > ^ ` | ~
        /// included) or a Unicode punctuation category (Pc Pd Ps Pe Pi Pf Po).
        static func isPunctuation(_ s: Unicode.Scalar) -> Bool {
            if s.isASCII {
                let v = s.value
                return (33...47).contains(v) || (58...64).contains(v) || (91...96).contains(v) || (123...126).contains(v)
            }
            switch s.properties.generalCategory {
            case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
                 .initialPunctuation, .finalPunctuation, .otherPunctuation: return true
            default: return false
            }
        }
    }

    enum DecodeStep: Equatable {
        case replace(String, String)
        case byteFallback
        case fuse
        /// Removes up to `start` leading and `stop` trailing `content`
        /// characters from each token.
        case strip(Character, start: Int, stop: Int)
        /// Metaspace decoder: replacement -> space; the first token loses
        /// a leading space unless the scheme is `never`.
        case metaspace(String, Prepend)

        static func parse(_ any: Any?) throws -> [DecodeStep] {
            guard let d = any as? [String: Any], let type = d["type"] as? String else {
                throw TokenizerError.unsupported("missing decoder")
            }
            switch type {
            case "Sequence":
                return try ((d["decoders"] as? [Any]) ?? []).flatMap { try parse($0) }
            case "Replace":
                guard case .replace(let a, let b) = try TokenizerPipeline.plainReplace(d, what: "Replace decoder") else { return [] }
                return [.replace(a, b)]
            case "ByteFallback": return [.byteFallback]
            case "Fuse": return [.fuse]
            case "Strip":
                guard let c = d["content"] as? String, c.count == 1 else {
                    throw TokenizerError.unsupported("Strip decoder content")
                }
                return [.strip(c.first!, start: (d["start"] as? Int) ?? 0, stop: (d["stop"] as? Int) ?? 0)]
            case "Metaspace":
                guard case .metaspace(let r, let p, _) = try PreTokenizer.metaspace(d) else { return [] }
                return [.metaspace(r, p)]
            default:
                throw TokenizerError.unsupported("decoder \(type)")
            }
        }

        /// The byte a `<0xXX>` token stands for.
        static func byteToken(_ s: String) -> UInt8? {
            let u = Array(s.utf8)
            guard u.count == 6, s.hasPrefix("<0x"), s.hasSuffix(">") else { return nil }
            return UInt8(String(decoding: u[3..<5], as: UTF8.self), radix: 16)
        }

        static func apply(_ steps: [DecodeStep], _ tokens: [String]) -> String {
            var t = tokens
            for step in steps {
                switch step {
                case .replace(let a, let b):
                    t = t.map { $0.replacingOccurrences(of: a, with: b) }
                case .byteFallback:
                    // Runs of byte tokens become their UTF-8 text, or one
                    // U+FFFD per byte if not valid UTF-8 (as tokenizers).
                    var out: [String] = [], run: [UInt8] = []
                    func flush() {
                        guard !run.isEmpty else { return }
                        if let s = String(validating: run, as: UTF8.self) {
                            out.append(s)
                        } else {
                            out += Array(repeating: "\u{FFFD}", count: run.count)
                        }
                        run.removeAll()
                    }
                    for s in t {
                        if let b = byteToken(s) { run.append(b) } else { flush(); out.append(s) }
                    }
                    flush()
                    t = out
                case .fuse:
                    t = [t.joined()]
                case .strip(let c, let start, let stop):
                    t = t.map { s in
                        var chars = Array(s)
                        var a = 0
                        while a < min(start, chars.count), chars[a] == c { a += 1 }
                        chars.removeFirst(a)
                        var z = 0
                        while z < min(stop, chars.count), chars[chars.count - 1 - z] == c { z += 1 }
                        chars.removeLast(z)
                        return String(chars)
                    }
                case .metaspace(let r, let p):
                    t = t.enumerated().map { i, s in
                        var x = s.replacingOccurrences(of: r, with: " ")
                        if i == 0, p != .never, x.hasPrefix(" ") { x.removeFirst() }
                        return x
                    }
                }
            }
            return t.joined()
        }
    }
}
