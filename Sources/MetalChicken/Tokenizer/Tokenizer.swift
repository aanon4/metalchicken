import Foundation

/// A text tokenizer. Implementations: `BPETokenizer` (Hugging Face
/// tokenizer.json, byte-level BPE) and `TiktokenTokenizer` (tiktoken rank
/// files, e.g. Kimi / Moonlight).
public protocol Tokenizer: AnyObject, Sendable {
    var bosTokenID: Int? { get }
    var eosTokenID: Int? { get }
    /// One past the largest token ID this tokenizer can produce.
    var vocabSize: Int { get }
    /// Encodes text. With `allowSpecial`, special tokens written literally
    /// in the text are emitted as their IDs (the reference tokenizers'
    /// default); without, they are encoded as ordinary text (tiktoken's
    /// `encode(text, disallowed_special=())`: data that must not inject
    /// control tokens).
    func encode(_ text: String, addBOS: Bool, allowSpecial: Bool) throws -> [Int]
    /// Decodes IDs to text; invalid UTF-8 sequences become U+FFFD.
    func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String
    /// Decodes IDs that continue earlier text (generated tokens after a
    /// prompt): decoders that strip a leading space at the start of a text
    /// (sentencepiece-style) keep it, as incremental detokenizers do.
    func decode(_ ids: [Int], skipSpecialTokens: Bool, continuation: Bool) -> String
    func isSpecial(_ id: Int) -> Bool
    /// The bytes one token stands for (a special token: its text's UTF-8;
    /// a byte-level token may be part of a character).
    func tokenBytes(_ id: Int) -> [UInt8]
}

extension Tokenizer {
    public func encode(_ text: String) throws -> [Int] { try encode(text, addBOS: false, allowSpecial: true) }
    public func encode(_ text: String, addBOS: Bool) throws -> [Int] {
        try encode(text, addBOS: addBOS, allowSpecial: true)
    }
    public func decode(_ ids: [Int]) -> String { decode(ids, skipSpecialTokens: false) }
    public func decode(_ ids: [Int], skipSpecialTokens: Bool, continuation: Bool) -> String {
        decode(ids, skipSpecialTokens: skipSpecialTokens)
    }
    /// Default: the token's decoded text (exact only for whole characters).
    public func tokenBytes(_ id: Int) -> [UInt8] { Array(decode([id]).utf8) }
}

/// Picks the tokenizer for a model directory: `tokenizer.json` if present,
/// else a tiktoken model described by `tokenizer_config.json`.
public func loadTokenizer(directory: URL) throws -> any Tokenizer {
    let fm = FileManager.default
    let json = directory.appendingPathComponent("tokenizer.json")
    if fm.fileExists(atPath: json.path) {
        return try BPETokenizer(contentsOf: json)
    }
    if fm.fileExists(atPath: directory.appendingPathComponent("tiktoken.model").path) {
        return try TiktokenTokenizer(directory: directory)
    }
    throw TokenizerError.badFormat("no tokenizer.json or tiktoken.model in \(directory.path)")
}

// MARK: - Shared pieces

/// Splits text around literal occurrences of special/added tokens
/// (longest match first, leftmost first).
struct SpecialTokenSplitter {
    private let regex: NSRegularExpression?
    private let ids: [ExactString: Int]

    init(_ tokens: [ExactString: Int]) throws {
        ids = tokens
        let alternatives = tokens.keys.map(\.string).sorted { $0.count != $1.count ? $0.count > $1.count : $0 < $1 }
            .map(NSRegularExpression.escapedPattern(for:))
        regex = alternatives.isEmpty ? nil : try NSRegularExpression(pattern: alternatives.joined(separator: "|"))
    }

    func split(_ text: String, ordinary: (String) throws -> Void, special: (Int) -> Void) rethrows {
        let ns = text as NSString
        var cursor = 0
        if let regex {
            for m in regex.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
                if m.range.location > cursor {
                    try ordinary(ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor)))
                }
                special(ids[ExactString(ns.substring(with: m.range))]!)
                cursor = m.range.location + m.range.length
            }
        }
        if cursor < ns.length { try ordinary(ns.substring(from: cursor)) }
    }
}

/// Regex pre-tokenization with "Isolated" semantics: every match is a piece,
/// and so is any text between matches.
/// The regex's matches of `text` in order, and (with `gaps`, as a Split
/// pre-tokenizer's "Isolated") the text between them; without `gaps` that
/// text is dropped (inverted "Removed": the matches are the pieces).
func regexPieces(_ regex: NSRegularExpression, _ text: String, gaps: Bool = true,
                 _ body: (String) throws -> Void) rethrows {
    let ns = text as NSString
    var cursor = 0
    for m in regex.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
        if gaps, m.range.location > cursor {
            try body(ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor)))
        }
        if m.range.length > 0 { try body(ns.substring(with: m.range)) }
        cursor = m.range.location + m.range.length
    }
    if gaps, cursor < ns.length { try body(ns.substring(from: cursor)) }
}

/// Small thread-safe memo of word -> token IDs.
final class EncodeCache: @unchecked Sendable {
    private var store: [ExactString: [Int]] = [:]   // exact: see ExactString
    private let lock = NSLock()
    private let limit: Int

    init(limit: Int = 100_000) { self.limit = limit }

    func get(_ key: String) -> [Int]? {
        lock.lock(); defer { lock.unlock() }
        return store[ExactString(key)]
    }
    func put(_ key: String, _ value: [Int]) {
        lock.lock(); defer { lock.unlock() }
        if store.count >= limit { store.removeAll(keepingCapacity: true) }
        store[ExactString(key)] = value
    }
}
