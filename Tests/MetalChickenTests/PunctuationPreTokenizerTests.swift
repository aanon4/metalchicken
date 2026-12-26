import Foundation
import Testing
@testable import MetalChicken

/// The Punctuation pre-tokenizer step (Falcon-H1's tokenizer), against the
/// tokenizers library's `pre_tokenizers.Punctuation` on the same texts.
@Suite struct PunctuationPreTokenizerTests {
    static let texts = ["Hello!! world...", "a+b=c; $5 (ok)?", "«quote» — dash–here", "x__y--z", "no punctuation",
                        "!!!", "e.g., «ok»…"]
    static func pieces(_ contiguous: Bool) -> [[String]] {
        texts.map { t in
            var out: [String] = []
            TokenizerPipeline.SplitStep.punctuation(contiguous: contiguous).pieces(t) { out.append($0) }
            return out
        }
    }

    @Test func isolated() {
        #expect(Self.pieces(false) == [
            ["Hello", "!", "!", " world", ".", ".", "."], ["a", "+", "b", "=", "c", ";", " ", "$", "5 ", "(", "ok", ")", "?"],
            ["«", "quote", "»", " ", "—", " dash", "–", "here"], ["x", "_", "_", "y", "-", "-", "z"], ["no punctuation"],
            ["!", "!", "!"], ["e", ".", "g", ".", ",", " ", "«", "ok", "»", "…"]])
    }

    @Test func contiguous() {
        #expect(Self.pieces(true) == [
            ["Hello", "!!", " world", "..."], ["a", "+", "b", "=", "c", ";", " ", "$", "5 ", "(", "ok", ")?"],
            ["«", "quote", "»", " ", "—", " dash", "–", "here"], ["x", "__", "y", "--", "z"], ["no punctuation"],
            ["!!!"], ["e", ".", "g", ".,", " ", "«", "ok", "»…"]])
    }
}

/// The Digits pre-tokenizer step (StarCoder2's tokenizer), against the
/// tokenizers library's `pre_tokenizers.Digits` (0.23.3) on the same texts:
/// Unicode numbers (Nd, Nl, No) count, not only ASCII digits.
@Suite struct DigitsPreTokenizerTests {
    static let texts = ["abc123def", "x = 3.14159;", "٣٤ and ½ and Ⅻ", "2026-12-26", "no digits", "007"]
    static func pieces(_ contiguous: Bool) -> [[String]] {
        texts.map { t in
            var out: [String] = []
            TokenizerPipeline.SplitStep.digits(contiguous: contiguous).pieces(t) { out.append($0) }
            return out
        }
    }

    @Test func individual() {
        #expect(Self.pieces(false) == [
            ["abc", "1", "2", "3", "def"], ["x = ", "3", ".", "1", "4", "1", "5", "9", ";"],
            ["٣", "٤", " and ", "½", " and ", "Ⅻ"], ["2", "0", "2", "6", "-", "1", "2", "-", "2", "6"], ["no digits"],
            ["0", "0", "7"]])
    }

    @Test func contiguous() {
        #expect(Self.pieces(true) == [
            ["abc", "123", "def"], ["x = ", "3", ".", "14159", ";"], ["٣٤", " and ", "½", " and ", "Ⅻ"],
            ["2026", "-", "12", "-", "26"], ["no digits"], ["007"]])
    }

    /// individual_digits picks the behaviour; a regex ByteLevel after it
    /// splits at its place (StarCoder2's Sequence).
    @Test(arguments: [true, false])
    func parsedFromTheFile(individual: Bool) throws {
        let steps = try BPETokenizer.preTokenizerSteps([
            "type": "Sequence", "pretokenizers": [["type": "Digits", "individual_digits": individual],
                                                  ["type": "ByteLevel", "add_prefix_space": false, "use_regex": true]]])
        #expect(steps.count == 2)
        var out: [String] = []
        steps[0].pieces("x123") { out.append($0) }
        #expect(out == (individual ? ["x", "1", "2", "3"] : ["x", "123"]))
        var words: [String] = []
        steps[1].pieces("a b") { words.append($0) }
        #expect(words == ["a", " b"])
    }
}
