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
