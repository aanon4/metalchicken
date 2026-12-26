import Foundation
import Testing
@testable import MetalChicken

/// Strings are kept exactly: Foundation's JSONSerialization drops a string's
/// leading U+FEFF, and Swift's String equality is canonical equivalence, so
/// both would merge distinct tokens of a vocabulary (Gemma 3).
@Suite struct ExactJSONTests {
    func scalars(_ s: Any?) -> [UInt32] { ((s as? String) ?? "<none>").unicodeScalars.map(\.value) }

    @Test func stringsKeepEveryScalar() throws {
        let text = #"["\ufeff", "\ufeff\ufeffx", "﻿raw", "a\"b\\c\/d\b\f\n\r\t", "\ud83d\udc4d", "\ud800x", "é", "e\u0301"]"#
        for parse in [JSONObject.parse, JSONObject.parseDictionaries] {
            let a = try #require(try parse(Data(text.utf8)) as? [Any])
            #expect(scalars(a[0]) == [0xFEFF])
            #expect(scalars(a[1]) == [0xFEFF, 0xFEFF, 0x78])
            #expect(scalars(a[2]) == [0xFEFF, 0x72, 0x61, 0x77])
            #expect(a[3] as? String == "a\"b\\c/d\u{08}\u{0C}\n\r\t")
            #expect(scalars(a[4]) == [0x1F44D])
            #expect(scalars(a[5]) == [0xFFFD, 0x78], "a lone surrogate")
            #expect(scalars(a[6]) == [0xE9] && scalars(a[7]) == [0x65, 0x301])
        }
        #expect(throws: JSONParseError.self) { try JSONObject.parse(Data(#"["\q"]"#.utf8)) }
        #expect(throws: JSONParseError.self) { try JSONObject.parse(Data(#"["\u12"]"#.utf8)) }
    }

    @Test func keysCompareExactly() throws {
        // Canonically equal keys: both kept, in order, as a JSONObject.
        let text = #"{"\u00e9": 1, "e\u0301": 2, "\u212b": 3, "\u00c5": 4, "a": 5, "a": 6}"#
        let o = try #require(try JSONObject.parseDictionaries(Data(text.utf8)) as? JSONObject)
        #expect(o.pairs.map { scalars($0.0) } == [[0xE9], [0x65, 0x301], [0x212B], [0xC5], [0x61]])
        #expect(o.pairs.map { $0.1 as? Int } == [1, 2, 3, 4, 6])
        #expect(o["e\u{301}"] as? Int == 2 && o["\u{E9}"] as? Int == 1)
        let ordered = try #require(try JSONObject.parse(Data(text.utf8)) as? JSONObject)
        #expect(ordered.pairs.map { $0.1 as? Int } == [1, 2, 3, 4, 6])
        // Without collisions: a dictionary, the last repeated key winning.
        let d = try #require(try JSONObject.parseDictionaries(Data(#"{"x": 1, "y": {"z": [true, null, 2.5]}, "x": 7}"#.utf8))
                             as? [String: Any])
        #expect(d["x"] as? Int == 7 && ((d["y"] as? [String: Any])?["z"] as? [Any])?.count == 3)
    }

    /// A vocabulary with canonically equal tokens: each keeps its id, and a
    /// merge finds its exact result.
    @Test func tokenizerKeepsCanonicallyEqualTokens() throws {
        let json = #"""
        {"model": {"type": "BPE", "byte_fallback": false, "unk_token": "<unk>", "fuse_unk": true,
          "vocab": {"<unk>": 0, "e": 1, "\u0301": 2, "e\u0301": 3, "\u00e9": 4, "\u212b": 5, "\u00c5": 6, "\ufeff": 7,
                    "\ufeff\ufeff": 8},
          "merges": [["e", "\u0301"], ["\ufeff", "\ufeff"]]},
         "normalizer": null, "pre_tokenizer": null,
         "decoder": {"type": "Fuse"}, "added_tokens": []}
        """#
        let tok = try BPETokenizer(json: Data(json.utf8))
        #expect(try tok.encode("e\u{301}") == [3])
        #expect(try tok.encode("\u{E9}") == [4])
        #expect(try tok.encode("\u{212B}\u{C5}") == [5, 6])
        #expect(try tok.encode("\u{FEFF}\u{FEFF}\u{FEFF}") == [8, 7])
        // Cached words stay apart too.
        #expect(try tok.encode("\u{E9}e\u{301}") == [4, 3])
        #expect(try tok.encode("e\u{301}\u{E9}") == [3, 4])
        #expect(tok.decode([3, 4, 5, 6, 8]).unicodeScalars.map(\.value) == [0x65, 0x301, 0xE9, 0x212B, 0xC5, 0xFEFF, 0xFEFF])
    }
}
