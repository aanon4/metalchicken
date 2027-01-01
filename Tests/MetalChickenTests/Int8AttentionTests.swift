import Foundation
import Metal
import Testing
@testable import MetalChicken

/// General attention in 8 bits (`numerics.attentionBits`): caches of codes
/// (`AttentionCache.Format.codes`), and the kernels that write and read them.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU")) struct Int8AttentionTests {
    typealias Shape = FastIndexedAttentionTests.Shape
    typealias Case = AttendTensorTests.Case

    /// Heads of `width` values as codes with their scales. A head with a NaN: any codes, a scale of NaN.
    static func codes(_ x: [Float], width: Int) -> (codes: [Int8], scales: [Float]) {
        var codes = [Int8](repeating: 0x55, count: x.count), scales: [Float] = []
        for h in 0..<x.count / width {
            let v = x[(h * width)..<((h + 1) * width)]
            guard !v.contains(where: \.isNaN) else { scales.append(.nan); continue }
            let m = v.map(abs).max()!, f: Float = m > 0x1p-60 ? 127 / m : 0
            for (i, a) in v.enumerated() { codes[h * width + i] = Int8((a * f).rounded(.toNearestOrEven)) }
            scales.append(m / 127)
        }
        return (codes, scales)
    }
    static func decoded(_ x: [Float], width: Int) -> [Float] {
        let c = codes(x, width: width)
        return c.codes.indices.map { Float(c.codes[$0]) * c.scales[$0 / width] }
    }
    /// A cache's three buffers.
    static func codes(keys: [Float], values: [Float], _ sh: Shape) -> (keys: Data, values: Data, scales: Data) {
        let k = codes(keys, width: sh.headDim), v = codes(values, width: sh.headDim)
        func bytes<T>(_ a: [T]) -> Data { a.withUnsafeBytes { Data($0) } }
        return (bytes(k.codes), bytes(v.codes), bytes(zip(k.scales, v.scales).flatMap { [$0, $1] }))
    }
    static func bits(_ x: [Float]) -> [UInt32] { x.map(\.bitPattern) }

    /// Rows of several sequences, each to its own place and nowhere else, whatever a head's size.
    @Test(arguments: [64, 128, 256]) func store(_ hd: Int) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx), heads = 3, rows = 9, width = heads * hd
        var x = SharedRowsTests.randoms(rows * width, 5)
        for i in x.indices { x[i] *= [1, 1e-6, 300, 0, 1e-25][i / hd % 5] }
        let targets = [(srcRow: 4, rows: 5, at: 2), (srcRow: 0, rows: 1, at: 0), (srcRow: 1, rows: 2, at: 7)]     // (row 3 is nobody's)
        let xb = try ctx.floatBuffer(x), out = try targets.map { _ in (try ctx.floatBuffer(count: 3 * width), try ctx.floatBuffer([Float](repeating: 7, count: 24 * heads))) }
        for b in out { memset(b.0.contents(), 0x33, b.0.length) }
        try ctx.run { enc in
            try ops.storeCodes(enc, BufferSlice(xb), headDim: hd, heads: heads, rows: rows, scaleStride: 2, targets: zip(targets, out).map {
                ($0.srcRow, $0.rows, BufferSlice($1.0, offset: $0.at * width), BufferSlice($1.1, offset: $0.at * heads * 8 + 4))
            })
        }
        for (t, b) in zip(targets, out) {
            var codes = [Int8](repeating: 0x33, count: 12 * width), scales = [Float](repeating: 7, count: 24 * heads)
            let want = Self.codes(Array(x[(t.srcRow * width)..<((t.srcRow + t.rows) * width)]), width: hd)
            codes.replaceSubrange(t.at * width..<(t.at + t.rows) * width, with: want.codes)
            for (i, s) in want.scales.enumerated() { scales[(t.at * heads + i) * 2 + 1] = s }
            let got = Array(UnsafeBufferPointer(start: b.0.contents().assumingMemoryBound(to: Int8.self), count: codes.count))
            #expect(zip(got, codes).allSatisfy { abs(Int($0) - Int($1)) <= 1 } && zip(got, codes).filter { $0 != $1 }.count <= 2, "a tie may go either way")
            let s = b.1.floats(count: scales.count)
            #expect(zip(s, scales).allSatisfy { abs($0 - $1) <= 1e-6 * abs($1) })
        }
    }

    /// q's codes from `qsa_prep` are those of the q it writes as floats.
    @Test(arguments: [(64, 16), (128, 128), (256, 64)]) func preparedQueries(_ hd: Int, _ ropeDim: Int) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx), rows = 5, heads = 4
        let spec = AttentionSpec(numHeads: heads, numKVHeads: 2, headDim: hd, softmaxScale: 1, outputGate: false, sinks: false,
                                 rope: RopeSpec(theta: 10000, dim: ropeDim, interleaved: false, kind: .standard), indexer: nil)
        let norm = try MatmulLinearTests.weights(ctx, out: 1, inDim: hd, dtype: .bf16, seed: 3).rows(0..<1).reshaped([hd])
        let any = try MatmulLinearTests.weights(ctx, out: 1, inDim: hd, dtype: .bf16, seed: 3)
        let w = AttentionWeights(spec: spec, q: any, k: any, v: any, o: any, qNorm: norm, kNorm: norm)
        let s = try AttentionScratch(context: ctx, spec: spec, maxTokens: rows, maxPositions: 64)
        let q = try ctx.floatBuffer(SharedRowsTests.randoms(rows * heads * hd, 1)), k = try ctx.floatBuffer(SharedRowsTests.randoms(rows * 2 * hd, 2))
        let positions = try ctx.floatBuffer(count: rows), freq = try ctx.floatBuffer((0..<ropeDim / 2).map { pow(10000, -Float($0) / Float(ropeDim / 2)) })
        for r in 0..<rows { positions.contents().assumingMemoryBound(to: Int32.self)[r] = Int32(100 + r) }
        try ctx.run { enc in
            try ops.attendPrep(enc, w: w, q: BufferSlice(q), k: BufferSlice(k), kOut: BufferSlice(k), rows: rows, norm: NormSpec(eps: 1e-6, weightOffset: 1),
                               positions: BufferSlice(positions), invFreq: freq, ropeDim: ropeDim, floats: true, codes: true, scratch: s)
        }
        let split = s.qSplit!, n = rows * heads * hd, want = Self.codes(s.q.floats(count: n), width: hd)
        let got = UnsafeBufferPointer<Int8>(start: (split.halves.buffer.contents() + split.halves.offset).assumingMemoryBound(to: Int8.self), count: n)
        let scales = UnsafeBufferPointer<Float>(start: (split.scale.buffer.contents() + split.scale.offset).assumingMemoryBound(to: Float.self), count: rows * heads)
        #expect(zip(got, want.codes).filter { $0 != $1 }.count <= 2 && zip(got, want.codes).allSatisfy { abs(Int($0) - Int($1)) <= 1 })
        #expect(zip(scales, want.scales).allSatisfy { abs($0 - $1) <= 1e-6 * $1 })
    }

    /// A case whose keys and values (and queries) are what the codes stand for.
    static func coded(_ c: Case, queries: Bool) -> Case {
        var d = c
        (d.keys, d.values) = (decoded(c.keys, width: c.sh.headDim), decoded(c.values, width: c.sh.headDim))
        if queries { d.q = decoded(c.q, width: c.sh.headDim) }
        return d
    }

    /// The worst error of prompt chunks against double precision over the codes, softmax weights rounded as
    /// the kernel rounds them: with the values' scales in them, the largest of a row's every 32 keys as 127,
    /// where a tile's keys are the blocks of 4 that some token of it sees.
    static func worst(_ c: Case, chunks: [Int], _ at: [Int], smallFrom: Int = 0) throws -> Double {
        let got = try c.run(chunks: chunks, format: .codes, smallFrom: smallFrom), sh = c.sh, hd = sh.headDim, d = coded(c, queries: true)
        let vs = codes(c.values, width: hd), per = sh.heads / sh.kvHeads
        let typical = (d.values.reduce(0.0) { $0 + Double($1 * $1) } / Double(d.values.count)).squareRoot()
        let errors = UnsafeMutablePointer<Double>.allocate(capacity: at.count * sh.heads)
        defer { errors.deallocate() }
        nonisolated(unsafe) let out = errors, d2 = d
        DispatchQueue.concurrentPerform(iterations: at.count * sh.heads) { i in
            let p = at[i / sh.heads], h = i % sh.heads, kv = h / per, d = d2
            var start = 0
            for n in chunks { if p < start + n { break }; start += n }
            let stop = start + chunks[chunks.indices.first { chunks[...$0].reduce(0, +) > p }!]
            let tile = min((smallFrom > 0 && stop >= smallFrom ? 16 : Ops.attendRows) / per, sh.ratio == nil ? .max : 8)
            let first = start + (p - start) / tile * tile, end = min(first + tile, stop)
            let from = max(0, first + 1 - (sh.window ?? .max / 2)) / 4
            let blocks = (from...(end - 1) / 4).filter { b in sh.ratio == nil || (first..<end).contains { t in 4 * b <= t && (b >= (t + 1) / 4 || c.pick(t, b)) } }
            let keys = blocks.flatMap { b in (0..<4).map { 4 * b + $0 } }
            let scores = keys.map { j -> Double in
                guard c.sees(p, j) else { return -.infinity }
                return (0..<hd).reduce(0.0) { $0 + Double(d.q[(p * sh.heads + h) * hd + $1]) * Double(d.keys[(j * sh.kvHeads + kv) * hd + $1]) } / Double(hd).squareRoot()
            }
            let sink = c.sinks.map { Double($0[h]) } ?? -.infinity, m = max(scores.max()!, sink)
            var y = [Double](repeating: 0, count: hd), z = exp(sink - m), ties: [(key: Int, by: Double)] = []
            let z0 = z + scores.reduce(0) { $0 + ($1 == -.infinity ? 0 : exp($1 - m)) }
            for set in stride(from: 0, to: keys.count, by: 32) {
                let run = set..<min(set + 32, keys.count)
                let w = run.map { scores[$0] == -.infinity ? 0 : exp(scores[$0] - m) }
                let scaled = zip(run, w).map { $1 == 0 ? 0 : $1 * Double(vs.scales[keys[$0] * sh.kvHeads + kv]) }, most = scaled.max()!
                z += w.reduce(0, +)
                for (k, x) in zip(run, scaled) where x > 0 {
                    let rounded = (x * 127 / most).rounded(.toNearestOrEven) * most / 127
                    // Half-way, as far as float32 can tell: one more or less is as good.
                    let up = (x * 127 / most).rounded(.down) + 0.5 - x * 127 / most
                    if abs(up) < 1e-4 { ties.append((keys[k], (rounded * 127 / most < x * 127 / most ? 1 : -1) * most / 127 / z0)) }
                    for e in 0..<hd { y[e] += rounded * Double(vs.codes[(keys[k] * sh.kvHeads + kv) * hd + e]) }
                }
            }
            var apart = (0..<hd).map { Double(got[(p * sh.heads + h) * hd + $0]) - y[$0] / z }
            func off(_ v: [Double]) -> Double { v.reduce(0.0) { $0 + $1 * $1 } }
            for t in ties {
                let other = (0..<hd).map { apart[$0] - t.by * Double(vs.codes[(t.key * sh.kvHeads + kv) * hd + $0]) }
                if off(other) < off(apart) { apart = other }
            }
            out[i] = off(apart).isFinite ? (off(apart) / Double(hd)).squareRoot() / typical : .infinity
        }
        return (0..<at.count * sh.heads).map { errors[$0] }.max()!
    }

    /// Prompt chunks: every shape, windows, sinks and picks, in one chunk and in ragged ones.
    @Test(arguments: AttendTensorTests.shapes + [Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4), Shape(heads: 8, kvHeads: 8, headDim: 64, ratio: 4, sinks: true)])
    func promptChunks(_ sh: Shape) throws {
        var c = Case(sh, n: 401, pick: { p, g in g == 0 || FastIndexedAttentionTests.selected(pos: p, group: g) })
        for i in c.values.indices { c.values[i] *= [1, 0.1, 3][i / (sh.headDim * sh.kvHeads) % 3] }      // scales of their own
        for chunks in [[401], [66, 17, 230, 88]] {
            let e = try Self.worst(c, chunks: chunks, AttendTensorTests.tokens(c.n))
            #expect(e < 2e-4, "\(sh), \(chunks): \(e)")
        }
    }

    /// Tiles of 16 rows, from some length of a sequence on.
    @Test(arguments: [Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4), Shape(heads: 16, kvHeads: 1, headDim: 128, ratio: 4),
                      Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: 4, sinks: true)])
    func smallTiles(_ sh: Shape) throws {
        let c = Case(sh, n: 401, pick: { p, g in g == 0 || FastIndexedAttentionTests.selected(pos: p, group: g) })
        for (chunks, from) in [([401], 1), ([66, 17, 230, 88], 313)] {
            let e = try Self.worst(c, chunks: chunks, AttendTensorTests.tokens(c.n), smallFrom: from)
            #expect(e < 2e-4, "\(sh), \(chunks): \(e)")
        }
        let wide = try c.run(chunks: [313, 88], format: .codes), some = try c.run(chunks: [313, 88], format: .codes, smallFrom: 314), row = 313 * sh.heads * sh.headDim
        #expect(wide[..<row] == some[..<row] && wide[row...] != some[row...])
        #expect(try c.run(chunks: [313, 88], outRow: 5, offset: 77, format: .codes, smallFrom: 314) == some, "wherever its rows lie")
    }

    /// Queries that are nothing see all alike.
    @Test(arguments: [0, 1]) func emptyQueries(_ smallFrom: Int) throws {
        var c = Case(Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: 4), n: 90, pick: { p, g in g % 2 == 0 })
        for i in c.q.indices where i / 64 % 3 == 0 { c.q[i] = 0 }
        let e = try Self.worst(c, chunks: [90], Array(0..<90), smallFrom: smallFrom)
        #expect(e < 2e-4, "\(e)")
    }

    /// Scores that climb, fall or jump along the keys.
    @Test(arguments: [0.3, -0.3, 6, -6]) func movingScores(_ slope: Double) throws {
        var c = Case(Shape(heads: 8, kvHeads: 1, headDim: 128, ratio: nil), n: 600)
        for j in 0..<c.keys.count / 128 { c.keys[j * 128] = Float(slope * Double(j)) / 4 }
        for r in 0..<c.q.count / 128 { c.q[r * 128] = 4 }
        let e = try Self.worst(c, chunks: [600], [0, 5, 64, 130, 333, 599])
        #expect(e < 2e-4, "\(e)")
    }

    /// Generation steps: float32 accuracy over what the codes stand for, and a row's bits its own.
    @Test(arguments: StepAttentionTests.shapes) func steps(_ sh: Shape) throws {
        var c = Case(sh, n: 1500, pick: StepAttentionTests.pick)
        // Values' scales that rise and fall by a lot along the keys, and nothing at all.
        for i in c.values.indices { c.values[i] *= [1, 1e-3, 0.2, 0, 1.5][i / (sh.headDim * sh.kvHeads) / 90 % 5] }
        let parts = [StepAttentionTests.Part(at: 0, tokens: 3), .init(at: 61, tokens: 6), .init(at: 1277, tokens: 8), .init(at: 1499, tokens: 1)]
        let all = try StepAttentionTests.run(c, parts, before: 2, budget: 1500, format: .codes)
        let e = StepAttentionTests.worst(Self.coded(c, queries: false), all, parts.flatMap { p in (0..<p.tokens).map { p.at + $0 } })
        #expect(e < 3e-6, "\(e)")
        #expect(try StepAttentionTests.run(c, parts, budget: 1500, splitTokens: 1, format: .codes) == all, "in passes")
        #expect(try StepAttentionTests.run(c, [parts[2]], budget: 1500, format: .codes) == Array(all[9..<17]), "by itself")
        #expect(try StepAttentionTests.run(c, [.init(at: 1280, tokens: 1)], budget: 1500, format: .codes)[0] == all[12], "one row")
    }

    /// Values of any size, alike or not.
    @Test(arguments: [1e-12, 1e-4, 1, 3e4] as [Float]) func valuesOfAnySize(_ size: Float) throws {
        var c = Case(Shape(heads: 8, kvHeads: 1, headDim: 64, ratio: nil), n: 300)
        for i in c.values.indices { c.values[i] *= size }
        let at = [299, 120], got = try StepAttentionTests.run(c, at.map { .init(at: $0, tokens: 1) }, format: .codes)
        let e = StepAttentionTests.worst(Self.coded(c, queries: false), got, at) / Double(size)
        #expect(e < 3e-6, "\(e)")
    }

    // MARK: whole models

    static func model(_ m: ReferenceHarnessTests.Model, _ change: (inout KernelTuning) -> Void = { _ in }) throws -> MetalChicken.Model {
        var t = KernelTuning.builtIn(for: try MetalContext().info)
        (t.numerics.attentionBits, t.numerics.tensorHalves) = (8, 1)
        change(&t)
        return try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
    }

    /// Which sessions have such caches, and that they take a quarter of the bytes.
    @Test func whichCaches() throws {
        let wide = try #require(SplitCacheTests.models.first { $0.name == "synthetic-qwen4-wide" })
        func caches(_ change: (inout KernelTuning) -> Void) throws -> [AttentionCache] {
            let r = try Self.model(wide, change).makeSession(maxContext: 64).hybrid!
            return Array(r.attnCaches.values) + [r.mtp?.cache].compactMap { $0 }
        }
        let own = try caches { _ in }
        #expect(own.count >= 2 && own.allSatisfy { $0.format == .codes && $0.scales != nil && $0.keys.length == 64 * $0.keyRowBytes })
        #expect(try caches { $0.numerics.attentionBits = 16 }.allSatisfy { $0.format == .split && $0.keyRowBytes == 4 * own[0].keyRowBytes && $0.scales == nil })
        for change in [{ $0.numerics.tensorHalves = 2 }, { $0.numerics.decodeKernels = .fast }, { $0.numerics.matmulMinRows = 9 }] as [(inout KernelTuning) -> Void] {
            #expect(try caches(change).allSatisfy { $0.format == .floats })
        }
    }

    /// A sequence's logits do not depend on what runs beside it: chunks of every kind, and steps.
    @Test(arguments: ReferenceHarnessTests.endToEndModels) func soloBits(_ m: ReferenceHarnessTests.Model) throws {
        try Self.checkSoloBits(m)
    }
    @Test(arguments: plain) func soloBitsWithoutIndexer(_ type: String) throws {
        let made = try Self.plainModel(type)
        defer { try? FileManager.default.removeItem(at: made.dir) }
        try Self.checkSoloBits(made.model)
    }
    static func checkSoloBits(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        // (Long ones in tiles of 16 rows.)
        let model = try Self.model(m) { $0.numerics.attentionSmallTilesFrom = 70 }, steps = [[(0, 40)], [(0, 25), (1, 3), (2, 1)], [(2, 9), (0, 1), (1, 47), (3, 24)], [(1, 1), (3, 2), (0, 33)],
                                               [(0, 1), (1, 1), (2, 1), (3, 7)], [(1, 1)],
                                               [(1, 26), (0, 30), (2, 25), (3, 29)], [(3, 41), (2, 33)], [(0, 70), (3, 66), (1, 90)]]    // chunks that share their launches
        func logits(_ only: Int?) throws -> [Int: [[UInt32]]] {
            let batch = try model.makeBatch(maxContext: 256)
            let s = try (0..<4).map { try model.makeSession(maxContext: 256, requestID: $0, maxWindow: 1, speculative: false, batch: batch) }
            var out: [Int: [[UInt32]]] = [:]
            for (i, step) in steps.enumerated() {
                let mine = step.filter { only == nil || $0.0 == only }
                if mine.isEmpty { continue }
                let rows = mine.map { e -> StepManifest.Entry in
                    let at = s[e.0].position
                    return .init(requestID: e.0, tokens: (0..<e.1).map { (at + $0) * 17 % 190 + e.0 + 2 }, startPosition: at, logits: .all)
                }
                let got = try batch.run(StepManifest(step: i, entries: rows), sessions: mine.map { s[$0.0] })
                for (e, l) in zip(mine, got) { out[e.0, default: []].append(l.map(\.bitPattern)) }
            }
            return out
        }
        let all = try logits(nil)
        for id in 0..<4 { #expect(try logits(id)[id] == all[id], "\(m.name), sequence \(id)") }
    }

    /// Random models with heads of 64 and no indexer: with norms of q and k, and with a sliding window.
    static let plain = ["qwen3", "mistral"]
    static func plainModel(_ type: String, hidden: Int = 128, inter: Int = 192) throws -> (dir: URL, model: ReferenceHarnessTests.Model) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("wide-\(type)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let (vocab, heads, kv, layers) = (200, 16, 2, 3)
        var config: [String: Any] = ["model_type": type, "hidden_size": hidden, "intermediate_size": inter, "vocab_size": vocab, "num_attention_heads": heads,
                                     "num_key_value_heads": kv, "head_dim": 64, "num_hidden_layers": layers, "max_position_embeddings": 512, "rms_norm_eps": 1e-6,
                                     "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 1]
        if type == "mistral" { config["sliding_window"] = 37 }
        try JSONSerialization.data(withJSONObject: config).write(to: dir.appendingPathComponent("config.json"))
        var shapes = [("model.embed_tokens.weight", [vocab, hidden]), ("model.norm.weight", [hidden]), ("lm_head.weight", [vocab, hidden])]
        for l in 0..<layers {
            let p = "model.layers.\(l)."
            shapes += [("input_layernorm", [hidden]), ("post_attention_layernorm", [hidden]), ("self_attn.q_proj", [heads * 64, hidden]),
                       ("self_attn.k_proj", [kv * 64, hidden]), ("self_attn.v_proj", [kv * 64, hidden]), ("self_attn.o_proj", [hidden, heads * 64]),
                       ("mlp.gate_proj", [inter, hidden]), ("mlp.up_proj", [inter, hidden]), ("mlp.down_proj", [hidden, inter])].map { (p + $0.0 + ".weight", $0.1) }
            if type == "qwen3" { shapes += ["q", "k"].map { ("\(p)self_attn.\($0)_norm.weight", [64]) } }
        }
        var header: [String: Any] = [:], values: [Float] = [], rng = SplitMix(seed: 7)
        for (name, shape) in shapes {
            let n = shape.reduce(1, *), at = values.count * 4
            values += (0..<n).map { _ in shape.count == 1 ? 1 : (rng.unit() - 0.5) * 3.4 / Float(shape[1]).squareRoot() }
            header[name] = ["dtype": "F32", "shape": shape, "data_offsets": [at, at + n * 4]]
        }
        var json = try JSONSerialization.data(withJSONObject: header)
        while json.count % 8 != 0 { json.append(32) }
        var file = withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json
        values.withUnsafeBytes { file.append(contentsOf: $0) }
        try file.write(to: dir.appendingPathComponent("model.safetensors"))
        return (dir, .init(name: "wide-\(type)", weights: dir, available: true))
    }
    struct SplitMix {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func unit() -> Float {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return Float((z ^ (z >> 31)) >> 40) / Float(1 << 24)
        }
    }

    /// Chunks and generation steps of whole models against the same with caches in 16 bits. The median of several texts:
    /// now and then a near-tied expert goes the other way (one part in fifty, with one or two products per activation), 0.06 instead of 0.001.
    @Test(arguments: ["qwen4"] + plain) func closeToSixteenBits(_ type: String) throws {
        let made = type == "qwen4" ? nil : try Self.plainModel(type)
        defer { if let made { try? FileManager.default.removeItem(at: made.dir) } }
        let m = try made?.model ?? #require(SplitCacheTests.models.first { $0.name == "synthetic-qwen4-wide" })
        let models = try [16, 8].map { bits in try Self.model(m) { $0.numerics.attentionBits = bits } }
        func logits(_ model: MetalChicken.Model, _ step: Int) throws -> [[Float]] {
            let s = try model.makeSession(maxContext: 192), t = (0..<120).map { $0 * step % 190 + 2 }
            return [try s.forward(Array(t[..<90]))] + (try [90..<91, 91..<97, 97..<98, 98..<120].map { try s.forward(Array(t[$0])) })
        }
        func size(_ v: [Float]) -> Double { (v.reduce(0.0) { $0 + Double($1 * $1) } / Double(v.count)).squareRoot() }
        let errors = try [17, 19, 23, 29, 31].map { step in
            zip(try logits(models[0], step), try logits(models[1], step)).map { x, y in size(zip(x, y).map { $0 - $1 }) / size(x) }
        }
        for i in errors[0].indices {
            let e = errors.map { $0[i] }.sorted()
            #expect(e[0] > 0 && e[2] < (type == "qwen4" ? 0.005 : 0.03), "\(m.name), part \(i): \(e)")
        }
    }

    /// Requests whose sessions grow, are paused, saved to disk and restored, with drafts kept
    /// and dropped: the tokens and log-probabilities of sessions that never moved.
    @Test(arguments: SplitCacheTests.models) func requestsThatMove(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let ids = try ReferenceFixture(m.name).inputIDs, model = try Self.model(m)
        func run(moving: Bool, truth: [[Int]] = []) throws -> (tokens: [[Int]], logprobs: [[UInt32]]) {
            let dir = PrefixCacheTests.tempDir()
            defer { try? FileManager.default.removeItem(at: dir) }
            var tokens: [Int: [Int]] = [:], logprobs: [Int: [UInt32]] = [:]
            var c = Scheduler.Config(maxContext: 256, chunkTokens: 40, maxSessions: moving ? 2 : 3, decodeStepCosts: [])
            c.growBy = moving ? 64 : 256
            if moving { c.preemption = .init(timeSlice: nil, store: .init(memoryBytes: 0, directory: dir, diskBytes: 1 << 30)) }
            let s = try Scheduler(model: model, config: c, onEvent: { e in
                if case .token(let id, let t, let l) = e {
                    tokens[id, default: []].append(t)
                    logprobs[id, default: []].append(l!.logprob.bitPattern)
                }
            }).scrubbing()
            s.draftOverride = { id, out in !truth.isEmpty && out.count % 3 != 0 && out.count < truth[id].count ? truth[id][out.count] : 1 }
            for (i, n) in [90, 45].enumerated() {
                _ = try s.submit(prompt: SchedulerTests.prompt(ids, i, n), maxNewTokens: i == 0 ? 120 : 60, stopAtEOS: false, logprobs: 0, priority: 1)
            }
            for _ in 0..<12 { try s.step() }
            _ = try s.submit(prompt: SchedulerTests.prompt(ids, 2, 70), maxNewTokens: 20, stopAtEOS: false, logprobs: 0, priority: 0)
            try s.runUntilIdle()
            #expect(moving == (s.pauses > 0) && moving == (s.runner.grown > 0), "\(s.pauses) \(s.runner.grown)")
            return ((0..<3).map { tokens[$0]! }, (0..<3).map { logprobs[$0]! })
        }
        let still = try run(moving: false), moved = try run(moving: true, truth: still.tokens)
        #expect(moved.tokens == still.tokens && moved.logprobs == still.logprobs, "\(m.name)")
    }
}
