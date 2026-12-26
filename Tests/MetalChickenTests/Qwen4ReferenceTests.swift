import Foundation
import Testing
@testable import MetalChicken

/// Straightforward CPU maths for every Qwen4 block, checked against the
/// transformers fixture (synthetic-qwen4). This validates our reading of
/// the conventions (hyper-connections, n-gram hashing and table shards,
/// Gated DeltaNet, indexer selection, partial rope, gated attention,
/// softmax router with gated shared expert) before any GPU kernel is
/// compared with the same fixture. The functions here are the oracle.
@Suite struct Qwen4ReferenceTests {
    static let name = "synthetic-qwen4"
    static var weights: URL { TestPaths.fixtures.appendingPathComponent("models/\(name)") }

    struct Setup {
        let arch: ModelArchitecture
        let w: WeightStore
        let ref: ReferenceFixture
        var h: Int { arch.hiddenSize }
        var n: Int { arch.residual.streams }
        var t: Int { ref.inputIDs.count }
        var eps: Float { arch.rmsNormEps }

        init(fixture: String = Qwen4ReferenceTests.name) throws {
            arch = try ModelArchitecture.load(contentsOf: Qwen4ReferenceTests.weights.appendingPathComponent("config.json"))
            w = try WeightStore(directory: Qwen4ReferenceTests.weights)
            ref = try ReferenceFixture(fixture)
        }
        func f(_ name: String) throws -> [Float] { try w.floats(name) }
        func act(_ name: String) throws -> [Float] { try ref.activation(name).values }
    }

    // MARK: Oracle maths

    /// RMSNorm over `dim`-wide rows with weight (1 + w); the weight has
    /// `groups` consecutive dim-wide parts, row r uses part r % groups.
    static func norm1p(_ x: [Float], dim: Int, _ w: [Float], eps: Float) -> [Float] {
        let groups = w.count / dim
        var out = x
        for r in 0..<(x.count / dim) {
            var ss: Float = 0
            for i in 0..<dim { ss += x[r * dim + i] * x[r * dim + i] }
            let inv = 1 / (ss / Float(dim) + eps).squareRoot()
            let g = (r % groups) * dim
            for i in 0..<dim { out[r * dim + i] = x[r * dim + i] * inv * (1 + w[g + i]) }
        }
        return out
    }

    static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }
    static func silu(_ x: Float) -> Float { x * sigmoid(x) }
    static func softplus(_ x: Float) -> Float { x > 20 ? x : log1p(exp(x)) }

    /// Gated hyper-connection read: (mixed block input [t, h], injection weights [t, n]).
    static func hyperRead(_ s: Setup, streams x: [Float], prefix p: String, inject: Bool = true) throws
        -> (mixed: [Float], inject: [Float]) {
        let h = s.h, n = s.n, t = x.count / (n * h)
        guard case .hyper(_, let rank) = s.arch.residual else { fatalError() }
        let xn = norm1p(x, dim: h, try s.f("\(p).hc_norm.weight"), eps: s.eps)
        let down = linear(xn, rows: t, inDim: n * h, try s.f("\(p).input_mix_weight_down.weight"), outDim: rank)
            .map { silu($0 / Float(n)) }
        let up = linear(down, rows: t, inDim: rank, try s.f("\(p).input_mix_weight_up.weight"), outDim: n * h)
        var mixed = [Float](repeating: 0, count: t * h)
        for r in 0..<t {
            for j in 0..<h {
                var acc: Float = 0
                for k in 0..<n { acc += sigmoid(up[r * n * h + k * h + j]) * xn[r * n * h + k * h + j] }
                mixed[r * h + j] = acc / Float(n)
            }
        }
        guard inject else { return (mixed, []) }
        let inj = linear(xn, rows: t, inDim: n * h, try s.f("\(p).block_inject_weight.weight"), outDim: n)
            .map { 2 * sigmoid($0 / Float(n)) }
        return (mixed, inj)
    }

    /// streams[t, k*h + j] += y[t, j] * inject[t, k]
    static func hyperWrite(_ x: [Float], _ y: [Float], _ inject: [Float], h: Int, n: Int) -> [Float] {
        var out = x
        for r in 0..<(y.count / h) { for k in 0..<n { for j in 0..<h { out[r * n * h + k * h + j] += y[r * h + j] * inject[r * n + k] } } }
        return out
    }

    /// Depthwise causal convolution over time with SiLU: x is [t, c], weight [c, kernel].
    static func causalConv(_ x: [Float], channels c: Int, _ w: [Float], kernel k: Int, dilation d: Int = 1) -> [Float] {
        let t = x.count / c
        var out = [Float](repeating: 0, count: x.count)
        for r in 0..<t {
            for ch in 0..<c {
                var acc: Float = 0
                for j in 0..<k {
                    let src = r - (k - 1 - j) * d
                    if src >= 0 { acc += w[ch * k + j] * x[src * c + ch] }
                }
                out[r * c + ch] = silu(acc)
            }
        }
        return out
    }

    /// The token at shift `s` before position p, or `reset` if that crosses
    /// the start or a reset token.
    static func shifted(_ ids: [Int], _ p: Int, _ s: Int, reset: Int) -> Int {
        guard s > 0 else { return ids[p] }
        guard p - s >= 0 else { return reset }
        for q in (p - s)..<p where ids[q] == reset { return reset }
        return ids[p - s]
    }

    /// N-gram table row per (token, head).
    static func ngramRows(_ s: Setup, ids: [Int], prefix p: String) throws -> [[Int]] {
        let g = try #require(s.arch.ngram)
        func ints(_ name: String) throws -> [Int64] {
            let b = try s.w.bytes(name)
            return b.bindMemory(to: Int64.self).map { $0 }
        }
        let mult = try ints("\(p).ple_embedding.layer_multipliers")
        let sizes = try ints("\(p).ple_embedding.ngram_heads_vocab_sizes")
        let offsets = try ints("\(p).ple_embedding.ngram_heads_offsets")
        return ids.indices.map { pos in
            var row: [Int] = []
            for n in 2...g.ngramSize {
                var mixed = Int64(shifted(ids, pos, 0, reset: g.resetTokenID)) &* mult[0]
                for q in 1..<n { mixed ^= Int64(shifted(ids, pos, q, reset: g.resetTokenID)) &* mult[q] }
                for hh in 0..<g.headsPerNgram {
                    let head = (n - 2) * g.headsPerNgram + hh
                    var r = mixed % sizes[head]
                    if r < 0 { r += sizes[head] }
                    row.append(Int(r + offsets[head]))
                }
            }
            return row
        }
    }

    /// The n-gram table: the `shard_K` tensors concatenated in K order.
    static func ngramTable(_ s: Setup, prefix p: String) throws -> [Float] {
        let g = try #require(s.arch.ngram)
        return try (0..<g.tableShards).flatMap { try s.f("\(p).ple_embedding.ngram_embedding.shard_\($0).weight") }
    }

    /// The whole PLE block: output added to the streams.
    static func ple(_ s: Setup, streams x: [Float], ids: [Int], prefix p: String) throws -> (ngram: [Float], out: [Float]) {
        let g = try #require(s.arch.ngram)
        let h = s.h, n = s.n, t = ids.count
        let table = try ngramTable(s, prefix: p)
        let hd = g.headDim
        let emb = try ngramRows(s, ids: ids, prefix: p).flatMap { row in row.flatMap { table[($0 * hd)..<($0 * hd + hd)] } }
        let key = norm1p(linear(emb, rows: t, inDim: g.embedDim, try s.f("\(p).key_proj.weight"), outDim: n * h),
                         dim: h, try s.f("\(p).norm_key.weight"), eps: s.eps)
        let value = linear(emb, rows: t, inDim: g.embedDim, try s.f("\(p).value_proj.weight"), outDim: h)
        let query = norm1p(x, dim: h, try s.f("\(p).norm_query.weight"), eps: s.eps)
        var gv = [Float](repeating: 0, count: t * n * h)
        for r in 0..<t {
            for k in 0..<n {
                var dot: Float = 0
                for j in 0..<h { dot += key[r * n * h + k * h + j] * query[r * n * h + k * h + j] }
                var gate = dot / Float(h).squareRoot()
                gate = max(abs(gate), 1e-6).squareRoot() * (gate > 0 ? 1 : gate < 0 ? -1 : 0)
                for j in 0..<h { gv[r * n * h + k * h + j] = sigmoid(gate) * value[r * h + j] }
            }
        }
        let gvn = norm1p(gv, dim: h, try s.f("\(p).norm_conv.weight"), eps: s.eps)
        let conv = causalConv(gvn, channels: n * h, try s.f("\(p).conv1d.weight"), kernel: g.convKernel,
                              dilation: g.convDilation)
        return (emb, zip(gv, conv).map(+))
    }

    /// Gated DeltaNet block on its (already mixed) input; returns
    /// (gated-norm output [t, valueDim], block output [t, h]).
    static func deltaNet(_ s: Setup, x: [Float], spec d: GatedDeltaNetSpec, prefix p: String) throws -> (normed: [Float], out: [Float]) {
        let h = s.h, t = x.count / h
        let qkv = linear(x, rows: t, inDim: h, try s.f("\(p).in_proj_qkv.weight"), outDim: d.convDim)
        let z = linear(x, rows: t, inDim: h, try s.f("\(p).in_proj_z.weight"), outDim: d.valueDim)
        let b = linear(x, rows: t, inDim: h, try s.f("\(p).in_proj_b.weight"), outDim: d.numValueHeads)
        let a = linear(x, rows: t, inDim: h, try s.f("\(p).in_proj_a.weight"), outDim: d.numValueHeads)
        let conv = causalConv(qkv, channels: d.convDim, try s.f("\(p).conv1d.weight"), kernel: d.convKernel)
        let aLog = try s.f("\(p).A_log"), dtBias = try s.f("\(p).dt_bias")
        let normW = try s.f("\(p).norm.weight")
        let kd = d.keyHeadDim, vd = d.valueHeadDim, ratio = d.numValueHeads / d.numKeyHeads
        var normed = [Float](repeating: 0, count: t * d.valueDim)
        for hv in 0..<d.numValueHeads {
            let hk = hv / ratio
            var state = [Float](repeating: 0, count: kd * vd)   // [kd, vd]
            for r in 0..<t {
                func l2(_ off: Int) -> [Float] {
                    let v = Array(conv[(r * d.convDim + off)..<(r * d.convDim + off + kd)])
                    let inv = 1 / (v.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot()
                    return v.map { $0 * inv }
                }
                let q = l2(hk * kd).map { $0 / Float(kd).squareRoot() }
                let k = l2(d.keyDim + hk * kd)
                let v = Array(conv[(r * d.convDim + 2 * d.keyDim + hv * vd)..<(r * d.convDim + 2 * d.keyDim + hv * vd + vd)])
                let beta = sigmoid(b[r * d.numValueHeads + hv])
                let g = -exp(aLog[hv]) * softplus(a[r * d.numValueHeads + hv] + dtBias[hv])
                let decay = exp(g)
                for i in 0..<(kd * vd) { state[i] *= decay }
                var out = [Float](repeating: 0, count: vd)
                for j in 0..<vd {
                    var mem: Float = 0
                    for i in 0..<kd { mem += state[i * vd + j] * k[i] }
                    let delta = (v[j] - mem) * beta
                    for i in 0..<kd { state[i * vd + j] += k[i] * delta }
                    var o: Float = 0
                    for i in 0..<kd { o += state[i * vd + j] * q[i] }
                    out[j] = o
                }
                // Gated RMSNorm: norm(out) * w * sigmoid(z).
                let inv = 1 / (out.reduce(0) { $0 + $1 * $1 } / Float(vd) + s.eps).squareRoot()
                for j in 0..<vd {
                    normed[r * d.valueDim + hv * vd + j] = out[j] * inv * normW[j] * sigmoid(z[r * d.valueDim + hv * vd + j])
                }
            }
        }
        return (normed, linear(normed, rows: t, inDim: d.valueDim, try s.f("\(p).out_proj.weight"), outDim: h))
    }

    /// Half-split rope on the first `rope.dim` dims of each `headDim`-wide row.
    static func rope(_ x: inout [Float], headDim: Int, rowsPerToken: Int, spec: RopeSpec) {
        let half = spec.dim / 2
        let inv = (0..<half).map { Float(1 / pow(spec.theta, Double(2 * $0) / Double(spec.dim))) }
        for r in 0..<(x.count / headDim) {
            let pos = Float(r / rowsPerToken)
            let base = r * headDim
            for i in 0..<half {
                let f = pos * inv[i], c = cos(f), sn = sin(f)
                let x1 = x[base + i], x2 = x[base + i + half]
                x[base + i] = x1 * c - x2 * sn
                x[base + i + half] = x2 * c + x1 * sn
            }
        }
    }

    /// Selected key positions for each token (sorted), as the indexer picks them.
    static func indexerSelection(_ s: Setup, x: [Float], spec a: AttentionSpec, prefix p: String) throws -> [[Int]] {
        let ix = try #require(a.indexer)
        let h = s.h, t = x.count / h, d = ix.headDim
        let qk = linear(x, rows: t, inDim: h, try s.f("\(p).index_qk_proj.weight"), outDim: (ix.numHeads + 1) * d)
        var q = [Float](), kraw = [Float]()
        for r in 0..<t {
            q += qk[(r * (ix.numHeads + 1) * d)..<(r * (ix.numHeads + 1) * d + ix.numHeads * d)]
            kraw += qk[(r * (ix.numHeads + 1) * d + ix.numHeads * d)..<((r + 1) * (ix.numHeads + 1) * d)]
        }
        q = norm1p(q, dim: d, try s.f("\(p).q_layernorm.weight"), eps: s.eps)
        rope(&q, headDim: d, rowsPerToken: ix.numHeads, spec: s.arch.rope)
        let ratio = ix.compressRatio, groups = t / ratio
        var kc = [Float](repeating: 0, count: groups * d)
        for g in 0..<groups {
            for i in 0..<d {
                var acc: Float = 0
                for m in 0..<ratio { acc += kraw[(g * ratio + m) * d + i] }
                kc[g * d + i] = acc / Float(ratio)
            }
        }
        kc = norm1p(kc, dim: d, try s.f("\(p).k_layernorm.weight"), eps: s.eps)
        // Rope at each group's first position: rows per "token" = 1, position = g * ratio.
        var kr = [Float](repeating: 0, count: kc.count)
        for g in 0..<groups {
            var row = [Float](repeating: 0, count: (g * ratio) * d) + kc[(g * d)..<(g * d + d)]
            rope(&row, headDim: d, rowsPerToken: 1, spec: s.arch.rope)
            kr.replaceSubrange((g * d)..<(g * d + d), with: row[(g * ratio * d)...])
        }
        return (0..<t).map { r in
            let count = r + 1, complete = count / ratio
            var scores: [(g: Int, s: Float)] = []
            for g in 0..<complete {
                var acc: Float = 0
                for hh in 0..<ix.numHeads {
                    var dot: Float = 0
                    for i in 0..<d { dot += q[(r * ix.numHeads + hh) * d + i] * kr[g * d + i] }
                    acc += max(dot, 0)
                }
                scores.append((g, acc / Float(d).squareRoot()))
            }
            // Highest score first; the lowest group index wins ties.
            let chosen = scores.sorted { $0.s != $1.s ? $0.s > $1.s : $0.g < $1.g }.prefix(ix.budget / ratio)
            var sel = chosen.flatMap { c in (0..<ratio).map { c.g * ratio + $0 } }
            sel += (0..<(ratio - 1)).map { complete * ratio + $0 }.filter { $0 < count }
            return sel.sorted()
        }
    }

    /// Indexed attention block; returns (selection, block output [t, h]).
    static func attention(_ s: Setup, x: [Float], spec a: AttentionSpec, prefix p: String) throws -> (sel: [[Int]], out: [Float]) {
        let h = s.h, t = x.count / h, hd = a.headDim, heads = a.numHeads, kvh = a.numKVHeads
        let qg = linear(x, rows: t, inDim: h, try s.f("\(p).q_proj.weight"), outDim: heads * 2 * hd)
        var q = [Float](), gate = [Float]()
        for r in 0..<t {
            for hh in 0..<heads {
                let base = (r * heads + hh) * 2 * hd
                q += qg[base..<(base + hd)]
                gate += qg[(base + hd)..<(base + 2 * hd)]
            }
        }
        q = norm1p(q, dim: hd, try s.f("\(p).q_norm.weight"), eps: s.eps)
        var k = norm1p(linear(x, rows: t, inDim: h, try s.f("\(p).k_proj.weight"), outDim: kvh * hd),
                       dim: hd, try s.f("\(p).k_norm.weight"), eps: s.eps)
        let v = linear(x, rows: t, inDim: h, try s.f("\(p).v_proj.weight"), outDim: kvh * hd)
        rope(&q, headDim: hd, rowsPerToken: heads, spec: s.arch.rope)
        rope(&k, headDim: hd, rowsPerToken: kvh, spec: s.arch.rope)
        let sel = a.indexer == nil ? (0..<t).map { Array(0...$0) }
            : try indexerSelection(s, x: x, spec: a, prefix: "\(p).indexer")
        var o = [Float](repeating: 0, count: t * heads * hd)
        for r in 0..<t {
            for hh in 0..<heads {
                let kv = hh / (heads / kvh)
                let scores = sel[r].map { j -> Float in
                    var dot: Float = 0
                    for i in 0..<hd { dot += q[(r * heads + hh) * hd + i] * k[(j * kvh + kv) * hd + i] }
                    return dot * a.softmaxScale
                }
                let m = scores.max()!
                let e = scores.map { exp($0 - m) }
                let sum = e.reduce(0, +)
                for i in 0..<hd {
                    var acc: Float = 0
                    for (n, j) in sel[r].enumerated() { acc += e[n] * v[(j * kvh + kv) * hd + i] }
                    o[(r * heads + hh) * hd + i] = acc / sum * sigmoid(gate[(r * heads + hh) * hd + i])
                }
            }
        }
        return (sel, linear(o, rows: t, inDim: heads * hd, try s.f("\(p).o_proj.weight"), outDim: h))
    }

    /// MoE block: (router indices sorted, routed + gated shared output).
    static func moe(_ s: Setup, x: [Float], spec e: MoESpec, prefix p: String) throws -> (indices: [[Int]], weights: [[Float]], out: [Float]) {
        let h = s.h, t = x.count / h, inter = e.expertIntermediateSize
        let logits = linear(x, rows: t, inDim: h, try s.f("\(p).gate.weight"), outDim: e.numRoutedExperts)
        // Fused [experts, 2 * inter, h] / [experts, h, inter] (the published
        // checkpoint) or one tensor per expert (what save_pretrained writes).
        func expert(_ ei: Int) throws -> (gateUp: [Float], down: [Float]) {
            if s.w.contains("\(p).experts.gate_up_proj") {
                let gu = try s.f("\(p).experts.gate_up_proj"), dn = try s.f("\(p).experts.down_proj")
                return (Array(gu[(ei * 2 * inter * h)..<((ei + 1) * 2 * inter * h)]),
                        Array(dn[(ei * h * inter)..<((ei + 1) * h * inter)]))
            }
            let q = "\(p).experts.\(ei)"
            return (try s.f("\(q).gate_proj.weight") + s.f("\(q).up_proj.weight"), try s.f("\(q).down_proj.weight"))
        }
        let sh = e.sharedIntermediateSize
        let sg = linear(x, rows: t, inDim: h, try s.f("\(p).shared_expert.gate_proj.weight"), outDim: sh)
        let su = linear(x, rows: t, inDim: h, try s.f("\(p).shared_expert.up_proj.weight"), outDim: sh)
        let shared = linear(zip(sg, su).map { silu($0) * $1 }, rows: t, inDim: sh,
                            try s.f("\(p).shared_expert.down_proj.weight"), outDim: h)
        let sgate = linear(x, rows: t, inDim: h, try s.f("\(p).shared_expert_gate.weight"), outDim: 1)
        var out = [Float](repeating: 0, count: t * h)
        var allIdx: [[Int]] = [], allW: [[Float]] = []
        for r in 0..<t {
            let row = Array(logits[(r * e.numRoutedExperts)..<((r + 1) * e.numRoutedExperts)])
            let m = row.max()!
            let ex = row.map { exp($0 - m) }, sum = ex.reduce(0, +)
            let probs = ex.map { $0 / sum }
            let top = probs.indices.sorted { probs[$0] != probs[$1] ? probs[$0] > probs[$1] : $0 < $1 }.prefix(e.topK)
            let tw = top.map { probs[$0] }, tsum = tw.reduce(0, +)
            let sorted = top.sorted()
            allIdx.append(sorted)
            allW.append(sorted.map { probs[$0] / (e.router.normalizeTopK ? tsum : 1) })
            let xr = Array(x[(r * h)..<((r + 1) * h)])
            for (ei, wgt) in zip(sorted, allW.last!) {
                let (gateUp, down) = try expert(ei)
                let gu = linear(xr, rows: 1, inDim: h, gateUp, outDim: 2 * inter)
                let act = (0..<inter).map { silu(gu[$0]) * gu[inter + $0] }
                let y = linear(act, rows: 1, inDim: inter, down, outDim: h)
                for j in 0..<h { out[r * h + j] += wgt * y[j] }
            }
            for j in 0..<h { out[r * h + j] += sigmoid(sgate[r]) * shared[r * h + j] }
        }
        return (allIdx, allW, out)
    }

    // MARK: Tests

    @Test func configParses() throws {
        let s = try Setup()
        let a = s.arch
        #expect(a.residual == .hyper(streams: 3, rank: 16))
        #expect(a.norm == NormSpec(eps: a.norm.eps, weightOffset: 1) && a.family == "Qwen4")
        #expect(a.names.roots == ["model.language_model.", "model."] && a.unsupportedFeatures.isEmpty)
        #expect(a.layers.map { if case .gatedDeltaNet = $0.mixer { "L" } else { "A" } }.joined() == "LLALA")
        #expect(a.rope == RopeSpec(theta: 10000, dim: 8, interleaved: false, kind: .standard))
        let g = try #require(a.ngram)
        #expect(g.layer == 1 && g.heads == 4 && g.headDim == 8 && g.tableShards == 512 && g.resetTokenID == 1)
        guard case .attention(let at) = a.layers[2].mixer, let ix = at.indexer else { Issue.record("mixer"); return }
        #expect(at.outputGate && at.qkNorm && !at.qkvBias && at.rope == a.rope && at.slidingWindow == nil)
        #expect(at.numHeads == 4 && at.numKVHeads == 2 && at.headDim == 32 && at.outputGate)
        #expect(ix.budget == 8 && ix.compressRatio == 4 && ix.headDim == 16 && ix.numHeads == 2)
        guard case .moe(let e) = a.layers[0].ffn else { Issue.record("ffn"); return }
        #expect(e.router.scoring == .softmax && e.router.normalizeTopK && !e.router.usesCorrectionBias)
        #expect(e.sharedExpertGate && e.sharedIntermediateSize == 32 && e.numSharedExperts == 1)
        // The fixture's random MTP head (make_fixtures.py add_mtp_head): one
        // layer shaped as its indexed-attention layers.
        #expect(a.mtp?.numLayers == 1 && a.mtp?.mixers == [a.layers[2].mixer])
        #expect(!a.isDeepseekShaped)
    }

    @Test func hashesMatchTheirDefinition() throws {
        // The stored hash parameters are what transformers derives from the
        // seed (splitmix64 multipliers, primes after the base).
        let s = try Setup()
        let p = "model.layers.1.ple.ple_embedding"
        let sizes = try s.w.bytes("\(p).ngram_heads_vocab_sizes").bindMemory(to: Int64.self).map { $0 }
        func isPrime(_ v: Int64) -> Bool {
            if v < 2 { return false }; if v % 2 == 0 { return v == 2 }
            var d: Int64 = 3; while d * d <= v { if v % d == 0 { return false }; d += 2 }; return true
        }
        var prime: Int64 = 999
        for size in sizes { repeat { prime += 1 } while !isPrime(prime); #expect(size == prime) }
    }

    @Test func layerByLayer() throws { try layerByLayer(fixture: Self.name) }

    func layerByLayer(fixture: String) throws {
        let s = try Setup(fixture: fixture)
        let h = s.h, n = s.n, ids = s.ref.inputIDs
        let embed = try s.f("model.embed_tokens.weight")
        let e = ids.flatMap { embed[($0 * h)..<($0 * h + h)] }
        expectClose(e, try s.act("embed"), atol: 0, rtol: 0, "embed")
        var x = (0..<s.t).flatMap { r in (0..<n).flatMap { _ in e[(r * h)..<(r * h + h)] } }
        for l in s.arch.layers {
            let p = "model.layers.\(l.index)", a = "layers.\(l.index)"
            expectClose(x, try s.act("\(a).input"), atol: 2e-4, rtol: 1e-3, "\(a) input")
            x = try s.act("\(a).input")   // continue from the reference: errors do not compound
            if s.arch.ngram?.layer == l.index {
                let (emb, out) = try Self.ple(s, streams: x, ids: ids, prefix: "\(p).ple")
                expectClose(emb, try s.act("\(a).ple.ngram"), atol: 0, rtol: 0, "\(a) n-gram rows")
                expectClose(out, try s.act("\(a).ple_out"), atol: 1e-4, rtol: 1e-3, "\(a) ple")
                x = zip(x, try s.act("\(a).ple_out")).map(+)
            }
            let (ain, ainj) = try Self.hyperRead(s, streams: x, prefix: "\(p).attn_hyper_connection")
            expectClose(ain, try s.act("\(a).attn_in"), atol: 1e-4, rtol: 1e-3, "\(a) attn_in")
            expectClose(ainj, try s.act("\(a).attn_inject"), atol: 1e-5, rtol: 1e-4, "\(a) attn_inject")
            let bin = try s.act("\(a).attn_in")
            switch l.mixer {
            case .gatedDeltaNet(let d):
                let (normed, out) = try Self.deltaNet(s, x: bin, spec: d, prefix: "\(p).linear_attn")
                // transformers uses the chunked algorithm for a prompt; ours is
                // the per-token recurrence: they agree to rounding.
                expectClose(normed, try s.act("\(a).linear_attn.norm"), atol: 1e-4, rtol: 1e-3, "\(a) deltanet norm")
                expectClose(out, try s.act("\(a).attn_out"), atol: 1e-4, rtol: 1e-3, "\(a) deltanet out")
            case .attention(let spec):
                let (sel, out) = try Self.attention(s, x: bin, spec: spec, prefix: "\(p).self_attn")
                let refSel = try s.ref.activation("\(a).indexer.indices")
                for r in 0..<s.t {
                    let want = refSel.values[(r * refSel.cols)..<((r + 1) * refSel.cols)].map(Int.init).filter { $0 >= 0 }.sorted()
                    #expect(sel[r] == want, "\(a) token \(r) selection")
                }
                #expect(sel.contains { $0.count < $0.last! + 1 }, "the budget makes some selection sparse")
                expectClose(out, try s.act("\(a).attn_out"), atol: 1e-4, rtol: 1e-3, "\(a) attention out")
            case .mla, .mamba2: Issue.record("unexpected mixer")
            }
            x = Self.hyperWrite(x, try s.act("\(a).attn_out"), try s.act("\(a).attn_inject"), h: h, n: n)
            let (fin, finj) = try Self.hyperRead(s, streams: x, prefix: "\(p).mlp_hyper_connection")
            expectClose(fin, try s.act("\(a).ffn_in"), atol: 1e-4, rtol: 1e-3, "\(a) ffn_in")
            expectClose(finj, try s.act("\(a).ffn_inject"), atol: 1e-5, rtol: 1e-4, "\(a) ffn_inject")
            guard case .moe(let spec) = l.ffn else { Issue.record("ffn"); continue }
            let (idx, wts, out) = try Self.moe(s, x: try s.act("\(a).ffn_in"), spec: spec, prefix: "\(p).mlp")
            let refIdx = try s.act("\(a).router.indices").map(Int.init), refW = try s.act("\(a).router.weights")
            #expect(idx.flatMap { $0 } == refIdx, "\(a) router indices")
            expectClose(wts.flatMap { $0 }, refW, atol: 1e-6, rtol: 1e-5, "\(a) router weights")
            expectClose(out, try s.act("\(a).ffn_out"), atol: 1e-4, rtol: 1e-3, "\(a) ffn out")
            x = Self.hyperWrite(x, try s.act("\(a).ffn_out"), try s.act("\(a).ffn_inject"), h: h, n: n)
            expectClose(x, try s.act("\(a).output"), atol: 1e-5, rtol: 1e-4, "\(a) output")
        }
        let (mixed, _) = try Self.hyperRead(s, streams: x, prefix: "model.hyper_connection_mixer", inject: false)
        expectClose(mixed, try s.act("final_mix"), atol: 1e-4, rtol: 1e-3, "final mix")
        let logits = linear(try s.act("final_mix"), rows: s.t, inDim: h, try s.f("lm_head.weight"), outDim: s.arch.vocabSize)
        expectClose(logits, try s.act("logits"), atol: 1e-4, rtol: 1e-4, "logits")
    }
}
