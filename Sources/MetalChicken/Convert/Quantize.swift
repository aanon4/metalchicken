import Foundation

// The converter's arithmetic, as tools/quantize_int4.py does it in torch
// (float32 throughout, round half to even, BF16 by round to nearest even),
// so a model converted here has the bits the Python tool wrote:
//   int4 (compressed-tensors pack-quantized, group 32): scale = BF16(max|w|
//     / 7.5) per group, q = clamp(round(w / scale), -8, 7) (0 where the
//     scale is 0), value k of each I32 word at bits 4k, stored q + 8;
//   the same with fitted scales: of the scales BF16(+-max|w| / d), d = 6.75,
//     7, ... 12.5, the one with the least squared error (`fittedScale`);
//   int8 rows (n-gram tables): scale = max|w| / 127 (F32) per row,
//     q = clamp(round(w / scale), -127, 127);
//   MXFP4: e2m1 code bytes kept, e8m0 scales 2^(e - 127) as BF16 (exact).

/// A strided 2-D view of a source tensor's elements: element (r, c) at
/// `offset + r * rowStride + c * colStride` (in elements).
struct MatrixView: @unchecked Sendable {
    let base: UnsafeRawPointer
    let dtype: DType
    let offset: Int
    let rows: Int
    let cols: Int
    let rowStride: Int
    let colStride: Int

    /// A contiguous [rows, cols] matrix starting `offset` elements in.
    init(_ bytes: UnsafeRawBufferPointer, dtype: DType, offset: Int = 0, rows: Int, cols: Int,
         rowStride: Int? = nil, colStride: Int = 1) {
        base = UnsafeRawPointer(bytes.baseAddress!)
        self.dtype = dtype
        self.offset = offset
        self.rows = rows
        self.cols = cols
        self.rowStride = rowStride ?? cols
        self.colStride = colStride
    }

    @inline(__always) func index(_ r: Int, _ c: Int) -> Int { offset + r * rowStride + c * colStride }

    /// Element (r, c) as float32 (exact for F32 / BF16 / F16).
    @inline(__always) func float(_ r: Int, _ c: Int) -> Float {
        let i = index(r, c)
        switch dtype {
        case .f32: return base.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
        case .bf16: return Float(bitPattern: UInt32(base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self)) << 16)
        case .f16: return Float(Float16(bitPattern: base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self)))
        default: preconditionFailure("not a float tensor")
        }
    }

    var isContiguous: Bool { colStride == 1 && rowStride == cols }

    /// The elements in row-major order with their own dtype's bytes
    /// (F16 rounded to BF16 when `toBF16`).
    func gathered(toBF16: Bool = false) -> (DType, Data) {
        let size = dtype.byteSize
        let outType: DType = toBF16 && dtype == .f16 ? .bf16 : dtype
        var data = Data(count: rows * cols * outType.byteSize)
        data.withUnsafeMutableBytes { out in
            let o = out.baseAddress!
            if outType != dtype {
                let dst = o.assumingMemoryBound(to: UInt16.self)
                for r in 0..<rows { for c in 0..<cols { dst[r * cols + c] = Quantize.bf16(float(r, c)) } }
            } else if isContiguous {
                memcpy(o, base + offset * size, rows * cols * size)
            } else {
                for r in 0..<rows { for c in 0..<cols { memcpy(o + (r * cols + c) * size, base + index(r, c) * size, size) } }
            }
        }
        return (outType, data)
    }
}

enum Quantize {
    static let group = 32

    /// float32 -> BF16 bits, round to nearest even (torch's .to(bfloat16)).
    @inline(__always) static func bf16(_ f: Float) -> UInt16 {
        let b = f.bitPattern
        if f.isNaN { return UInt16(truncatingIfNeeded: (b >> 16) | 0x40) }
        return UInt16(truncatingIfNeeded: (b &+ 0x7FFF &+ ((b >> 16) & 1)) >> 16)
    }

    @inline(__always) static func float(bf16 h: UInt16) -> Float { Float(bitPattern: UInt32(h) << 16) }

    /// Rows in parallel blocks: `body` runs on several threads at once and
    /// must write only what belongs to its rows.
    static func eachRow(_ rows: Int, _ body: (Range<Int>) -> Void) {
        let blocks = max(1, min(rows, ProcessInfo.processInfo.activeProcessorCount * 4))
        let per = (rows + blocks - 1) / blocks
        withoutActuallyEscaping(body) { body in
            nonisolated(unsafe) let body = body
            DispatchQueue.concurrentPerform(iterations: blocks) { b in
                let lo = b * per, hi = min(rows, lo + per)
                if lo < hi { body(lo..<hi) }
            }
        }
    }

    /// The scale of a group with the least squared error, summed in float64 in
    /// a fixed order (halves added pairwise, as quantize_int4.py does); the
    /// first of equals, positive before negative (which reaches 8 steps on
    /// the side of the group's largest value), smaller divisors first.
    /// `g`: the group's 32 values; `e`: room for 32.
    @inline(__always)
    static func fittedScale(_ g: UnsafePointer<Float>, max m: Float, work e: UnsafeMutablePointer<Double>) -> UInt16 {
        // Adding and taking away 1.5 * 2^23 rounds to the nearest integer, half to
        // even (|x| < 2^22): plain loops the compiler vectorises.
        let round: Float = 12_582_912
        var best: UInt16 = 0, least = Double.infinity
        for sign: Float in [1, -1] {
            for i in 27...50 {
                let sh = bf16(sign * m / (Float(i) * 0.25)), s = float(bf16: sh)
                guard s != 0 else { continue }                      // a group of (nearly) zeros: scale 0
                let wide = Double(s)
                for j in 0..<group {
                    var q = (g[j] / s + round) - round
                    q = q > 7 ? 7 : q
                    q = q < -8 ? -8 : q
                    let d = Double(q) * wide - Double(g[j])
                    e[j] = d * d
                }
                for j in 0..<16 { e[j] += e[j + 16] }
                for j in 0..<8 { e[j] += e[j + 8] }
                let sum = ((e[0] + e[4]) + (e[2] + e[6])) + ((e[1] + e[5]) + (e[3] + e[7]))
                if sum < least { (least, best) = (sum, sh) }
            }
        }
        return best
    }

    /// int4 of `w` [out, in]: (packed I32 [out, in/8], scales BF16 [out, in/32]).
    static func int4(_ w: MatrixView, fitted: Bool = false) -> (packed: Data, scales: Data) {
        let out = w.rows, inn = w.cols
        precondition(inn % group == 0, "in \(inn) not a multiple of \(group)")
        var packed = Data(count: out * inn / 8 * 4), scales = Data(count: out * inn / group * 2)
        packed.withUnsafeMutableBytes { pb in
            scales.withUnsafeMutableBytes { sb in
                let P = UnsafeMutableRawPointer(pb.baseAddress!).assumingMemoryBound(to: UInt32.self)
                let S = UnsafeMutableRawPointer(sb.baseAddress!).assumingMemoryBound(to: UInt16.self)
                eachRow(out) { rows in
                    let g = UnsafeMutablePointer<Float>.allocate(capacity: group)      // one group
                    let work = UnsafeMutablePointer<Double>.allocate(capacity: group)
                    defer { g.deallocate(); work.deallocate() }
                    for r in rows {
                        for k in 0..<(inn / group) {
                            var m: Float = 0
                            for j in 0..<group {
                                let v = w.float(r, k * group + j)
                                g[j] = v
                                m = max(m, abs(v))
                            }
                            let sh = fitted ? fittedScale(g, max: m, work: work) : bf16(m / 7.5)
                            S[r * (inn / group) + k] = sh
                            let s = float(bf16: sh)
                            for word in 0..<(group / 8) {
                                var u: UInt32 = 0
                                for n in 0..<8 {
                                    var q: Float = 0
                                    if s != 0 { q = min(7, max(-8, (g[word * 8 + n] / s).rounded(.toNearestOrEven))) }
                                    u |= UInt32(Int(q) + 8) << (4 * UInt32(n))
                                }
                                P[r * (inn / 8) + k * (group / 8) + word] = u
                            }
                        }
                    }
                }
            }
        }
        return (packed, scales)
    }

    /// int8 per row of `w` [rows, d]: I8 [rows, d + 4], each row's values
    /// then its F32 scale (little endian), so a lookup reads one place.
    static func int8Rows(_ w: MatrixView) -> Data {
        let rows = w.rows, d = w.cols
        var out = Data(count: rows * (d + 4))
        out.withUnsafeMutableBytes { b in
            let base = b.baseAddress!
            eachRow(rows) { rr in
                for r in rr {
                    var m: Float = 0
                    for c in 0..<d { m = max(m, abs(w.float(r, c))) }
                    let scale = m / 127
                    let row = base + r * (d + 4), V = row.assumingMemoryBound(to: Int8.self)
                    let s = scale > 0 ? scale : 1
                    for c in 0..<d { V[c] = Int8(min(127, max(-127, (w.float(r, c) / s).rounded(.toNearestOrEven)))) }
                    (row + d).storeBytes(of: scale.bitPattern.littleEndian, as: UInt32.self)
                }
            }
        }
        return out
    }

    /// Rows and scales of an older conversion (I8 [rows, d], F32 [rows]) as
    /// `int8Rows` writes them; the bytes are moved, not requantised.
    static func inlineScales(values: UnsafeRawBufferPointer, scales: UnsafeRawBufferPointer, rows: Int, d: Int) -> Data {
        precondition(values.count == rows * d && scales.count == rows * 4)
        var out = Data(count: rows * (d + 4))
        out.withUnsafeMutableBytes { b in
            let base = b.baseAddress!, v = values.baseAddress!, s = scales.baseAddress!
            eachRow(rows) { rr in
                for r in rr {
                    (base + r * (d + 4)).copyMemory(from: v + r * d, byteCount: d)
                    (base + r * (d + 4) + d).copyMemory(from: s + r * 4, byteCount: 4)
                }
            }
        }
        return out
    }

    /// MXFP4 rows: `blocks` U8 [out, groups * 16] at `blockOffset` bytes
    /// (rows `rowStride` bytes apart), `scales` U8 e8m0 [out, groups] at
    /// `scaleOffset` (rows `scaleStride` apart) -> (packed I32 [out,
    /// groups * 4], scales BF16 [out, groups]). Throws on a scale the
    /// engine cannot use (2 <= e <= 252: it halves the scale and needs
    /// every product normal and finite).
    static func fp4(blocks: UnsafeRawBufferPointer, blockOffset: Int, rowStride: Int,
                    scales: UnsafeRawBufferPointer, scaleOffset: Int, scaleStride: Int,
                    out: Int, groups: Int, name: String) throws -> (packed: Data, scales: Data) {
        var packed = Data(count: out * groups * 16), sc = Data(count: out * groups * 2)
        var bad: UInt8? = nil
        packed.withUnsafeMutableBytes { pb in
            sc.withUnsafeMutableBytes { sb in
                let S = sb.baseAddress!.assumingMemoryBound(to: UInt16.self)
                for r in 0..<out {
                    memcpy(pb.baseAddress! + r * groups * 16, blocks.baseAddress! + blockOffset + r * rowStride, groups * 16)
                    for k in 0..<groups {
                        let e = scales[scaleOffset + r * scaleStride + k]
                        if e < 2 || e > 252 { bad = e }
                        // 2^(e - 127) in BF16: exponent field e, no mantissa.
                        S[r * groups + k] = UInt16(e) << 7
                    }
                }
            }
        }
        if let e = bad { throw ConversionError.badScale(name, Int(e)) }
        return (packed, sc)
    }
}
