import Foundation
import Metal

/// Int4 linears in 8 bits too, for prompt chunks (`numerics.linearCodesMB`; core/linear_codes.metal
/// gives the layout): int8 with a BF16 scale for every 64 values of an output's row. Generation steps
/// keep reading the int4 weights, which are half the bytes. Made when a model is loaded, so every
/// copy of a model has them; about 1.03 bytes per weight.
struct LinearCodes: @unchecked Sendable {
    let codes, scales: BufferSlice

    /// Outputs of a tile, and values of k under one scale.
    static let tile = 32, group = 64
    /// BF16 values tried as a group's scale, from the first that keeps its values within 127: up to
    /// at least half as much again.
    static let candidates = 96

    static func fits(_ w: GPUTensor) -> Bool {
        w.int4?.groupSize == 32 && w.shape[0] >= Ops.int8MinOutputs && w.shape[0] % tile == 0 && w.shape[1] % group == 0 && w.rowStride % 32 == 0
    }
    static func byteCount(_ w: GPUTensor) -> Int { w.elementCount + w.elementCount / group * 2 }

    /// In `region` from `at` on; nil: a scale that is not finite.
    init?(_ w: GPUTensor, in region: MTLBuffer, at: Int) {
        guard let q = w.int4, Self.fits(w) else { return nil }
        let outputs = w.shape[0], inputs = w.shape[1], stride = w.rowStride
        codes = BufferSlice(region, offset: at)
        scales = BufferSlice(region, offset: at + outputs * inputs)
        nonisolated(unsafe) let words = (w.buffer.contents() + w.offset).assumingMemoryBound(to: UInt32.self)
        nonisolated(unsafe) let from = (q.scales.buffer.contents() + q.scales.offset).assumingMemoryBound(to: UInt16.self)
        nonisolated(unsafe) let c = (region.contents() + codes.offset).assumingMemoryBound(to: Int8.self)
        nonisolated(unsafe) let s = (region.contents() + scales.offset).assumingMemoryBound(to: UInt16.self)
        var finite = [Bool](repeating: true, count: outputs / Self.tile)
        finite.withUnsafeMutableBufferPointer { p in
            nonisolated(unsafe) let finite = p
            DispatchQueue.concurrentPerform(iterations: outputs / Self.tile) { t in
                for y in 0..<Self.tile {
                    let row = (t * Self.tile + y) * stride
                    for g in 0..<(inputs / Self.group) {
                        let k = g * Self.group, wp = words + (row + k) / 8, sp = from + (row + k) / 32
                        let unit = (Float(bitPattern: UInt32(sp[0]) << 16), Float(bitPattern: UInt32(sp[1]) << 16))
                        guard unit.0.isFinite, unit.1.isFinite else { finite[t] = false; return }
                        let d = Self.scale(wp, unit)
                        s[t * (inputs / 2) + g * 32 + y % 16 / 4 * 8 + y / 16 * 4 + y % 4] = UInt16(d.bitPattern >> 16)
                        for half in 0..<2 {
                            // What each of the 16 values becomes.
                            let by = d > 0 ? (half == 0 ? unit.0 : unit.1) / d : 0
                            let v = (SIMD16<Float>(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) - 8) * by
                            let table = SIMD16<Int8>(truncatingIfNeeded: SIMD16<Int32>(v.rounded(.toNearestOrEven)
                                .clamped(lowerBound: SIMD16(repeating: -127), upperBound: SIMD16(repeating: 127))))
                            withUnsafeBytes(of: table) { table in
                                let table = table.baseAddress!.assumingMemoryBound(to: Int8.self)
                                for i in 0..<4 {
                                    let word = wp[4 * half + i]
                                    let to = c + (t * inputs + k + 32 * half) * 32 + (y % 8) * 128 + i * 32 + y / 8 * 8
                                    for j in 0..<4 {
                                        to[j] = table[Int((word >> UInt32(8 * j)) & 15)]
                                        to[4 + j] = table[Int((word >> UInt32(8 * j + 4)) & 15)]
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        guard finite.allSatisfy({ $0 }) else { return nil }
    }

    /// The BF16 scale with the least squared error for 64 values: 8 words, two scales. As each
    /// value is one of a few multiples of its own scale, the errors depend on how often each occurs, and a
    /// common scale near a fraction of both can be much closer than the largest value's.
    private static func scale(_ words: UnsafePointer<UInt32>, _ unit: (Float, Float)) -> Float {
        var counts = (SIMD8<Float>.zero, SIMD8<Float>.zero)            // of the magnitudes 1 to 8
        func count(_ words: UnsafePointer<UInt32>) -> SIMD8<Float> {
            var n = (UInt64(0), UInt64(0))                             // a byte for each stored value (at most 32)
            for i in 0..<4 {
                var w = words[i]
                for _ in 0..<8 {
                    let q = UInt64(w & 15); w >>= 4
                    if q < 8 { n.0 &+= 1 << (8 * q) } else { n.1 &+= 1 << (8 * (q - 8)) }
                }
            }
            let low = SIMD8<Float>(unsafeBitCast(n.0.littleEndian, to: SIMD8<UInt8>.self))     // -8 ... -1
            let high = SIMD8<Float>(unsafeBitCast(n.1.littleEndian, to: SIMD8<UInt8>.self))    // 0 ... 7
            return SIMD8(low[7] + high[1], low[6] + high[2], low[5] + high[3], low[4] + high[4],
                         low[3] + high[5], low[2] + high[6], low[1] + high[7], low[0])
        }
        counts = (count(words), count(words + 4))
        let magnitudes = SIMD8<Float>(1, 2, 3, 4, 5, 6, 7, 8), none = SIMD8<Float>.zero
        let a = magnitudes * abs(unit.0), b = magnitudes * abs(unit.1)
        let m = max(a.replacing(with: none, where: counts.0 .== 0).max(), b.replacing(with: none, where: counts.1 .== 0).max())
        guard m > 0x1p-100 else { return 0 }
        var best = Float.infinity, chosen: Float = 0
        let first = ((m / 127).bitPattern + 0xFFFF) >> 16
        for i in 0..<UInt32(candidates) {
            let d = Float(bitPattern: (first + i) << 16), inverse = 1 / d
            let x = a - (a * inverse).rounded(.toNearestOrEven) * d, y = b - (b * inverse).rounded(.toNearestOrEven) * d
            let e = (counts.0 * x * x + counts.1 * y * y).sum()
            if e < best { (best, chosen) = (e, d) }
        }
        return chosen
    }

    /// The matrix these stand for [outputs, inputs] (tests).
    func values(outputs: Int, inputs: Int) -> [Float] {
        let c = (codes.buffer.contents() + codes.offset).assumingMemoryBound(to: Int8.self)
        let s = (scales.buffer.contents() + scales.offset).assumingMemoryBound(to: UInt16.self)
        return (0..<outputs * inputs).map { n in
            let o = n / inputs, k = n % inputs, t = o / 32, y = o % 32
            let at = t * 32 * inputs + k / 32 * 1024 + y % 8 * 128 + k % 32 / 8 * 32 + y / 8 * 8 + k % 8 / 2 + k % 2 * 4
            return Float(c[at]) * Float(bitPattern: UInt32(s[t * (inputs / 2) + k / 64 * 32 + y % 16 / 4 * 8 + y / 16 * 4 + y % 4]) << 16)
        }
    }

    /// Where a tensor's codes are, if it has any: shared by the tensor's copies, not by its views.
    final class Holder: @unchecked Sendable { fileprivate(set) var codes: LinearCodes? }
}

extension Model {
    /// The int4 linears that whole prompt chunks run through: attention, DeltaNet, dense MLPs. (Shared
    /// experts run among the routed ones; the head reads few rows.)
    static func largeLinears(_ layers: [Layer]) -> [GPUTensor] {
        layers.flatMap { l -> [GPUTensor?] in
            var all: [GPUTensor?] = []
            for b in l.mixers {
                switch b.mixer {
                case .attention(let w): all += [w.q, w.k, w.v, w.gate, w.o]
                case .gatedDeltaNet(let w): all += [w.qkv, w.z, w.out]
                case .deltaProduct(let w): all += [w.v, w.k, w.q, w.z, w.out]
                default: break
                }
            }
            if case .dense(let w)? = l.ffn { all += [w.gate, w.up, w.down] }
            return all
        }.compactMap { $0 }.filter(LinearCodes.fits)
    }
}

extension ModelWeights {
    /// Makes the 8-bit forms of these, if all together stay within `limit` bytes: which kernels run
    /// must not depend on what is free. A matrix that several layers read (a loop's passes) has one.
    /// They are locked and unlocked with the files.
    func narrow(_ linears: [GPUTensor], limit: Int) throws {
        struct Place: Hashable { let buffer: ObjectIdentifier, offset: Int, shape: [Int] }
        let places = linears.map { Place(buffer: ObjectIdentifier($0.buffer), offset: $0.offset, shape: $0.shape) }
        var starts: [Place: Int] = [:], total = 0
        for (w, p) in zip(linears, places) where starts[p] == nil {
            starts[p] = total
            total += (LinearCodes.byteCount(w) + 255) / 256 * 256
        }
        let page = Int(getpagesize()), bytes = (total + page - 1) / page * page
        guard bytes > 0, bytes <= limit else { return }
        guard let p = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0), p != MAP_FAILED,
              let region = device.makeBuffer(bytesNoCopy: p, length: bytes, options: .storageModeShared, deallocator: { munmap($0, $1) }) else {
            throw MetalChickenError.outOfMemory("no room for linears in 8 bits")
        }
        var made: [Place: LinearCodes?] = [:]
        for (w, p) in zip(linears, places) {
            if made[p] == nil { made[p] = .some(LinearCodes(w, in: region, at: starts[p]!)) }
            w.int4!.narrow.codes = made[p]!
        }
        narrowed = region
    }
}
