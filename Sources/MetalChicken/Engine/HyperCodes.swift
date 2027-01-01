import Foundation
import Metal

/// A projection of a hyper-connection in 8 bits (`numerics.hyperBits`), as include/hyper_codes.h
/// lays it out: int8 with a BF16 scale for every 64 values of an output's row, in tiles of
/// 32 outputs x 64 inputs.
/// Made from the BF16 weights when a model is loaded, so every copy of a model has it.
struct HyperCodes: @unchecked Sendable {
    let codes, scales: MTLBuffer
    var byteCount: Int { codes.length + scales.length }

    /// kHCTile and kHCGroup.
    static let tile = 32, group = 64

    static func fits(_ w: GPUTensor) -> Bool {
        w.dtype == .bf16 && w.int4 == nil && w.shape[0] % tile == 0 && w.shape[1] % group == 0
    }
    static func byteCount(outputs: Int, inputs: Int) -> Int { outputs * inputs + outputs * inputs / group * 2 }

    /// Those of all of a model's hyper-connections, two a layer and the one before the head.
    static func byteCount(_ a: ModelArchitecture) -> Int {
        guard case .hyper(let n, let rank) = a.residual else { return 0 }
        return (2 * a.layers.count + 1) * 2 * byteCount(outputs: rank, inputs: n * a.hiddenSize)
    }

    /// nil: not whole tiles, or a weight that is not finite.
    init?(_ w: GPUTensor, context: MetalContext) throws {
        guard Self.fits(w) else { return nil }
        let outputs = w.shape[0], inputs = w.shape[1], stride = w.rowStride, tiles = inputs / Self.group
        guard let codes = context.device.makeBuffer(length: outputs * inputs, options: .storageModeShared),
              let scales = context.device.makeBuffer(length: outputs * tiles * 2, options: .storageModeShared) else {
            throw MetalChickenError.outOfMemory("no room for hyper-connections in 8 bits")
        }
        (self.codes, self.scales) = (codes, scales)
        nonisolated(unsafe) let from = w.buffer.contents().advanced(by: w.offset).assumingMemoryBound(to: UInt16.self)
        nonisolated(unsafe) let q = codes.contents().assumingMemoryBound(to: Int8.self)
        nonisolated(unsafe) let s = scales.contents().assumingMemoryBound(to: UInt16.self)
        let stride16 = Swift.stride(from: 0, to: Self.group, by: 16)
        var finite = [Bool](repeating: true, count: outputs / Self.tile)
        finite.withUnsafeMutableBufferPointer { p in
            nonisolated(unsafe) let finite = p
            DispatchQueue.concurrentPerform(iterations: outputs / Self.tile) { t in
                for o in 0..<Self.tile {
                    let row = from + (t * Self.tile + o) * stride
                    for g in 0..<tiles {
                        let v = row + g * Self.group, at = t * tiles + g
                        var largest: UInt16 = 0                     // of BF16 magnitudes: as their bits
                        for i in 0..<Self.group { largest = max(largest, v[i] & 0x7FFF) }
                        guard largest < 0x7F80 else { finite[t] = false; return }
                        // Rounded up, so that the largest value stays within 127.
                        let exact = Float(bitPattern: UInt32(largest) << 16) / 127
                        let bits = UInt16((exact.bitPattern + 0xFFFF) >> 16), inverse = 1 / Float(bitPattern: UInt32(bits) << 16)
                        s[at * Self.tile + o] = bits
                        let tile = UnsafeMutableRawPointer(q + (at * Self.tile + o) * Self.group), by = inverse.isFinite ? inverse : 0
                        for i in stride16 {
                            let x = UnsafeRawPointer(v + i).loadUnaligned(as: SIMD16<UInt16>.self)
                            let f = unsafeBitCast(SIMD16<UInt32>(truncatingIfNeeded: x) &<< 16, to: SIMD16<Float>.self) * by
                            let c = f.rounded(.toNearestOrEven).clamped(lowerBound: SIMD16(repeating: -127), upperBound: SIMD16(repeating: 127))
                            tile.storeBytes(of: SIMD16<Int8>(truncatingIfNeeded: SIMD16<Int32>(c)), toByteOffset: i, as: SIMD16<Int8>.self)
                        }
                    }
                }
            }
        }
        guard finite.allSatisfy({ $0 }) else { return nil }
    }

    /// The matrix these stand for [outputs, inputs] (tests).
    func values(outputs: Int, inputs: Int) -> [Float] {
        let q = codes.contents().assumingMemoryBound(to: Int8.self), s = scales.contents().assumingMemoryBound(to: UInt16.self)
        return (0..<outputs * inputs).map { n in
            let o = n / inputs, k = n % inputs, at = o / Self.tile * (inputs / Self.group) + k / Self.group
            return Float(q[(at * Self.tile + o % Self.tile) * Self.group + k % Self.group])
                * Float(bitPattern: UInt32(s[at * Self.tile + o % Self.tile]) << 16)
        }
    }
}

extension HyperWeights {
    /// The projections in 8 bits; nil where one, or the kernels that take them, would not fit.
    func codes(_ context: MetalContext) throws -> (down: HyperCodes, up: HyperCodes)? {
        guard norm.dtype == .bf16, inject.map({ $0.dtype == .bf16 && $0.int4 == nil && $0.rowStride == down.shape[1] }) ?? true,
              HyperCodes.fits(down), HyperCodes.fits(up),
              let d = try HyperCodes(down, context: context), let u = try HyperCodes(up, context: context) else { return nil }
        return (d, u)
    }

    /// The names of the projections' weights.
    static func isProjection(_ name: String) -> Bool { name.hasSuffix(".input_mix_weight_down.weight") || name.hasSuffix(".input_mix_weight_up.weight") }

    /// Those that generation steps take: where every run of the down product has whole groups of 64, as the runs of a
    /// stream are scaled together.
    func codesInSteps(_ hidden: Int) -> (down: HyperCodes, up: HyperCodes)? { hidden / Ops.hyperDownRuns % HyperCodes.group == 0 ? codes : nil }

    /// Whether blocks read only the 8-bit projections, however many rows a step has.
    func readsOnlyCodes(_ ops: Ops, hidden: Int, streams: Int) -> Bool {
        codesInSteps(hidden) != nil && (1...256).allSatisfy {
            ops.takesInt8Hyper(self, rows: $0, hidden: hidden, streams: streams)
                || !ops.takesTensorHyper(self, rows: $0, hidden: hidden, streams: streams)
                && ops.takesDecodeHyper(self, rows: $0, hidden: hidden, streams: streams)
        }
    }
}
