import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Tensors with buffers of their own (`ModelWeights.apart`), which nothing may read once a model is loaded.
struct WeightPartsTests {
    static let page = Int(getpagesize())
    static let device = MTLCreateSystemDefaultDevice()!
    /// Names and pages (in quarters): neighbours that go, one alone, one smaller than a page, one at the end.
    static let sizes: [(name: String, quarters: Int)] = [("a", 9), ("b.gone", 10), ("c.gone", 13), ("d", 3), ("e.gone", 17), ("f", 21), ("g.gone", 2), ("h", 5), ("i.gone", 12)]
    static let gone: @Sendable (String) -> Bool = { $0.hasSuffix(".gone") }

    /// A file of such tensors, BF16 [rows, 64], each value its place in the file.
    static func store() throws -> WeightStore {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("parts-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var header: [String] = [], data = Data(), n: UInt16 = 0
        for s in sizes {
            let rows = s.quarters * page / 4 / 128, from = data.count
            for _ in 0..<rows * 64 { withUnsafeBytes(of: n) { data.append(contentsOf: $0) }; n &+= 1 }
            header.append("\"\(s.name)\":{\"dtype\":\"BF16\",\"shape\":[\(rows),64],\"data_offsets\":[\(from),\(data.count)]}")
        }
        let h = Data("{\(header.joined(separator: ","))}".utf8)
        try (withUnsafeBytes(of: UInt64(h.count)) { Data($0) } + h + data).write(to: dir.appendingPathComponent("model.safetensors"))
        return try WeightStore(directory: dir)
    }
    static func weights() throws -> ModelWeights {
        let w = ModelWeights(store: try store(), device: device)
        w.apart = gone
        w.memory.ignoreBelow = .max
        return w
    }

    /// Every tensor has its bytes whatever buffer it is in, and the file's buffers leave out every page that only tensors apart are in.
    @Test func everyTensorKeepsItsBytes() throws {
        let w = try Self.weights(), file = w.store.files[0]
        let base = try file.bytes("a").baseAddress! - file.info("a").fileOffset
        let tensors = try Self.sizes.map { try w.tensor($0.name) }
        for t in tensors {
            #expect(t.buffer.contents() + t.offset == UnsafeMutableRawPointer(mutating: try file.bytes(t.name).baseAddress!), "\(t.name)")
            #expect(t.offset + t.byteCount <= t.buffer.length)
        }
        // Pages with a byte of a tensor that stays, or of the header.
        let stay = try Self.sizes.filter { !Self.gone($0.name) }.reduce(into: Set([0])) { all, x in
            let i = try file.info(x.name)
            all.formUnion(i.fileOffset / Self.page...(i.fileOffset + i.byteCount - 1) / Self.page)
        }
        for o in tensors where !Self.gone(o.name) {
            let from = (UnsafeRawPointer(o.buffer.contents()) - base) / Self.page
            #expect(stay.isSuperset(of: from..<from + o.buffer.length / Self.page), "\(o.name)'s")
        }
        #expect(Set(tensors.map { ObjectIdentifier($0.buffer) }).count == 8)      // 5 apart; before b, d, f to h
        #expect(w.gpuFileNames == ["model.safetensors"])
        let plain = ModelWeights(store: w.store, device: Self.device)
        #expect(try Set(Self.sizes.map { ObjectIdentifier(try plain.tensor($0.name).buffer) }).count == 1)
    }

    /// Whether the page `at` bytes from a pointer is wired by this process.
    static func isLocked(_ p: UnsafeRawPointer) -> Bool {
        var at = mach_vm_address_t(UInt(bitPattern: p)), size: mach_vm_size_t = 0, depth: natural_t = 0
        var info = vm_region_submap_info_64(), n = mach_msg_type_number_t(MemoryLayout<vm_region_submap_info_64>.size / 4)
        let r = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { mach_vm_region_recurse(mach_task_self_, &at, &size, &depth, $0, &n) }
        }
        return r == KERN_SUCCESS && info.user_wired_count > 0
    }

    @Test func onlyWhatIsReadIsLocked() throws {
        let w = try Self.weights(), t = try Dictionary(uniqueKeysWithValues: Self.sizes.map { ($0.name, try w.tensor($0.name)) })
        func middle(_ name: String, row: Int? = nil) -> Bool { let x = t[name]!; return Self.isLocked(x.buffer.contents() + x.offset + (row ?? x.shape[0] / 2) * 128) }
        let all = w.keptBytes
        #expect(w.lockGPUFiles() == .init(locked: all) && w.lockedBytes == all && Self.sizes.allSatisfy { middle($0.name) })
        // While locked: let go at once. Before: not locked at all.
        w.release(t["b.gone"]!)
        #expect(w.lockedBytes == all - t["b.gone"]!.buffer.length && !middle("b.gone") && middle("c.gone") && middle("a"))
        w.unlockGPUFiles()
        #expect(w.lockedBytes == 0 && !Self.sizes.contains { middle($0.name) })
        w.release(t["e.gone"]!)
        let i = t["i.gone"]!, few = (Self.page - i.offset) / 128 + 1        // the last of them starts or ends on a second page
        w.release(i, butRows: few)
        w.release(t["a"]!)                                          // not one of them: stays
        let rows = (i.offset + few * 128 + Self.page - 1) / Self.page * Self.page
        let want = all - ["b.gone", "e.gone", "i.gone"].reduce(0) { $0 + t[$1]!.buffer.length } + rows
        #expect(w.keptBytes == want && w.lockGPUFiles() == .init(locked: want) && w.lockGPUFiles().locked == want && w.lockedBytes == want)
        #expect(!middle("b.gone") && !middle("e.gone") && middle("c.gone") && middle("a") && middle("h"))
        #expect(middle("i.gone", row: 0) && middle("i.gone", row: few - 1) && rows == 2 * Self.page && !middle("i.gone", row: i.shape[0] - 1))
        #expect(i.buffer.contents().advanced(by: i.offset) == UnsafeMutableRawPointer(mutating: try w.store.bytes("i.gone").baseAddress!))
        w.unlockGPUFiles()
        #expect(w.lockedBytes == 0 && !Self.sizes.contains { middle($0.name) })
    }

    /// A draft model's tables: the rows of the ids it scores stay locked.
    @Test func draftTablesAreApart() throws {
        let m = try MetalChicken.Model(directory: Int8HyperTests.widened, context: MetalContext(), draft: BlockDraftTests.directory("qwen4-mean"))
        let d = try #require(m.blockDraft), tables = d.weights.store.tensorNames.filter { $0.hasSuffix("_codebook") }
        #expect(tables.count == 2 && d.selector != nil)
        let others = try d.weights.store.tensorNames.filter { !$0.hasSuffix("_codebook") }.map { ObjectIdentifier(try d.weights.tensor($0).buffer) }
        for t in tables {
            let x = try d.weights.tensor(t)
            #expect(!others.contains(ObjectIdentifier(x.buffer)))
        }
        #expect(d.weights.lockGPUFiles().refused == 0 && d.weights.lockedBytes == d.weights.keptBytes)
        d.weights.unlockGPUFiles()
    }
}
