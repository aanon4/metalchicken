import CryptoKit
import Foundation
import Metal

/// Saved sequence states at chunk boundaries, so a request whose prompt
/// starts with a saved prefix runs only the rest (`StepRunner`).
///
/// An entry is the state of a sequence after its first `length` tokens
/// (attention and index-key rows up to there, the recurrent, convolution
/// and n-gram state at that point, the MTP head's cache), keyed by those
/// tokens and the one after them (the head's row for the last token
/// depends on it). Snapshots are taken only at multiples of the chunk size
/// from the prompt's start, so the rest of a prompt runs in the same chunks
/// as without the cache and its tokens are bit-identical.
///
/// Two tiers, each least-recently-used: memory (a byte budget, or by
/// default whatever memory is free, less a margin) and disk (evicted
/// entries are written there instead of dropped, and read back on a hit;
/// they survive restarts). Disk entries are kept per `identity`: a hash
/// of the model files, the numerics fingerprint and the session layout,
/// so an entry is never used where it would give other bits. Files hold
/// the prompts' token ids and their activations: they are written owner
/// only (0600, directory 0700).
///
/// Pinned entries (paused requests' states, `StepRunner`) are never
/// dropped: they leave memory only for disk, are not evicted there and are
/// not found by prompt lookups (their keys start with a negative number);
/// files of pinned entries left by an earlier process are deleted at start.
public final class PrefixCache: @unchecked Sendable {
    public struct Config: Sendable {
        /// Memory for entries; nil: whatever is free (less `memoryMargin`).
        public var memoryBytes: Int?
        /// Free memory left alone when `memoryBytes` is nil.
        public var memoryMargin: Int
        /// Directory for the disk tier (a subdirectory per identity is
        /// made in it); nil: no disk tier.
        public var directory: URL?
        /// Disk budget; nil: 25% of the volume's free space, at most 32 GB.
        public var diskBytes: Int?

        public init(memoryBytes: Int? = nil, memoryMargin: Int = PrefixCache.defaultMemoryMargin, directory: URL? = PrefixCache.defaultDirectory,
                    diskBytes: Int? = nil) {
            self.memoryBytes = memoryBytes
            self.memoryMargin = memoryMargin
            self.directory = directory
            self.diskBytes = diskBytes
        }
    }

    /// 1/8 of the Mac's memory, 4 to 16 GB: what counts as free includes
    /// other programs' idle pages, which macOS must compress or swap first.
    /// Beside a model that barely fits, entries then go to disk.
    public static let defaultMemoryMargin = min(max(Int(ProcessInfo.processInfo.physicalMemory) / 8, 4 << 30), 16 << 30)

    /// ~/Library/Caches/MetalChicken/prefix
    public static var defaultDirectory: URL? {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("MetalChicken/prefix", isDirectory: true)
    }

    public struct Stats: Sendable, Equatable {
        public var hits = 0, diskHits = 0, misses = 0
        public var tokensReused = 0
        public var stored = 0, writtenToDisk = 0, dropped = 0
    }

    final class Entry {
        let key: [Int]            // the first `length` tokens and the next one
        var data: Data?           // in memory, or nil (on disk only)
        var onDisk: URL?
        var bytes: Int
        var lastUse: UInt64
        let pinned: Bool
        var length: Int { key.count - 1 }
        init(key: [Int], data: Data?, onDisk: URL?, bytes: Int, lastUse: UInt64, pinned: Bool = false) {
            self.key = key; self.data = data; self.onDisk = onDisk; self.bytes = bytes; self.lastUse = lastUse
            self.pinned = pinned
        }
    }

    public let config: Config
    public let identity: String
    public private(set) var stats = Stats()
    public let diskDirectory: URL?
    public let diskBudget: Int
    private var entries: [[Int]: Entry] = [:]
    private var lengths: [Int: Int] = [:]          // key length -> entries
    private var memoryUsed = 0
    private var diskUsed = 0
    private var clock: UInt64 = 0
    private let writer = DispatchQueue(label: "MetalChicken.PrefixCache.disk")
    /// Tests: a memory reading for the free-memory budget.
    var freeMemory: () -> Int = PrefixCache.systemFreeMemory

    /// `identity`: what an entry's bits depend on (see `StepRunner`).
    public init(config: Config, identity: String) throws {
        self.config = config
        self.identity = identity
        if let root = config.directory {
            let dir = root.appendingPathComponent(String(identity.prefix(32)), isDirectory: true)
            let fm = FileManager.default
            try fm.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            diskDirectory = dir
            if let b = config.diskBytes {
                diskBudget = b
            } else {
                let free = DiskSpace.free(at: root).map(Int.init) ?? 0
                diskBudget = min(free / 4, 32 << 30)
            }
            try loadDiskIndex()
        } else {
            diskDirectory = nil
            diskBudget = 0
        }
    }

    // MARK: lookup and insert

    /// The longest key that `prompt` starts with whose prefix length is at
    /// most `maxLength`, or nil.
    func longestKey(in prompt: [Int], maxLength: Int) -> [Int]? {
        for n in lengths.keys.sorted(by: >) where n - 1 <= maxLength && n <= prompt.count {
            let k = Array(prompt[0..<n])
            if entries[k] != nil { return k }
        }
        return nil
    }

    /// The state saved under `key` (read from disk if needed; then kept in
    /// memory as the most recently used entry), or nil.
    func take(_ key: [Int]) throws -> Data? {
        guard let e = entries[key] else { stats.misses += 1; return nil }
        clock += 1
        e.lastUse = clock
        if let d = e.data {
            if !e.pinned { stats.hits += 1; stats.tokensReused += e.length }
            return d
        }
        guard let url = e.onDisk else { return nil }
        writer.sync {}                                     // a pending write of it
        guard let d = try? readFile(url, key: key) else {
            remove(e)
            stats.misses += 1
            return nil
        }
        if e.pinned { return d }                           // the caller removes it
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: url.path)
        e.data = d
        memoryUsed += e.bytes
        stats.hits += 1
        stats.diskHits += 1
        stats.tokensReused += e.length
        evictMemory(keep: e)
        return d
    }

    /// Saves a state under `key` (replacing one there); `pinned`: never
    /// dropped (see the type).
    func insert(key: [Int], data: Data, pinned: Bool = false) {
        precondition(pinned == (key.first ?? 0 < 0), "pinned keys start with a negative number")
        if let old = entries[key] { remove(old) }
        clock += 1
        let e = Entry(key: key, data: data, onDisk: nil, bytes: data.count, lastUse: clock, pinned: pinned)
        entries[key] = e
        lengths[key.count, default: 0] += 1
        memoryUsed += data.count
        stats.stored += 1
        evictMemory(keep: e)
    }

    /// Moves least-recently-used entries out of memory until at least
    /// `bytes` more are free (before allocating a session).
    func makeRoom(_ bytes: Int) {
        shrinkMemory(to: max(memoryBudget() - bytes, 0), keep: nil)
    }

    /// Whether `key` is saved (in memory or on disk).
    func contains(_ key: [Int]) -> Bool { entries[key] != nil }

    /// Deletes an entry (a resumed or cancelled pinned state).
    func remove(_ key: [Int]) {
        if let e = entries[key] { remove(e) }
    }

    /// Whether a pinned entry of `bytes` can be held: in memory's budget,
    /// or on disk (evicting unpinned entries there if needed).
    func canPin(_ bytes: Int) -> Bool {
        if memoryBudget() - memoryUsed >= bytes { return true }
        return diskDirectory != nil && diskBudget - pinnedDiskBytes >= bytes
    }

    private var pinnedDiskBytes: Int {
        entries.values.reduce(0) { $0 + ($1.pinned && $1.onDisk != nil ? $1.bytes : 0) }
    }

    var memoryBytes: Int { memoryUsed }
    var diskBytes: Int { diskUsed }
    var count: Int { entries.count }
    public var diskEntryCount: Int { entries.values.filter { $0.onDisk != nil }.count }
    func inMemory(_ key: [Int]) -> Bool { entries[key]?.data != nil }
    func onDisk(_ key: [Int]) -> Bool { entries[key]?.onDisk != nil }

    /// Waits for pending disk writes.
    public func flush() { writer.sync {} }

    // MARK: eviction

    private func memoryBudget() -> Int {
        if let b = config.memoryBytes { return b }
        return memoryUsed + freeMemory() - config.memoryMargin
    }

    private func evictMemory(keep: Entry) {
        shrinkMemory(to: memoryBudget(), keep: keep)
    }

    /// Spills least-recently-used entries (`keep` last) until memory use is
    /// at most `budget` or nothing more can leave (pinned entries with no
    /// room on disk stay).
    private func shrinkMemory(to budget: Int, keep: Entry?) {
        guard memoryUsed > budget else { return }
        var order = entries.values.filter { $0.data != nil && $0 !== keep }.sorted { $0.lastUse < $1.lastUse }
        if let k = keep, k.data != nil { order.append(k) }
        for e in order {
            guard memoryUsed > budget else { return }
            _ = spill(e)
        }
    }

    /// Takes an entry out of memory: to disk if it fits there, else dropped
    /// (pinned entries: else kept, returning false).
    private func spill(_ e: Entry) -> Bool {
        guard let d = e.data else { return true }
        if e.onDisk != nil {                               // already written
            e.data = nil
            memoryUsed -= e.bytes
            return true
        }
        guard let dir = diskDirectory, e.bytes <= diskBudget - pinnedDiskBytes else {
            if e.pinned { return false }
            e.data = nil
            memoryUsed -= e.bytes
            drop(e)
            return true
        }
        while diskUsed + e.bytes > diskBudget,
              let old = entries.values.filter({ $0.onDisk != nil && $0.data == nil && !$0.pinned && $0 !== e })
                  .min(by: { $0.lastUse < $1.lastUse }) {
            remove(old)
        }
        e.data = nil
        memoryUsed -= e.bytes
        let url = dir.appendingPathComponent(Self.fileName(e.key))
        e.onDisk = url
        diskUsed += e.bytes
        stats.writtenToDisk += 1
        let key = e.key, id = identity
        // One write at a time: a queued one keeps its bytes in memory, which
        // no longer count here.
        writer.sync {}
        writer.async { autoreleasepool { try? Self.writeFile(url, key: key, identity: id, data: d) } }
        return true
    }

    private func drop(_ e: Entry) {
        stats.dropped += 1
        remove(e)
    }

    private func remove(_ e: Entry) {
        if e.data != nil { memoryUsed -= e.bytes }
        if let url = e.onDisk {
            diskUsed -= e.bytes
            writer.async { try? FileManager.default.removeItem(at: url) }
        }
        entries[e.key] = nil
        lengths[e.key.count]! -= 1
        if lengths[e.key.count] == 0 { lengths[e.key.count] = nil }
    }

    // MARK: files

    private static let magic = Data("MCPREFX1".utf8)

    private struct Header: Codable {
        let identity: String
        let key: [Int]
        let bytes: Int
    }

    static func fileName(_ key: [Int]) -> String {
        var h = SHA256()
        key.withUnsafeBufferPointer { h.update(bufferPointer: UnsafeRawBufferPointer($0)) }
        return h.finalize().map { String(format: "%02x", $0) }.joined() + ".prefix"
    }

    private static func writeFile(_ url: URL, key: [Int], identity: String, data: Data) throws {
        let header = try JSONEncoder().encode(Header(identity: identity, key: key, bytes: data.count))
        var out = magic
        withUnsafeBytes(of: UInt64(header.count).littleEndian) { out.append(contentsOf: $0) }
        out.append(header)
        let tmp = url.appendingPathExtension("tmp")
        FileManager.default.createFile(atPath: tmp.path, contents: nil, attributes: [.posixPermissions: 0o600])
        let h = try FileHandle(forWritingTo: tmp)
        try h.write(contentsOf: out)
        try h.write(contentsOf: data)
        try h.close()
        _ = try? FileManager.default.removeItem(at: url)
        try FileManager.default.moveItem(at: tmp, to: url)
    }

    private func readHeader(_ h: FileHandle) throws -> Header? {
        guard let m = try h.read(upToCount: 16), m.count == 16, m.prefix(8) == Self.magic else { return nil }
        let n = Int(UInt64(littleEndian: m.suffix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }))
        guard n > 0, n < 64 << 20, let hd = try h.read(upToCount: n), hd.count == n else { return nil }
        guard let header = try? JSONDecoder().decode(Header.self, from: hd), header.identity == identity,
              header.key.count >= 2 else { return nil }
        return header
    }

    private func readFile(_ url: URL, key: [Int]) throws -> Data? {
        // FileHandle's reads are autoreleased: without a pool the stepping
        // thread would keep every state it ever read.
        try autoreleasepool {
            let h = try FileHandle(forReadingFrom: url)
            defer { try? h.close() }
            guard let header = try readHeader(h), header.key == key,
                  let d = try h.read(upToCount: header.bytes), d.count == header.bytes else { return nil }
            return d
        }
    }

    /// Indexes the entries on disk (headers only), oldest first by
    /// modification date; removes files that do not belong.
    private func loadDiskIndex() throws {
        guard let dir = diskDirectory else { return }
        let fm = FileManager.default
        let urls = try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey])
        var found: [(Date, Entry)] = []
        for url in urls {
            if url.pathExtension == "tmp" { try? fm.removeItem(at: url); continue }
            guard url.pathExtension == "prefix" else { continue }
            guard let h = try? FileHandle(forReadingFrom: url) else { continue }
            let header = try? readHeader(h)
            try? h.close()
            // Pinned states belong to requests of an earlier process.
            guard let header, url.lastPathComponent == Self.fileName(header.key), header.key[0] >= 0 else {
                try? fm.removeItem(at: url)
                continue
            }
            let date = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
            found.append((date, Entry(key: header.key, data: nil, onDisk: url, bytes: header.bytes, lastUse: 0)))
        }
        for (_, e) in found.sorted(by: { $0.0 < $1.0 }) {
            clock += 1
            e.lastUse = clock
            entries[e.key] = e
            lengths[e.key.count, default: 0] += 1
            diskUsed += e.bytes
        }
        while diskUsed > diskBudget, let old = entries.values.min(by: { $0.lastUse < $1.lastUse }) { remove(old) }
    }

    /// Free plus inactive and purgeable memory (pages macOS can hand out
    /// without paging anything of ours).
    static func systemFreeMemory() -> Int {
        var info = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let r = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard r == KERN_SUCCESS else { return 0 }
        let page = Int(getpagesize())
        return (Int(info.free_count) + Int(info.inactive_count) + Int(info.purgeable_count)) * page
    }
}

/// A model's files as seen by the prefix cache: config.json and every
/// weight file's name, size, modification date and header (values are not
/// read: changing a file changes its date).
extension Model {
    var fileIdentity: Data {
        get throws {
            var h = SHA256()
            let fm = FileManager.default
            let dir = weights.store.directory
            if let c = fm.contents(atPath: dir.appendingPathComponent("config.json").path) { h.update(data: c) }
            for f in weights.store.files.sorted(by: { $0.url.lastPathComponent < $1.url.lastPathComponent }) {
                let a = try fm.attributesOfItem(atPath: f.url.path)
                let size = (a[.size] as? NSNumber)?.intValue ?? 0
                let date = (a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
                h.update(data: Data("\(f.url.lastPathComponent):\(size):\(date):".utf8))
                h.update(data: f.headerData)
            }
            return Data(h.finalize())
        }
    }
}

extension Session {
    /// The parts of this session's state after its first `length` tokens,
    /// in a fixed order: rows [0, length) of every positional cache and the
    /// recurrent state in `slot`.
    func prefixRegions(length p: Int, slot: Int) -> [(buffer: MTLBuffer, offset: Int, bytes: Int)] {
        var out: [(MTLBuffer, Int, Int)] = []
        if let c = cache {
            for b in c.layers { out.append((b, 0, c.rowOffset(p))) }
        }
        func attention(_ c: AttentionCache) {
            out.append((c.keys, 0, p * c.keyRowBytes))
            out.append((c.values, 0, p * c.keyRowBytes))
            if let raw = c.rawIndexKeys, let ik = c.indexKeys {
                out.append((raw, 0, p * c.indexRowBytes))
                out.append((ik, 0, p / c.compressRatio * c.indexRowBytes))
            }
        }
        if let r = hybrid {
            for l in model.arch.layers {
                if let d = r.deltaStates[l.index] {
                    out.append((d.recurrent[slot], 0, d.recurrent[slot].length))
                    out.append((d.conv[slot], 0, d.conv[slot].length))
                }
                if let c = r.attnCaches[l.index] { attention(c) }
            }
            if slot < r.ngramConv.count { out.append((r.ngramConv[slot], 0, r.ngramConv[slot].length)) }
            if let m = r.mtp { attention(m.cache) }
        }
        return out
    }

    /// Tests: fills every positional cache and every recurrent state copy
    /// with a finite junk pattern (so state a restore misses shows).
    func scrub() {
        batch.settle()
        var buffers: [MTLBuffer] = cache?.layers ?? []
        func attention(_ c: AttentionCache) {
            buffers += [c.keys, c.values] + [c.rawIndexKeys, c.indexKeys].compactMap { $0 }
        }
        if let r = hybrid {
            for d in r.deltaStates.values { buffers += d.recurrent + d.conv }
            r.attnCaches.values.forEach(attention)
            buffers += r.ngramConv
            if let m = r.mtp { attention(m.cache) }
        }
        for b in buffers { memset(b.contents(), 0x3E, b.length) }   // 0.186 as float
    }

    /// This session's state after its first `position` tokens (at the
    /// current recurrent slot), as one block of bytes.
    func capturePrefix() -> Data {
        batch.settle()
        let regions = prefixRegions(length: position, slot: stateFromOverride ?? stateIndex % (hybrid?.slots ?? 1))
        var d = Data(count: regions.reduce(0) { $0 + $1.bytes })
        d.withUnsafeMutableBytes { out in
            var o = 0
            for r in regions {
                memcpy(out.baseAddress! + o, r.buffer.contents() + r.offset, r.bytes)
                o += r.bytes
            }
        }
        return d
    }

    /// Resets the session to the state captured after `tokens` (its first
    /// tokens.count tokens), or returns false if `data` does not fit it.
    func restorePrefix(tokens: [Int], data: Data) -> Bool {
        reset()
        let regions = prefixRegions(length: tokens.count, slot: 0)
        guard data.count == regions.reduce(0, { $0 + $1.bytes }) else { return false }
        data.withUnsafeBytes { src in
            var o = 0
            for r in regions {
                memcpy(r.buffer.contents() + r.offset, src.baseAddress! + o, r.bytes)
                o += r.bytes
            }
        }
        if let r = hybrid {
            for (i, t) in tokens.enumerated() { r.history[i] = Int32(t) }
        }
        position = tokens.count
        return true
    }
}
