import Foundation

/// Writes a safetensors file tensor by tensor: the header (names, dtypes,
/// shapes, offsets) first, then each tensor's bytes as its producer makes
/// them, so a converted shard never needs to be held in memory whole.
/// Tensors are laid out as the safetensors library does; the header is padded with spaces to
/// a multiple of 8 bytes (as the safetensors library does). The file is
/// written as `<url>.tmp` and renamed when complete.
public struct SafeTensorsWriter {
    public struct Tensor {
        public let name: String
        public let dtype: DType
        public let shape: [Int]
        /// Writes exactly `byteCount` bytes through `sink` (any number of calls).
        public let produce: (_ sink: (UnsafeRawBufferPointer) throws -> Void) throws -> Void

        public var byteCount: Int { shape.reduce(1, *) * dtype.byteSize }

        public init(name: String, dtype: DType, shape: [Int],
                    produce: @escaping (_ sink: (UnsafeRawBufferPointer) throws -> Void) throws -> Void) {
            self.name = name
            self.dtype = dtype
            self.shape = shape
            self.produce = produce
        }

        /// A tensor whose bytes are already in memory.
        public init(name: String, dtype: DType, shape: [Int], data: Data) {
            self.init(name: name, dtype: dtype, shape: shape) { sink in try data.withUnsafeBytes { try sink($0) } }
        }
    }

    public enum WriteError: Error, CustomStringConvertible {
        case wrongSize(String, expected: Int, written: Int)
        case cannotWrite(String, String)
        case duplicate(String)

        public var description: String {
            switch self {
            case .wrongSize(let n, let e, let w): "tensor '\(n)': \(w) bytes written, its shape needs \(e)"
            case .cannotWrite(let p, let why): "cannot write \(p): \(why)"
            case .duplicate(let n): "tensor '\(n)' written twice"
            }
        }
    }

    /// The safetensors library's dtype order (its Rust enum's): tensors
    /// are laid out by dtype, larger ranks first, then by name.
    static func rank(_ d: DType) -> Int {
        switch d {
        case .bool: 0
        case .u8: 4
        case .i8: 5
        case .f8e5m2: 6
        case .f8e4m3: 7
        case .i16: 9
        case .u16: 10
        case .f16: 11
        case .bf16: 12
        case .i32: 13
        case .u32: 14
        case .f32: 15
        case .f64: 16
        case .i64: 17
        case .u64: 18
        }
    }

    /// The header as the safetensors library writes it.
    static func header(_ tensors: [Tensor], metadata: [String: String]) -> Data {
        var entries: [(String, String)] = []
        if !metadata.isEmpty {
            entries.append(("__metadata__", "{" + metadata.keys.sorted().map {
                JSONText.quoted($0, ascii: false) + ":" + JSONText.quoted(metadata[$0]!, ascii: false)
            }.joined(separator: ",") + "}"))
        }
        var offset = 0
        for t in tensors {
            let end = offset + t.byteCount
            entries.append((t.name, "{\"dtype\":\"\(t.dtype.rawValue)\",\"shape\":[\(t.shape.map(String.init).joined(separator: ","))],"
                + "\"data_offsets\":[\(offset),\(end)]}"))
            offset = end
        }
        var json = Array(("{" + entries.map { JSONText.quoted($0.0, ascii: false) + ":" + $0.1 }.joined(separator: ",") + "}").utf8)
        while json.count % 8 != 0 { json.append(0x20) }
        return Data(json)
    }

    /// The header `write` gives `tensors` (without its length prefix).
    static func layout(_ tensors: [Tensor], metadata: [String: String]) -> Data {
        header(sorted(tensors), metadata: metadata)
    }

    static func sorted(_ tensors: [Tensor]) -> [Tensor] {
        tensors.sorted {
            let (a, b) = (rank($0.dtype), rank($1.dtype))
            return a != b ? a > b : $0.name.utf8.lexicographicallyPrecedes($1.name.utf8)
        }
    }

    /// Writes `tensors` to `url`. Returns the file's size.
    @discardableResult
    public static func write(_ tensors: [Tensor], to url: URL, metadata: [String: String] = ["format": "pt"],
                             maxWrite: Int = 1 << 30) throws -> Int {
        let sorted = Self.sorted(tensors)
        for (a, b) in zip(sorted, sorted.dropFirst()) where a.name == b.name { throw WriteError.duplicate(a.name) }
        let tmp = url.appendingPathExtension("tmp")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        guard let fh = try? FileHandle(forWritingTo: tmp) else {
            throw WriteError.cannotWrite(tmp.path, String(cString: strerror(errno)))
        }
        var done = false
        defer {
            try? fh.close()
            if !done { try? FileManager.default.removeItem(at: tmp) }
        }
        let head = header(sorted, metadata: metadata)
        var length = UInt64(head.count).littleEndian
        try fh.write(contentsOf: Data(bytes: &length, count: 8))
        try fh.write(contentsOf: head)
        // Buffered: producers may hand over small pieces.
        var buffer = Data()
        buffer.reserveCapacity(8 << 20)
        func flush() throws {
            if !buffer.isEmpty { try fh.write(contentsOf: buffer); buffer.removeAll(keepingCapacity: true) }
        }
        var total = 8 + head.count
        for t in sorted {
            var written = 0
            try t.produce { bytes in
                written += bytes.count
                if bytes.count >= 4 << 20 {
                    try flush()
                    // In slices: write(2) refuses more than 2 GB at once (EINVAL;
                    // a 2.7 GB embedding passed through whole).
                    var at = 0
                    while at < bytes.count {
                        let n = min(maxWrite, bytes.count - at)
                        try fh.write(contentsOf: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: bytes.baseAddress! + at),
                                                      count: n, deallocator: .none))
                        at += n
                    }
                } else if !bytes.isEmpty {
                    buffer.append(bytes.bindMemory(to: UInt8.self))
                    if buffer.count >= 8 << 20 { try flush() }
                }
            }
            guard written == t.byteCount else { throw WriteError.wrongSize(t.name, expected: t.byteCount, written: written) }
            total += written
        }
        try flush()
        try fh.synchronize()
        try fh.close()
        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
        try FileManager.default.moveItem(at: tmp, to: url)
        done = true
        return total
    }
}
