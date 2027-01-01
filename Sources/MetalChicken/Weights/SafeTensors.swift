import Foundation
import Metal

/// Element types that can appear in a safetensors file.
public enum DType: String, Sendable, CaseIterable {
    case f64 = "F64", f32 = "F32", f16 = "F16", bf16 = "BF16"
    case f8e4m3 = "F8_E4M3", f8e5m2 = "F8_E5M2"
    case i64 = "I64", i32 = "I32", i16 = "I16", i8 = "I8"
    case u64 = "U64", u32 = "U32", u16 = "U16", u8 = "U8"
    case bool = "BOOL"

    public var byteSize: Int {
        switch self {
        case .f64, .i64, .u64: 8
        case .f32, .i32, .u32: 4
        case .f16, .bf16, .i16, .u16: 2
        case .f8e4m3, .f8e5m2, .i8, .u8, .bool: 1
        }
    }
}

/// Location and shape of one tensor inside a safetensors file.
public struct TensorInfo: Sendable, Equatable {
    public let name: String
    public let dtype: DType
    public let shape: [Int]
    /// Byte offset from the start of the file (not the data section).
    public let fileOffset: Int
    public let byteCount: Int

    public var elementCount: Int { shape.reduce(1, *) }
}

public enum SafeTensorsError: Error, CustomStringConvertible, Equatable {
    case openFailed(String, Int32)
    case lockFailed(String, Int32)
    case fileTooSmall(String)
    case badHeaderLength(Int)
    case badHeaderJSON(String)
    case badTensorEntry(String)
    case unsupportedDType(String, String)
    case sizeMismatch(String, expected: Int, actual: Int)
    case outOfBounds(String)
    case tensorNotFound(String)
    case duplicateTensor(String)
    case noSafetensorsFiles(String)
    case dtypeNotConvertible(String, DType)

    public var description: String {
        switch self {
        case .openFailed(let p, let e): "cannot open \(p): \(String(cString: strerror(e)))"
        case .lockFailed(let p, let e): "cannot lock \(p) in memory: \(String(cString: strerror(e)))"
        case .fileTooSmall(let p): "\(p) is too small to be a safetensors file"
        case .badHeaderLength(let n): "implausible safetensors header length \(n)"
        case .badHeaderJSON(let m): "bad safetensors header: \(m)"
        case .badTensorEntry(let n): "malformed header entry for tensor '\(n)'"
        case .unsupportedDType(let n, let d): "tensor '\(n)' has unsupported dtype \(d)"
        case .sizeMismatch(let n, let e, let a): "tensor '\(n)': shape needs \(e) bytes, data has \(a)"
        case .outOfBounds(let n): "tensor '\(n)' data lies outside the file"
        case .tensorNotFound(let n): "tensor '\(n)' not found"
        case .duplicateTensor(let n): "tensor '\(n)' appears in more than one file"
        case .noSafetensorsFiles(let d): "no .safetensors files in \(d)"
        case .dtypeNotConvertible(let n, let d): "tensor '\(n)' with dtype \(d.rawValue) cannot be converted to Float"
        }
    }
}

/// A memory-mapped safetensors file. Tensor data is never copied on load;
/// accessors return views into the mapping, which lives as long as this object.
public final class SafeTensorsFile: @unchecked Sendable {
    public let url: URL
    public let tensors: [String: TensorInfo]
    public let metadata: [String: String]
    public let fileSize: Int

    private let base: UnsafeMutableRawPointer
    /// Mapping length, rounded up to a whole page so it can back an MTLBuffer.
    private let mappedLength: Int

    /// Header length cap: real headers are KBs to a few MBs.
    static let maxHeaderLength = 256 << 20

    public init(url: URL) throws {
        self.url = url
        let path = url.path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw SafeTensorsError.openFailed(path, errno) }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else { throw SafeTensorsError.openFailed(path, errno) }
        let size = Int(st.st_size)
        guard size >= 8 else { throw SafeTensorsError.fileTooSmall(path) }

        let page = Int(getpagesize())
        let length = (size + page - 1) / page * page
        guard let p = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), p != MAP_FAILED else {
            throw SafeTensorsError.openFailed(path, errno)
        }
        // Only touch `self` once every stored property is set, so on failure
        // the mapping is released here rather than in deinit.
        do {
            let (tensors, metadata) = try Self.parseHeader(UnsafeRawPointer(p), fileSize: size)
            self.tensors = tensors
            self.metadata = metadata
        } catch {
            munmap(p, length)
            throw error
        }
        self.base = p
        self.mappedLength = length
        self.fileSize = size
    }

    deinit { munmap(base, mappedLength) }

    /// The file's JSON header, as stored (validated at load).
    public var headerData: Data {
        Data(bytes: base + 8, count: Int(UInt64(littleEndian: base.loadUnaligned(as: UInt64.self))))
    }

    static func parseHeader(_ base: UnsafeRawPointer, fileSize: Int) throws
        -> ([String: TensorInfo], [String: String])
    {
        let headerLen = Int(UInt64(littleEndian: base.loadUnaligned(as: UInt64.self)))
        guard headerLen > 0, headerLen <= maxHeaderLength, 8 + headerLen <= fileSize else {
            throw SafeTensorsError.badHeaderLength(headerLen)
        }
        let headerData = Data(bytes: base + 8, count: headerLen)
        let json: Any
        do { json = try JSONSerialization.jsonObject(with: headerData) }
        catch { throw SafeTensorsError.badHeaderJSON(error.localizedDescription) }
        guard let dict = json as? [String: Any] else {
            throw SafeTensorsError.badHeaderJSON("top level is not an object")
        }

        let dataStart = 8 + headerLen
        var tensors: [String: TensorInfo] = [:]
        var metadata: [String: String] = [:]
        for (name, value) in dict {
            if name == "__metadata__" {
                for (k, v) in (value as? [String: Any]) ?? [:] { metadata[k] = "\(v)" }
                continue
            }
            guard let entry = value as? [String: Any],
                  let dtypeStr = entry["dtype"] as? String,
                  let shapeAny = entry["shape"] as? [Any],
                  let offsAny = entry["data_offsets"] as? [Any], offsAny.count == 2
            else { throw SafeTensorsError.badTensorEntry(name) }
            guard let dtype = DType(rawValue: dtypeStr) else {
                throw SafeTensorsError.unsupportedDType(name, dtypeStr)
            }
            let shape = try shapeAny.map { (v: Any) -> Int in
                guard let n = (v as? NSNumber)?.intValue, n >= 0 else { throw SafeTensorsError.badTensorEntry(name) }
                return n
            }
            guard let begin = (offsAny[0] as? NSNumber)?.intValue,
                  let end = (offsAny[1] as? NSNumber)?.intValue, begin >= 0, end >= begin
            else { throw SafeTensorsError.badTensorEntry(name) }
            let (elements, overflow) = shape.reduce((1, false)) { acc, d in
                let (m, o) = acc.0.multipliedReportingOverflow(by: d)
                return (m, acc.1 || o)
            }
            guard !overflow else { throw SafeTensorsError.badTensorEntry(name) }
            let expected = elements * dtype.byteSize
            guard expected == end - begin else {
                throw SafeTensorsError.sizeMismatch(name, expected: expected, actual: end - begin)
            }
            guard dataStart + end <= fileSize else { throw SafeTensorsError.outOfBounds(name) }
            tensors[name] = TensorInfo(name: name, dtype: dtype, shape: shape,
                                       fileOffset: dataStart + begin, byteCount: end - begin)
        }
        return (tensors, metadata)
    }

    public func info(_ name: String) throws -> TensorInfo {
        guard let t = tensors[name] else { throw SafeTensorsError.tensorNotFound(name) }
        return t
    }

    /// Raw bytes of a tensor, viewed in place.
    public func bytes(_ name: String) throws -> UnsafeRawBufferPointer {
        let t = try info(name)
        return UnsafeRawBufferPointer(start: base + t.fileOffset, count: t.byteCount)
    }

    /// Copies a floating-point tensor out as Float32 (for tests and reference checks).
    public func floats(_ name: String) throws -> [Float] {
        let t = try info(name)
        return try convertToFloat(UnsafeRawBufferPointer(start: base + t.fileOffset, count: t.byteCount),
                                  dtype: t.dtype, name: name)
    }

    /// Wires bytes of the mapping (whole pages; nil: all) into memory (mlock): reads them in
    /// now and keeps the OS from dropping the pages later. Throws with errno on failure
    /// (e.g. over vm.user_wire_limit).
    public func lockInMemory(_ range: Range<Int>? = nil) throws {
        let r = range ?? 0..<mappedLength
        guard mlock(base + r.lowerBound, r.count) == 0 else { throw SafeTensorsError.lockFailed(url.path, errno) }
    }

    /// Undoes `lockInMemory` (one call each, the same bytes).
    public func unlockFromMemory(_ range: Range<Int>? = nil) {
        let r = range ?? 0..<mappedLength
        munlock(base + r.lowerBound, r.count)
    }

    public var mappedByteCount: Int { mappedLength }

    /// Wraps bytes of the mapping (whole pages; nil: all) as a shared MTLBuffer with no copy. Address a
    /// tensor inside it with `info(name).fileOffset` less the range's start. The buffer keeps this file alive.
    public func makeBuffer(device: MTLDevice, _ range: Range<Int>? = nil) -> MTLBuffer? {
        let r = range ?? 0..<mappedLength
        return device.makeBuffer(bytesNoCopy: base + r.lowerBound, length: r.count, options: .storageModeShared,
                          deallocator: { _, _ in withExtendedLifetime(self) {} })
    }
}

func convertToFloat(_ raw: UnsafeRawBufferPointer, dtype: DType, name: String) throws -> [Float] {
    let n = raw.count / dtype.byteSize
    switch dtype {
    case .f32:
        return (0..<n).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
    case .f16:
        return (0..<n).map { Float(raw.loadUnaligned(fromByteOffset: $0 * 2, as: Float16.self)) }
    case .bf16:
        return (0..<n).map {
            Float(bitPattern: UInt32(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)) << 16)
        }
    case .f64:
        return (0..<n).map { Float(raw.loadUnaligned(fromByteOffset: $0 * 8, as: Double.self)) }
    default:
        throw SafeTensorsError.dtypeNotConvertible(name, dtype)
    }
}

/// All weights of a model, possibly sharded across several safetensors files.
/// Uses `model.safetensors.index.json` when present, else every `*.safetensors`
/// file in the directory.
public final class WeightStore: @unchecked Sendable {
    public let directory: URL
    public let files: [SafeTensorsFile]
    private let owner: [String: Int]
    /// The tensors asked for, after `startRecording` (`metalchicken import`:
    /// which weights a description reads).
    private var use: Set<String>?
    private let useLock = NSLock()

    func startRecording() { useLock.lock(); use = []; useLock.unlock() }
    var used: Set<String> { useLock.lock(); defer { useLock.unlock() }; return use ?? [] }

    public init(directory: URL) throws {
        self.directory = directory
        let fm = FileManager.default
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        var names: [String]
        if fm.fileExists(atPath: indexURL.path) {
            let json = try JSONSerialization.jsonObject(with: Data(contentsOf: indexURL)) as? [String: Any]
            guard let map = json?["weight_map"] as? [String: String] else {
                throw SafeTensorsError.badHeaderJSON("index has no weight_map")
            }
            names = Array(Set(map.values))
        } else {
            names = try fm.contentsOfDirectory(atPath: directory.path).filter { $0.hasSuffix(".safetensors") }
        }
        names.sort()
        guard !names.isEmpty else { throw SafeTensorsError.noSafetensorsFiles(directory.path) }

        let files = try names.map { try SafeTensorsFile(url: directory.appendingPathComponent($0)) }
        var owner: [String: Int] = [:]
        for (i, f) in files.enumerated() {
            for name in f.tensors.keys {
                guard owner[name] == nil else { throw SafeTensorsError.duplicateTensor(name) }
                owner[name] = i
            }
        }
        self.files = files
        self.owner = owner
    }

    public var tensorNames: [String] { owner.keys.sorted() }

    public func contains(_ name: String) -> Bool { owner[name] != nil }

    public func file(for name: String) throws -> SafeTensorsFile {
        guard let i = owner[name] else { throw SafeTensorsError.tensorNotFound(name) }
        useLock.lock(); use?.insert(name); useLock.unlock()
        return files[i]
    }

    public func info(_ name: String) throws -> TensorInfo { try file(for: name).info(name) }
    public func bytes(_ name: String) throws -> UnsafeRawBufferPointer { try file(for: name).bytes(name) }
    public func floats(_ name: String) throws -> [Float] { try file(for: name).floats(name) }
}
