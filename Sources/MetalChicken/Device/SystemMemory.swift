import Darwin
import Foundation

/// The whole Mac's memory, checked before a model is loaded or its weights
/// locked. The limits of mlock and of Metal count one program; two programs
/// with a large model each can wire nearly all memory, macOS then cannot
/// free any and the kernel panics (2026-12-28: 37 of 38.7 GB wired).
public struct SystemMemory: Sendable {
    public var physicalBytes: Int
    /// Bytes wired now by all programs, the GPU's buffers and the kernel
    /// (nil: unknown, nothing is refused).
    public var wiredBytes: @Sendable () -> Int?
    /// Smaller requests are never refused.
    public var ignoreBelow = 100_000_000

    public init(physicalBytes: Int, wiredBytes: @escaping @Sendable () -> Int?) {
        self.physicalBytes = physicalBytes
        self.wiredBytes = wiredBytes
    }

    public static let current = SystemMemory(physicalBytes: Int(ProcessInfo.processInfo.physicalMemory),
                                             wiredBytes: { readWiredBytes() })

    /// Memory never to be wired: 6 GB, or 1/16 on large machines.
    public var reservedBytes: Int { max(6_000_000_000, physicalBytes / 16) }

    /// Why `bytes` more must not be wired now; nil if they fit. Waits up to
    /// `seconds` for memory to be released (a program just ended, a model
    /// just replaced).
    public func shortage(adding bytes: Int, waiting seconds: Double = 0) -> String? {
        guard bytes >= ignoreBelow else { return nil }
        let end = Date().addingTimeInterval(seconds)
        while true {
            guard let wired = wiredBytes(), wired + bytes > physicalBytes - reservedBytes else { return nil }
            if Date() >= end {
                let gb = { (b: Int) in String(format: "%.1f GB", Double(b) / 1e9) }
                return "not enough free memory: \(gb(bytes)) more needed, but \(gb(wired)) of this Mac's "
                    + "\(gb(physicalBytes)) are in use and cannot be freed (perhaps another program has a model "
                    + "loaded: the MetalChicken menu app, metalchicken or a test), and \(gb(reservedBytes)) must stay free for macOS"
            }
            Thread.sleep(forTimeInterval: 0.1)
        }
    }

    private static let host = mach_host_self()

    private static func readWiredBytes() -> Int? {
        var s = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let r = withUnsafeMutablePointer(to: &s) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        return r == KERN_SUCCESS ? Int(s.wire_count) * Int(getpagesize()) : nil
    }
}
