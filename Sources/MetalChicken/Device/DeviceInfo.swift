import Foundation
import IOKit
import Metal

/// What this Mac's GPU is and can do: the input to kernel selection and
/// tuning (`KernelTuning.builtIn(for:)`). Built from Metal and the IORegistry.
public struct DeviceInfo: Sendable, Equatable, Codable {
    /// Metal's device name, e.g. "Apple M1 Pro".
    public var name: String
    /// GPU architecture, e.g. "applegpu_g13s" (Metal `MTLDevice.architecture`).
    public var architecture: String
    /// GPU core count from the IORegistry, if it reports one.
    public var gpuCores: Int?
    /// Supported GPU families, e.g. ["apple7", "metal3", "metal4"].
    public var families: [String]
    public var maxThreadgroupMemory: Int
    public var maxThreadsPerThreadgroup: Int
    public var recommendedWorkingSet: UInt64

    public enum Tier: String, Sendable, Codable { case base, pro, max, ultra }

    /// M-series generation (1 for M1 ... 5 for M5), parsed from `name`.
    public var generation: Int? {
        guard let r = name.range(of: #"\bM(\d+)\b"#, options: .regularExpression) else { return nil }
        return Int(name[r].dropFirst())
    }
    /// Chip tier, parsed from `name` (nil if not an M-series name).
    public var tier: Tier? {
        guard generation != nil else { return nil }
        let words = name.lowercased().split(separator: " ")
        for t in [Tier.ultra, .max, .pro] where words.contains(Substring(t.rawValue)) { return t }
        return .base
    }

    public func supports(_ family: String) -> Bool { families.contains(family) }

    /// Short identifier for per-machine files, e.g. "Apple-M1-Pro-16c".
    public var identifier: String {
        let base = name.map { $0.isLetter || $0.isNumber ? $0 : "-" }
        return String(base) + (gpuCores.map { "-\($0)c" } ?? "")
    }

    public var summary: String {
        let gb = Double(recommendedWorkingSet) / 1_073_741_824
        return "\(name) (\(architecture)\(gpuCores.map { ", \($0) GPU cores" } ?? "")), "
            + "max working set \(String(format: "%.1f", gb)) GB, families: \(families.joined(separator: " "))"
    }

    public init(name: String, architecture: String, gpuCores: Int?, families: [String], maxThreadgroupMemory: Int,
                maxThreadsPerThreadgroup: Int, recommendedWorkingSet: UInt64) {
        self.name = name; self.architecture = architecture; self.gpuCores = gpuCores; self.families = families
        self.maxThreadgroupMemory = maxThreadgroupMemory; self.maxThreadsPerThreadgroup = maxThreadsPerThreadgroup
        self.recommendedWorkingSet = recommendedWorkingSet
    }

    public init(device: MTLDevice) {
        let known: [(MTLGPUFamily, String)] = [(.apple7, "apple7"), (.apple8, "apple8"), (.apple9, "apple9"),
                                               (.apple10, "apple10"), (.metal3, "metal3"), (.metal4, "metal4")]
        self.init(name: device.name, architecture: device.architecture.name, gpuCores: Self.ioRegistryGPUCores(),
                  families: known.filter { device.supportsFamily($0.0) }.map(\.1),
                  maxThreadgroupMemory: device.maxThreadgroupMemoryLength,
                  maxThreadsPerThreadgroup: device.maxThreadsPerThreadgroup.width,
                  recommendedWorkingSet: device.recommendedMaxWorkingSetSize)
    }

    /// "gpu-core-count" of the first AGXAccelerator service.
    static func ioRegistryGPUCores() -> Int? {
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &iterator)
                == KERN_SUCCESS else { return nil }
        defer { IOObjectRelease(iterator) }
        let service = IOIteratorNext(iterator)
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        let value = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)
        return (value?.takeRetainedValue() as? NSNumber)?.intValue
    }
}
