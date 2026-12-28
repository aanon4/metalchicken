import Foundation

enum DiskSpace {
    /// Bytes free on the volume holding `url`, or nil when unknown. The
    /// "important usage" figure counts purgeable space, but some systems
    /// report it as 0 with the disk nearly empty (seen on macOS 27.2), so
    /// the larger of it and the plain figure is used.
    static func free(at url: URL) -> Int64? {
        let v = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey,
                                                  .volumeAvailableCapacityKey])
        return larger(important: v?.volumeAvailableCapacityForImportantUsage,
                      plain: v?.volumeAvailableCapacity.map(Int64.init))
    }

    static func larger(important: Int64?, plain: Int64?) -> Int64? {
        [important, plain].compactMap { $0 }.max()
    }
}
