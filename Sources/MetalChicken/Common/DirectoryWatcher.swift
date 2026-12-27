import CoreServices
import Foundation

/// Calls `onChange` (on a queue of its own, at most once per `latency`)
/// when anything changes under the watched folders, sub-folders included
/// (FSEvents). Paths containing a part that `ignore` accepts do not count
/// (the fetcher's `.partial` work). Folders that do not exist yet are
/// created, so their contents can be watched. Stops when released.
public final class DirectoryWatcher: @unchecked Sendable {
    private var stream: FSEventStreamRef?
    private let queue = DispatchQueue(label: "chicken.watcher")
    private let onChange: @Sendable () -> Void
    private let ignore: @Sendable (String) -> Bool

    public init?(_ directories: [URL], latency: TimeInterval = 1,
                 ignore: @escaping @Sendable (String) -> Bool = { $0.hasSuffix(".partial") },
                 onChange: @escaping @Sendable () -> Void) {
        self.onChange = onChange
        self.ignore = ignore
        for d in directories { try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
        var context = FSEventStreamContext(version: 0, info: Unmanaged.passUnretained(self).toOpaque(),
                                           retain: nil, release: nil, copyDescription: nil)
        let callback: FSEventStreamCallback = { _, info, count, paths, _, _ in
            guard let info else { return }
            let me = Unmanaged<DirectoryWatcher>.fromOpaque(info).takeUnretainedValue()
            let list = unsafeBitCast(paths, to: NSArray.self) as? [String] ?? []
            if list.prefix(count).contains(where: { p in !p.split(separator: "/").contains { me.ignore(String($0)) } }) {
                me.onChange()
            }
        }
        guard let s = FSEventStreamCreate(nil, callback, &context, directories.map(\.path) as CFArray,
                                          FSEventStreamEventId(kFSEventStreamEventIdSinceNow), latency,
                                          FSEventStreamCreateFlags(kFSEventStreamCreateFlagFileEvents
                                                                   | kFSEventStreamCreateFlagNoDefer
                                                                   | kFSEventStreamCreateFlagUseCFTypes))
        else { return nil }
        stream = s
        FSEventStreamSetDispatchQueue(s, queue)
        guard FSEventStreamStart(s) else {
            FSEventStreamInvalidate(s)
            FSEventStreamRelease(s)
            return nil
        }
    }

    deinit {
        guard let s = stream else { return }
        FSEventStreamStop(s)
        FSEventStreamInvalidate(s)
        FSEventStreamRelease(s)
        queue.sync {}   // no callback runs after this
    }
}
