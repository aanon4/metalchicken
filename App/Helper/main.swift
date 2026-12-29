import Foundation
import MetalChicken

// Background helper: serves the selected model over HTTP (127.0.0.1) and
// answers the menu app over XPC. Started by launchd (see the app's launch
// agent); logs to ~/Library/Logs/MetalChicken/helper.log.

let logURL = Control.logFile
try? FileManager.default.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
if isatty(STDERR_FILENO) == 0 { freopen(logURL.path, "a", stderr) }
setvbuf(stderr, nil, _IOLBF, 0)

@Sendable func log(_ line: String) {
    let stamp = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withInternetDateTime])
    FileHandle.standardError.write(Data("\(stamp) \(line)\n".utf8))
}

final class Service: NSObject, ChickenControl {
    let host: ModelHost
    let pusher: Pusher
    init(host: ModelHost) {
        self.host = host
        pusher = Pusher(host: host)
        super.init()
        host.onChange = { [pusher] in pusher.changed() }
    }

    func subscribe(reply: @escaping @Sendable (Data) -> Void) {
        if let c = NSXPCConnection.current() {
            pusher.add(c)
            log("pid \(c.processIdentifier) subscribed")
        }
        reply(Self.json(host.snapshot()))
    }

    static func json<T: Encodable>(_ v: T) -> Data { (try? JSONEncoder().encode(v)) ?? Data() }

    func snapshot(reply: @escaping @Sendable (Data) -> Void) { reply(Self.json(host.snapshot())) }

    func catalog(reply: @escaping @Sendable (Data) -> Void) { reply(Self.json(host.catalog().entries)) }

    func select(_ id: String, reply: @escaping @Sendable (String?) -> Void) {
        do { try host.select(id); reply(nil) } catch { reply("\(error)") }
    }

    func unload(reply: @escaping @Sendable () -> Void) { host.unload(); reply() }

    func download(_ id: String, reply: @escaping @Sendable (String?) -> Void) {
        do { try host.download(id); reply(nil) } catch { reply("\(error)") }
    }

    func cancelDownload(_ id: String, reply: @escaping @Sendable () -> Void) { host.cancelDownload(id); reply() }

    func delete(_ id: String, reply: @escaping @Sendable (String?) -> Void) {
        do { try host.delete(id); reply(nil) } catch { reply("\(error)") }
    }

    func freeMemory(reply: @escaping @Sendable (Bool) -> Void) { reply(host.freeMemory()) }

    func setOptions(_ id: String, values: Data, reply: @escaping @Sendable (String?) -> Void) {
        do {
            try host.setOptions(id, try JSONDecoder().decode([String: ModelOption.Value].self, from: values))
            reply(nil)
        } catch { reply("\(error)") }
    }

    func update(settings: Data, reply: @escaping @Sendable (String?) -> Void) {
        do {
            try host.update(try JSONDecoder().decode(ModelHost.Settings.self, from: settings))
            reply(nil)
        } catch { reply("\(error)") }
    }
}

/// Pushes snapshots to subscribed connections: on each host change, at
/// most every `interval` (a change inside the interval is sent at its
/// end, as the snapshot of that moment).
final class Pusher: @unchecked Sendable {
    let host: ModelHost
    let interval: TimeInterval = 0.2
    private let queue = DispatchQueue(label: "chickend.push")
    private var clients: [ObjectIdentifier: ChickenClient] = [:]
    private var lastSent = Date.distantPast
    private var scheduled = false

    init(host: ModelHost) { self.host = host }

    func add(_ c: NSXPCConnection) {
        let key = ObjectIdentifier(c)
        guard let proxy = c.remoteObjectProxyWithErrorHandler({ [weak self] _ in self?.remove(key) }) as? ChickenClient
        else { return }
        nonisolated(unsafe) let client = proxy      // used on `queue` only from here
        queue.async { self.clients[key] = client }
    }

    func remove(_ key: ObjectIdentifier) { queue.async { self.clients[key] = nil } }

    func changed() {
        queue.async {
            guard !self.scheduled else { return }
            self.scheduled = true
            let wait = max(0, self.interval - Date().timeIntervalSince(self.lastSent))
            self.queue.asyncAfter(deadline: .now() + wait) { self.send() }
        }
    }

    private func send() {
        scheduled = false
        lastSent = Date()
        guard !clients.isEmpty else { return }
        let data = Service.json(host.snapshot())
        for c in clients.values { c.changed(snapshot: data) }
    }
}

final class Delegate: NSObject, NSXPCListenerDelegate {
    let service: Service
    init(service: Service) { self.service = service }
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection c: NSXPCConnection) -> Bool {
        // Only the menu app: its identifier, signed by our own team when we
        // have one (an ad hoc build can only name the identifier).
        c.setCodeSigningRequirement(Control.peerRequirement(Control.appIdentifier))
        c.exportedInterface = NSXPCInterface(with: ChickenControl.self)
        c.exportedObject = service
        c.remoteObjectInterface = NSXPCInterface(with: ChickenClient.self)
        let (pusher, key) = (service.pusher, ObjectIdentifier(c))
        c.invalidationHandler = { [weak pusher] in pusher?.remove(key) }
        c.interruptionHandler = { [weak pusher] in pusher?.remove(key) }
        c.resume()
        return true
    }
}

let host = ModelHost()
host.log = log
log("chickend \(getpid()) starting; settings \(host.settingsFile.path)")
let delegate = Delegate(service: Service(host: host))
let listener = NSXPCListener(machServiceName: Control.machService)
listener.delegate = delegate
listener.resume()
host.watchCatalog()
host.start()
dispatchMain()
