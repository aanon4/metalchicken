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
    init(host: ModelHost) { self.host = host }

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

    func update(settings: Data, reply: @escaping @Sendable (String?) -> Void) {
        do {
            try host.update(try JSONDecoder().decode(ModelHost.Settings.self, from: settings))
            reply(nil)
        } catch { reply("\(error)") }
    }
}

final class Delegate: NSObject, NSXPCListenerDelegate {
    let service: Service
    init(service: Service) { self.service = service }
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection c: NSXPCConnection) -> Bool {
        // Only the menu app. Ad hoc signing can only name its identifier;
        // with a team certificate this should also pin the team.
        c.setCodeSigningRequirement("identifier \"\(Control.appIdentifier)\"")
        c.exportedInterface = NSXPCInterface(with: ChickenControl.self)
        c.exportedObject = service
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
host.start()
dispatchMain()
