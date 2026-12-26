import AppKit
import Foundation
import ServiceManagement
import SwiftUI

/// Menu bar app (spike): registers the helper as a login item and pings it.
/// Also runs headless: MetalChicken --register | --unregister | --status | --ping
@MainActor
final class Spike: ObservableObject {
    @Published var text = "idle"
    let agent = SMAppService.agent(plistName: Control.agentPlist)

    var statusText: String {
        switch agent.status {
        case .notRegistered: "not registered"
        case .enabled: "enabled"
        case .requiresApproval: "requires approval (System Settings > General > Login Items)"
        case .notFound: "not found"
        @unknown default: "unknown"
        }
    }

    func register() -> String {
        do { try agent.register(); return "registered: \(statusText)" } catch { return "register failed: \(error)" }
    }

    func unregister() -> String {
        do { try agent.unregister(); return "unregistered: \(statusText)" } catch { return "unregister failed: \(error)" }
    }

    nonisolated static func ping(timeout: TimeInterval = 10) -> String {
        let c = NSXPCConnection(machServiceName: Control.machService)
        c.remoteObjectInterface = NSXPCInterface(with: ChickenControl.self)
        c.resume()
        defer { c.invalidate() }
        let done = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable { var text = "no reply" }
        let box = Box()
        let proxy = c.remoteObjectProxyWithErrorHandler { e in
            box.text = "XPC error: \(e.localizedDescription)"
            done.signal()
        } as? ChickenControl
        proxy?.ping { r in
            box.text = r
            done.signal()
        }
        if done.wait(timeout: .now() + timeout) == .timedOut { return "ping timed out" }
        return box.text
    }
}

@main
struct MetalChickenApp: App {
    @StateObject private var spike = Spike()

    init() {
        let args = CommandLine.arguments.dropFirst()
        guard let cmd = args.first, cmd.hasPrefix("--") else { return }
        let s = MainActor.assumeIsolated { Spike() }
        let out: String = MainActor.assumeIsolated {
            switch cmd {
            case "--register": return s.register()
            case "--unregister": return s.unregister()
            case "--status": return s.statusText
            case "--ping": return Spike.ping()
            default: return "unknown option \(cmd)"
            }
        }
        print(out)
        exit(0)
    }

    var body: some Scene {
        MenuBarExtra("MetalChicken", systemImage: "bird") {
            Text("Helper: \(spike.statusText)")
            Text(spike.text)
            Divider()
            Button("Register helper") { spike.text = spike.register() }
            Button("Unregister helper") { spike.text = spike.unregister() }
            Button("Ping helper") { spike.text = Spike.ping() }
            Divider()
            Button("Quit") { NSApplication.shared.terminate(nil) }
        }
    }
}
