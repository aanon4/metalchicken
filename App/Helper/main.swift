import Foundation
import MetalChicken

/// Background helper (spike): answers the menu app over XPC.
final class Service: NSObject, ChickenControl {
    func ping(reply: @escaping @Sendable (String) -> Void) {
        var parts = ["pid \(getpid())"]
        do {
            let ctx = try MetalContext()
            parts.append(ctx.deviceSummary.split(separator: "\n").first.map(String.init) ?? "?")
            parts.append("kernels: \(MetalContext.kernelIndex.count) functions")
        } catch {
            parts.append("Metal failed: \(error)")
        }
        parts.append("bundle \(Bundle.main.bundleURL.lastPathComponent)")
        reply(parts.joined(separator: "; "))
    }
}

final class Delegate: NSObject, NSXPCListenerDelegate {
    let service = Service()
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection c: NSXPCConnection) -> Bool {
        // Only the menu app. Ad hoc signing can only name its identifier;
        // with a team certificate this also pins the team.
        c.setCodeSigningRequirement("identifier \"\(Control.appIdentifier)\"")
        c.exportedInterface = NSXPCInterface(with: ChickenControl.self)
        c.exportedObject = service
        c.resume()
        return true
    }
}

let delegate = Delegate()
let listener = NSXPCListener(machServiceName: Control.machService)
listener.delegate = delegate
listener.resume()
FileHandle.standardError.write(Data("chickend \(getpid()) listening on \(Control.machService)\n".utf8))
dispatchMain()
