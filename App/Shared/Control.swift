import Foundation
import Security

/// The menu app's control channel to the helper (XPC, local only).
/// Structured values travel as JSON of the library's Codable types
/// (`ModelHost.Snapshot`, `ModelHost.Settings`, `[ModelCatalog.Entry]`).
enum Control {
    static let machService = "dev.metalchicken.helper.xpc"
    static let agentPlist = "dev.metalchicken.helper.plist"
    static let appIdentifier = "dev.metalchicken.MetalChicken"
    static let helperIdentifier = "dev.metalchicken.helper"

    /// A code signing requirement for a peer with `identifier`: signed by
    /// the same team as this process when it has one (a build signed ad
    /// hoc can only name the identifier).
    static func peerRequirement(_ identifier: String) -> String {
        let id = "identifier \"\(identifier)\""
        guard let team = ownTeam() else { return id }
        return "anchor apple generic and \(id) and certificate leaf[subject.OU] = \"\(team)\""
    }

    /// The team that signed this process (nil when ad hoc).
    static func ownTeam() -> String? {
        var code: SecCode?
        var staticCode: SecStaticCode?
        var info: CFDictionary?
        guard SecCodeCopySelf([], &code) == errSecSuccess, let code,
              SecCodeCopyStaticCode(code, [], &staticCode) == errSecSuccess, let staticCode,
              SecCodeCopySigningInformation(staticCode, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess
        else { return nil }
        return (info as? [String: Any])?[kSecCodeInfoTeamIdentifier as String] as? String
    }
    static var logFile: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/MetalChicken/helper.log")
    }
}

@objc protocol ChickenControl {
    /// JSON `ModelHost.Snapshot`.
    func snapshot(reply: @escaping @Sendable (Data) -> Void)
    /// From now on the helper calls this connection's exported
    /// `ChickenClient` with each changed snapshot (coalesced); replies with
    /// the current one.
    func subscribe(reply: @escaping @Sendable (Data) -> Void)
    /// JSON `[ModelCatalog.Entry]`.
    func catalog(reply: @escaping @Sendable (Data) -> Void)
    /// Starts loading a copy ("instance:format"); nil, or why not.
    func select(_ id: String, reply: @escaping @Sendable (String?) -> Void)
    func unload(reply: @escaping @Sendable () -> Void)
    /// Whether the weights' lock was released.
    func freeMemory(reply: @escaping @Sendable (Bool) -> Void)
    /// Queues a download of "instance:format"; nil, or why not.
    func download(_ id: String, reply: @escaping @Sendable (String?) -> Void)
    /// Stops a download (or forgets a failed one).
    func cancelDownload(_ id: String, reply: @escaping @Sendable () -> Void)
    /// Deletes a copy's folder; nil, or why not.
    func delete(_ id: String, reply: @escaping @Sendable (String?) -> Void)
    /// The user's choices for a model (JSON `[String: ModelOption.Value]`), which
    /// is reloaded if it is served; nil, or why not.
    func setOptions(_ id: String, values: Data, reply: @escaping @Sendable (String?) -> Void)
    /// JSON `ModelHost.Settings`; nil, or why not.
    func update(settings: Data, reply: @escaping @Sendable (String?) -> Void)
}

/// What the menu app exports on its connection: the helper pushes changes.
@objc protocol ChickenClient {
    /// JSON `ModelHost.Snapshot`.
    func changed(snapshot: Data)
}
