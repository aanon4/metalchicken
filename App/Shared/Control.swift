import Foundation

/// The menu app's control channel to the helper (XPC, local only).
/// Structured values travel as JSON of the library's Codable types
/// (`ModelHost.Snapshot`, `ModelHost.Settings`, `[ModelCatalog.Entry]`).
enum Control {
    static let machService = "dev.metalchicken.helper.xpc"
    static let agentPlist = "dev.metalchicken.helper.plist"
    static let appIdentifier = "dev.metalchicken.MetalChicken"
    static var logFile: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/MetalChicken/helper.log")
    }
}

@objc protocol ChickenControl {
    /// JSON `ModelHost.Snapshot`.
    func snapshot(reply: @escaping @Sendable (Data) -> Void)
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
    /// JSON `ModelHost.Settings`; nil, or why not.
    func update(settings: Data, reply: @escaping @Sendable (String?) -> Void)
}
