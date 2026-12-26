import Foundation

/// The menu app's control channel to the helper (XPC, local only).
enum Control {
    static let machService = "dev.metalchicken.helper.xpc"
    static let agentPlist = "dev.metalchicken.helper.plist"
    static let appIdentifier = "dev.metalchicken.MetalChicken"
}

@objc protocol ChickenControl {
    /// Process id, Metal device and whether the kernel sources were found.
    func ping(reply: @escaping @Sendable (String) -> Void)
}
