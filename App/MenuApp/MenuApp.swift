import AppKit
import Foundation
import MetalChicken
import ServiceManagement
import SwiftUI

// Menu bar front end. The model runs in the helper (chickend), registered
// as a login item on first launch; this app only shows and controls it.
// Headless use (scripts, checks): MetalChicken --register | --unregister |
// --snapshot | --catalog | --select ID | --unload | --free

final class ReplyBox<T>: @unchecked Sendable { var value: T? }

/// The XPC connection to the helper.
final class HelperLink: @unchecked Sendable {
    private let lock = NSLock()
    private var connection: NSXPCConnection?

    private func proxy(_ onError: @escaping @Sendable (String) -> Void) -> ChickenControl? {
        lock.lock()
        defer { lock.unlock() }
        if connection == nil {
            let c = NSXPCConnection(machServiceName: Control.machService)
            c.remoteObjectInterface = NSXPCInterface(with: ChickenControl.self)
            c.invalidationHandler = { [weak self] in self?.lock.withLock { self?.connection = nil } }
            c.resume()
            connection = c
        }
        return connection?.remoteObjectProxyWithErrorHandler { onError($0.localizedDescription) } as? ChickenControl
    }

    /// Calls the helper and waits for the reply (nil: no helper / error).
    func call<T: Sendable>(timeout: TimeInterval = 5, _ body: (ChickenControl, @escaping @Sendable (T) -> Void) -> Void) -> T? {
        let box = ReplyBox<T>()
        let done = DispatchSemaphore(value: 0)
        guard let p = proxy({ _ in done.signal() }) else { return nil }
        body(p) { v in
            box.value = v
            done.signal()
        }
        _ = done.wait(timeout: .now() + timeout)
        return box.value
    }

    func snapshot() -> ModelHost.Snapshot? {
        call { p, r in p.snapshot(reply: r) }.flatMap { try? JSONDecoder().decode(ModelHost.Snapshot.self, from: $0) }
    }

    func catalog() -> [ModelCatalog.Entry]? {
        call(timeout: 30) { p, r in p.catalog(reply: r) }.flatMap { try? JSONDecoder().decode([ModelCatalog.Entry].self, from: $0) }
    }

    /// nil on success, else the reason.
    func select(_ id: String) -> String? {
        let r: String?? = call { p, r in p.select(id, reply: r) }
        return r ?? "the helper did not answer"
    }

    func unload() -> Bool { (call { p, r in p.unload { r(true) } } as Bool?) ?? false }

    func freeMemory() -> Bool { call { p, r in p.freeMemory(reply: r) } ?? false }

    func update(_ s: ModelHost.Settings) -> String? {
        guard let data = try? JSONEncoder().encode(s) else { return "could not encode settings" }
        let r: String?? = call { p, r in p.update(settings: data, reply: r) }
        return r ?? "the helper did not answer"
    }
}

@MainActor
final class Model: ObservableObject {
    @Published var snapshot: ModelHost.Snapshot?
    @Published var entries: [ModelCatalog.Entry] = []
    @Published var message: String?
    @Published var draft = ModelHost.Settings()
    @Published var editing = false
    let link = HelperLink()
    let agent = SMAppService.agent(plistName: Control.agentPlist)
    private var timer: Timer?

    init() {
        if agent.status != .enabled {
            do { try agent.register() } catch { message = "Could not register the helper: \(error.localizedDescription)" }
        }
        refreshCatalog()
        poll()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.poll() }
        }
    }

    var helperState: String {
        switch agent.status {
        case .enabled: "running"
        case .requiresApproval: "needs approval in System Settings > General > Login Items"
        case .notRegistered: "not registered"
        case .notFound: "not found"
        @unknown default: "unknown"
        }
    }

    func poll() {
        let link = self.link
        Task.detached {
            let s = link.snapshot()
            await MainActor.run {
                self.snapshot = s
                if let s, !self.editing { self.draft = s.settings }
            }
        }
    }

    func refreshCatalog() {
        let link = self.link
        Task.detached {
            let e = link.catalog() ?? []
            await MainActor.run { self.entries = e }
        }
    }

    func run(_ work: @escaping @Sendable (HelperLink) -> String?) {
        let link = self.link
        Task.detached {
            let m = work(link)
            await MainActor.run {
                self.message = m
                self.poll()
            }
        }
    }

    var symbol: String {
        guard let s = snapshot else { return "bird" }
        if s.pending { return "hourglass" }
        switch s.status.phase {
        case .stopped, .unlocked: return "bird"
        case .loading, .warming: return "hourglass"
        case .ready, .busy: return "bird.fill"
        case .failed: return "exclamationmark.triangle"
        }
    }
}

func size(_ b: Int) -> String { ModelCatalog.size(b) }

struct StatusView: View {
    let snapshot: ModelHost.Snapshot?
    let helperState: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let s = snapshot {
                let st = s.status
                Text(st.model ?? "No model").font(.headline)
                Text(phaseText(s)).foregroundStyle(st.phase == .failed ? .red : .secondary)
                if let e = st.error { Text(e).font(.caption).foregroundStyle(.red).lineLimit(3) }
                if let endpoint = s.endpoint {
                    HStack {
                        Text(endpoint).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(endpoint, forType: .string)
                        } label: { Image(systemName: "doc.on.doc") }
                            .buttonStyle(.borderless).help("Copy the API address")
                    }
                }
            } else {
                Text("Helper not reachable").font(.headline)
                Text("Helper: \(helperState)").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    func phaseText(_ s: ModelHost.Snapshot) -> String {
        let st = s.status
        if s.pending && st.phase != .loading { return "Starting…" }
        var t: String
        switch st.phase {
        case .stopped: t = "Stopped"
        case .loading: t = "Loading…"
        case .ready: t = "Ready"
        case .busy: t = "Serving \(st.running) request\(st.running == 1 ? "" : "s")" + (st.waiting > 0 ? ", \(st.waiting) waiting" : "")
        case .warming: t = "Warming up (locking weights)…"
        case .unlocked: t = "Idle: memory released"
        case .failed: t = "Failed"
        }
        if st.lockedBytes > 0 { t += " · \(size(st.lockedBytes)) locked" }
        if st.tokensGenerated > 0 { t += " · \(st.tokensGenerated) tokens" }
        return t
    }
}

struct ModelList: View {
    let entries: [ModelCatalog.Entry]
    let current: String?
    let select: (ModelCatalog.Entry) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if entries.isEmpty {
                Text("No models found in Hugging Face's cache or ~/Library/Application Support/MetalChicken/Models.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            ForEach(entries) { e in
                Button { select(e) } label: {
                    HStack(alignment: .top) {
                        Image(systemName: e.id == current ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(e.support.isSupported ? Color.accentColor : .secondary)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(e.name + (e.revision.map { " @" + $0.prefix(8) } ?? ""))
                                .fontWeight(e.support.isSupported ? .medium : .regular)
                            Text("\(e.source == .huggingFace ? "Hugging Face" : "converted") · \(e.format) · \(size(e.gpuBytes))")
                                .font(.caption).foregroundStyle(.secondary)
                            if let why = e.support.reason {
                                Text(why).font(.caption).foregroundStyle(.secondary).lineLimit(3)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!e.support.isSupported)
                .opacity(e.support.isSupported ? 1 : 0.5)
            }
        }
    }
}

struct SettingsForm: View {
    @Binding var draft: ModelHost.Settings
    @Binding var editing: Bool
    let apply: () -> Void
    @State private var launchAtLogin = SMAppService.mainApp.status == .enabled

    var body: some View {
        Form {
            TextField("Port", value: $draft.port, format: .number.grouping(.never))
            TextField("Context (tokens)", value: $draft.context, format: .number.grouping(.never))
            TextField("Idle minutes before releasing memory (0: never)", value: $draft.idleUnlockMinutes, format: .number)
            Toggle("Lock weights in memory while serving", isOn: $draft.lockWeights)
            Toggle("Speculative decoding (models with an MTP head)", isOn: $draft.speculative)
            Toggle("Prefix cache", isOn: $draft.prefixCache)
            Toggle("Load the last model when the helper starts", isOn: $draft.loadAtStart)
            Toggle("Open this menu at login", isOn: $launchAtLogin)
                .onChange(of: launchAtLogin) { _, on in
                    try? on ? SMAppService.mainApp.register() : SMAppService.mainApp.unregister()
                }
            HStack {
                Button("Apply") { apply(); editing = false }
                Button("Cancel") { editing = false }
            }
        }
        .formStyle(.grouped)
        .onChange(of: draft) { _, _ in editing = true }
    }
}

struct Panel: View {
    @ObservedObject var model: Model

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            StatusView(snapshot: model.snapshot, helperState: model.helperState)
            if let m = model.message {
                Text(m).font(.caption).foregroundStyle(.orange).lineLimit(4)
            }
            HStack {
                Button("Unload") { model.run { $0.unload() ? nil : "The helper did not answer" } }
                    .disabled(model.snapshot?.modelID == nil)
                Button("Free memory now") {
                    model.run { $0.freeMemory() ? nil : "Nothing to release (or a request is running)" }
                }
                .disabled(!(model.snapshot?.status.phase == .ready && (model.snapshot?.status.lockedBytes ?? 0) > 0))
            }
            Divider()
            HStack {
                Text("Models").font(.headline)
                Spacer()
                Button { model.refreshCatalog() } label: { Image(systemName: "arrow.clockwise") }
                    .buttonStyle(.borderless).help("Scan for models again")
            }
            ScrollView {
                ModelList(entries: model.entries, current: model.snapshot?.modelID) { e in
                    model.run { $0.select(e.id) }
                }
            }
            .frame(maxHeight: 260)
            Divider()
            DisclosureGroup("Settings") {
                SettingsForm(draft: $model.draft, editing: $model.editing) {
                    let s = model.draft
                    model.run { $0.update(s) }
                }
            }
            Divider()
            HStack {
                Button("Open Log") { NSWorkspace.shared.open(Control.logFile) }
                Button("Models Folder") {
                    let d = ModelCatalog.defaultModelsDirectory
                    try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(d)
                }
                Spacer()
                Button("Quit") { NSApplication.shared.terminate(nil) }
                    .help("Quits the menu; the helper keeps serving")
            }
        }
        .padding(12)
        .frame(width: 380)
    }
}

@main
struct MetalChickenApp: App {
    @StateObject private var model = Model()

    init() {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let cmd = args.first, cmd.hasPrefix("--") else { return }
        print(Self.headless(cmd, args.dropFirst().first))
        exit(0)
    }

    static func headless(_ cmd: String, _ arg: String?) -> String {
        let link = HelperLink()
        let agent = SMAppService.agent(plistName: Control.agentPlist)
        func json<T: Encodable>(_ v: T?) -> String {
            guard let v else { return "no answer from the helper" }
            let e = JSONEncoder()
            e.outputFormatting = [.prettyPrinted, .sortedKeys]
            return (try? e.encode(v)).map { String(decoding: $0, as: UTF8.self) } ?? "?"
        }
        switch cmd {
        case "--register":
            do { try agent.register(); return "registered (\(agent.status.rawValue))" } catch { return "register failed: \(error)" }
        case "--unregister":
            do { try agent.unregister(); return "unregistered" } catch { return "unregister failed: \(error)" }
        case "--snapshot": return json(link.snapshot())
        case "--catalog": return json(link.catalog())
        case "--select": return arg.map { link.select($0) ?? "selected" } ?? "--select needs a catalog id"
        case "--unload": return link.unload() ? "unloaded" : "no answer from the helper"
        case "--free": return link.freeMemory() ? "released" : "nothing released"
        default: return "unknown option \(cmd)"
        }
    }

    var body: some Scene {
        MenuBarExtra {
            Panel(model: model)
        } label: {
            Image(systemName: model.symbol)
        }
        .menuBarExtraStyle(.window)
    }
}
