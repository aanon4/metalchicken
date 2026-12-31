import AppKit
import Foundation
import MetalChicken
import ServiceManagement
import SwiftUI

// Menu bar front end. The model runs in the helper (chickend), registered
// as a login item on first launch; this app only shows and controls it.
// Headless use (scripts, checks): MetalChicken --register | --unregister |
// --snapshot | --catalog | --select ID | --download ID | --cancel ID |
// --delete ID | --unload | --free (IDs: instance:format) | --options ID [KEY=VALUE ...]
// (sets the model's options, those not named to their defaults) | --watch SECONDS
// | --chat TEXT [MODE] (the served model's reply, as the chat
// window asks for it, in a thinking mode)
// (--watch prints each pushed snapshot's phase, downloads and catalog version)

final class ReplyBox<T>: @unchecked Sendable { var value: T? }

/// Receives the helper's pushes on the app's connection.
final class ClientEndpoint: NSObject, ChickenClient, @unchecked Sendable {
    let handler: @Sendable (Data) -> Void
    init(_ handler: @escaping @Sendable (Data) -> Void) { self.handler = handler }
    func changed(snapshot: Data) { handler(snapshot) }
}

/// The XPC connection to the helper. `onPush` gets the snapshots a
/// subscription sends; `onLost` is called when the connection breaks (the
/// helper exited or was replaced: subscribe again).
final class HelperLink: @unchecked Sendable {
    private let lock = NSLock()
    private var connection: NSXPCConnection?
    var onPush: (@Sendable (ModelHost.Snapshot) -> Void)?
    var onLost: (@Sendable () -> Void)?

    private func proxy(_ onError: @escaping @Sendable (String) -> Void) -> ChickenControl? {
        lock.lock()
        defer { lock.unlock() }
        if connection == nil {
            let c = NSXPCConnection(machServiceName: Control.machService)
            // Only our helper (signed by our team, when we have one).
            c.setCodeSigningRequirement(Control.peerRequirement(Control.helperIdentifier))
            c.remoteObjectInterface = NSXPCInterface(with: ChickenControl.self)
            c.exportedInterface = NSXPCInterface(with: ChickenClient.self)
            c.exportedObject = ClientEndpoint { [weak self] data in
                if let s = try? JSONDecoder().decode(ModelHost.Snapshot.self, from: data) { self?.onPush?(s) }
            }
            c.interruptionHandler = { [weak self] in self?.onLost?() }
            c.invalidationHandler = { [weak self] in
                self?.lock.withLock { self?.connection = nil }
                self?.onLost?()
            }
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

    /// Asks the helper to push changes from now on; the current snapshot.
    func subscribe() -> ModelHost.Snapshot? {
        call { p, r in p.subscribe(reply: r) }.flatMap { try? JSONDecoder().decode(ModelHost.Snapshot.self, from: $0) }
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

    func download(_ id: String) -> String? {
        let r: String?? = call { p, r in p.download(id, reply: r) }
        return r ?? "the helper did not answer"
    }

    func cancelDownload(_ id: String) -> Bool { (call { p, r in p.cancelDownload(id) { r(true) } } as Bool?) ?? false }

    func delete(_ id: String) -> String? {
        let r: String?? = call(timeout: 60) { p, r in p.delete(id, reply: r) }
        return r ?? "the helper did not answer"
    }

    func freeMemory() -> Bool { call { p, r in p.freeMemory(reply: r) } ?? false }

    func setOptions(_ id: String, _ values: [String: ModelOption.Value]) -> String? {
        guard let data = try? JSONEncoder().encode(values) else { return "could not encode the options" }
        let r: String?? = call { p, r in p.setOptions(id, values: data, reply: r) }
        return r ?? "the helper did not answer"
    }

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
    /// "Open this menu at login" as the settings window shows it, and as it is.
    @Published var loginDraft = SMAppService.mainApp.status == .enabled
    @Published var loginEnabled = SMAppService.mainApp.status == .enabled

    /// The settings window differs from what is in effect (Apply / Undo).
    var editing: Bool {
        (snapshot.map { !Self.sameSettings(draft, $0.settings) } ?? false) || loginDraft != loginEnabled
    }

    /// Equal but for the model served and its options (chosen in the panel, not the window).
    static func sameSettings(_ a: ModelHost.Settings, _ b: ModelHost.Settings) -> Bool {
        var a = a
        a.model = b.model
        a.modelOptions = b.modelOptions
        return a == b
    }

    /// Applies the settings window: the login item here, the rest in the helper.
    func applySettings() {
        if loginDraft != loginEnabled {
            do {
                try loginDraft ? SMAppService.mainApp.register() : SMAppService.mainApp.unregister()
                message = nil
            } catch {
                message = "Could not change opening at login: \(error.localizedDescription)"
            }
            loginEnabled = SMAppService.mainApp.status == .enabled
            loginDraft = loginEnabled
        }
        if let current = snapshot?.settings, !Self.sameSettings(draft, current) {
            let s = draft
            run { $0.update(s) }
        }
    }

    /// Puts the settings window back to what is in effect.
    func undoSettings() {
        if let s = snapshot?.settings { draft = s }
        loginDraft = loginEnabled
    }
    /// The format picked per instance (default: a copy here, else the first offered).
    @Published var picked: [String: String] = [:]
    /// The list's filter: every word must appear (any case) in the name,
    /// repo, description, licence or a format.
    @Published var filter = ""

    var filtered: [ModelCatalog.Entry] {
        let words = filter.lowercased().split(whereSeparator: \.isWhitespace)
        guard !words.isEmpty else { return entries }
        return entries.filter { e in
            let text = ([e.id, e.repo, e.description ?? "", e.license ?? ""] + e.formats + e.copies.map(\.format))
                .joined(separator: " ").lowercased()
            return words.allSatisfy { text.contains($0) }
        }
    }
    /// The helper's catalog version of `entries` (nil: none fetched yet).
    private var catalogVersion: Int?
    private var fetchingCatalog = false
    let link = HelperLink()
    let agent = SMAppService.agent(plistName: Control.agentPlist)
    private var subscribing = false
    /// Seconds before trying to subscribe again while the helper does not answer.
    private var retryDelay: TimeInterval = 1

    init() {
        if agent.status != .enabled {
            do { try agent.register() } catch { message = "Could not register the helper: \(error.localizedDescription)" }
        }
        link.onPush = { [weak self] s in Task { @MainActor in self?.apply(s) } }
        // The helper exited or was replaced: launchd starts it again for the
        // next message, so subscribe again.
        link.onLost = { [weak self] in Task { @MainActor in self?.subscribe() } }
        subscribe()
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

    /// Subscribes to the helper's changes; while it does not answer, tries
    /// again after a growing delay (1 s to 10 s).
    func subscribe() {
        guard !subscribing else { return }
        subscribing = true
        let link = self.link
        Task.detached {
            let s = link.subscribe()
            await MainActor.run {
                self.subscribing = false
                if let s {
                    self.retryDelay = 1
                    self.apply(s)
                } else {
                    self.snapshot = nil
                    let wait = self.retryDelay
                    self.retryDelay = min(10, self.retryDelay * 2)
                    Task { @MainActor in
                        try? await Task.sleep(for: .seconds(wait))
                        self.subscribe()
                    }
                }
            }
        }
    }

    /// A snapshot from the helper. Fetches the catalog when there is none
    /// yet, when the helper says it changed, or when a download stopped.
    func apply(_ s: ModelHost.Snapshot) {
        if s.catalogVersion != catalogVersion || entries.isEmpty
            || Set(snapshot?.downloads.map(\.id) ?? []) != Set(s.downloads.map(\.id)) {
            refreshCatalog(version: s.catalogVersion)
        }
        let unsaved = editing       // against the previous snapshot
        snapshot = s
        if !unsaved { draft = s.settings }
    }

    func refreshCatalog(version: Int? = nil) {
        guard !fetchingCatalog else { return }
        fetchingCatalog = true
        let link = self.link
        Task.detached {
            let e = link.catalog()
            await MainActor.run {
                self.fetchingCatalog = false
                guard let e else { return }     // no answer: tried again at the next poll
                self.entries = e
                if let version { self.catalogVersion = version }
            }
        }
    }

    func run(refresh: Bool = false, _ work: @escaping @Sendable (HelperLink) -> String?) {
        let link = self.link
        Task.detached {
            let m = work(link)
            await MainActor.run {
                self.message = m       // the change itself arrives as a push
                if refresh { self.refreshCatalog() }
            }
        }
    }

    /// The copy served or loading (nil also while the catalog is not here yet).
    var served: ModelCatalog.Copy? {
        guard let id = snapshot?.modelID else { return nil }
        return entries.lazy.flatMap(\.copies).first { $0.id == id }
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
    let unload: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let s = snapshot {
                let st = s.status
                title(st.model ?? "No model loaded", loaded: s.modelID != nil)
                Text(phaseText(s)).foregroundStyle(st.phase == .failed ? .red : .secondary)
                if let e = st.error { Text(e).font(.caption).foregroundStyle(.red).lineLimit(3) }
                if let endpoint = s.endpoint {
                    endpointRow(endpoint)
                } else {
                    placeholderRow
                }
            } else {
                title("Helper not reachable", loaded: false)
                Text("Helper: \(helperState)").font(.caption).foregroundStyle(.secondary)
                placeholderRow
            }
        }
    }

    /// The model's name after its circle, as in the list: filled when loaded
    /// (click to unload), else empty and grey, so the name stays in place.
    func title(_ name: String, loaded: Bool) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Button(action: unload) {
                Image(systemName: loaded ? "checkmark.circle.fill" : "circle").foregroundStyle(loaded ? Color.accentColor : .secondary)
            }
            .buttonStyle(.borderless).disabled(!loaded)
            .help(loaded ? "Stop serving (unload)" : "No model loaded").accessibilityLabel("Unload the model")
            Text(name).font(.headline)
        }
    }

    func endpointRow(_ endpoint: String) -> some View {
        HStack {
            Text(endpoint).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(endpoint, forType: .string)
            } label: { Image(systemName: "doc.on.doc") }
                .buttonStyle(.borderless).help("Copy the API address")
        }
    }

    /// The address line's space while there is none, so the panel keeps its height.
    var placeholderRow: some View { endpointRow("http://127.0.0.1:8080/v1").hidden().accessibilityHidden(true) }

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

extension VerticalAlignment {
    /// A model row's icon and name share their first text baseline.
    private enum RowTitle: AlignmentID {
        static func defaultValue(in d: ViewDimensions) -> CGFloat { d[.top] }
    }
    static let rowTitle = VerticalAlignment(RowTitle.self)
}

/// One row per instance: its formats (a picker when there are several),
/// the chosen format's copy here (use / delete) or its download (start /
/// progress / cancel).
struct ModelList: View {

    let entries: [ModelCatalog.Entry]
    let snapshot: ModelHost.Snapshot?
    @Binding var picked: [String: String]
    var filtering = false
    let run: (Bool, @escaping @Sendable (HelperLink) -> String?) -> Void
    @State private var confirmDelete: ModelCatalog.Copy?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if entries.isEmpty {
                Text(filtering ? "No models match the filter." : "No instances (the helper did not answer?).")
                    .font(.caption).foregroundStyle(.secondary)
            }
            ForEach(Array(entries.enumerated()), id: \.element.id) { i, e in
                if i > 0 { Divider().opacity(0.5) }
                row(e)
            }
        }
        .confirmationDialog("Delete \(confirmDelete?.id ?? "")?", isPresented: .init(get: { confirmDelete != nil },
                                                                                   set: { if !$0 { confirmDelete = nil } })) {
            Button("Delete \(size(confirmDelete?.diskBytes ?? 0))", role: .destructive) {
                if let id = confirmDelete?.id { run(true) { $0.delete(id) } }
                confirmDelete = nil
            }
        } message: {
            Text(confirmDelete?.directory.path ?? "")
        }
    }

    func format(_ e: ModelCatalog.Entry) -> String {
        picked[e.id] ?? e.copies.first(where: { e.formats.contains($0.format) })?.format ?? e.copies.first?.format ?? e.formats.first ?? "?"
    }

    @ViewBuilder func row(_ e: ModelCatalog.Entry) -> some View {
        let f = format(e)
        let id = "\(e.id):\(f)"
        let copy = e.copy(format: f)
        let download = snapshot?.downloads.first { $0.id == id }
        // Selected: serving, or loading / starting to.
        let serving = snapshot?.modelID == id
        // Not here, offered, not already downloading: the cloud downloads it.
        let canDownload = copy == nil && download == nil && e.formats.contains(f)
        HStack(alignment: .rowTitle, spacing: 8) {
            VStack(spacing: 6) {
                Button {
                    if serving {
                        run(false) { $0.unload() ? nil : "The helper did not answer" }
                    } else if let c = copy, c.support.isSupported {
                        run(false) { $0.select(c.id) }
                    } else if canDownload {
                        run(false) { $0.download(id) }
                    }
                } label: {
                    Image(systemName: serving ? "checkmark.circle.fill"
                          : copy != nil ? "circle" : download != nil ? "arrow.down.circle" : "icloud.and.arrow.down")
                        .foregroundStyle(copy?.support.isSupported == true || canDownload ? Color.accentColor : .secondary)
                }
                .buttonStyle(.borderless)
                .alignmentGuide(.rowTitle) { $0[.firstTextBaseline] }   // on the name's baseline
                .disabled(!serving && copy?.support.isSupported != true && !canDownload)
                .help(serving ? "Stop serving (unload)" : copy != nil ? "Serve this model"
                      : canDownload ? "Download \(f)" : download != nil ? "Downloading" : "Not offered for download")
                if let c = copy {
                    Spacer(minLength: 0)
                    Button { confirmDelete = c } label: { Image(systemName: "trash") }
                        .buttonStyle(.borderless).disabled(serving).help(serving ? "Unload it to delete" : "Delete this copy")
                }
            }
            .frame(maxHeight: .infinity, alignment: .top)    // the row's height (see fixedSize below)
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text(e.id).fontWeight(copy?.support.isSupported == true ? .medium : .regular)
                        .alignmentGuide(.rowTitle) { $0[.firstTextBaseline] }
                    Spacer(minLength: 4)
                    let formats = Array(Set(e.formats + e.copies.map(\.format))).sorted()
                    if formats.count > 1 {
                        Picker("", selection: Binding(get: { f }, set: { picked[e.id] = $0 })) {
                            ForEach(formats, id: \.self) { Text($0 + (e.copy(format: $0) != nil ? " ✓" : "")).tag($0) }
                        }
                        .labelsHidden().fixedSize()
                        .controlSize(.mini).font(.caption)
                    } else {
                        Text(f).font(.caption).foregroundStyle(.secondary)
                    }
                }
                Text("\(e.repo)" + (e.license.map { " · \($0)" } ?? "") + (e.gated ? " · gated" : ""))
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                if let c = copy {
                    Text("\(size(c.gpuBytes))" + (c.verified ? "" : " · not verified")).font(.caption).foregroundStyle(.secondary)
                    if let why = c.support.reason { Text(why).font(.caption).foregroundStyle(.secondary).lineLimit(3) }
                    if let d = e.draft, c.support.isSupported { draftView(d, id: "\(e.id):draft") }
                } else if let d = download {
                    downloadView(d)
                }
            }
        }
        // The row's own height, so the left column can fill it (trash at the bottom).
        .fixedSize(horizontal: false, vertical: true)
    }

    /// Its draft model: here, on its way, or to be had.
    @ViewBuilder func draftView(_ d: ModelCatalog.Draft, id: String) -> some View {
        if d.directory != nil {
            Text("with draft model").font(.caption).foregroundStyle(.secondary).help("\(d.repo): same answers, sooner")
        } else if let x = snapshot?.downloads.first(where: { $0.id == id }) {
            downloadView(x)
        } else {
            Button("Get its draft model") { run(false) { $0.download(id) } }
                .controlSize(.small).help("\(d.repo): same answers, sooner")
        }
    }

    @ViewBuilder func downloadView(_ d: ModelHost.Download) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                if d.state == .failed {
                    Text(d.error ?? "failed").font(.caption).foregroundStyle(.red).lineLimit(3)
                    Button("Retry") { run(false) { $0.download(d.id) } }.controlSize(.small)
                } else if let p = d.progress, p.total > 0 {
                    ProgressView(value: Double(p.done), total: Double(p.total)).controlSize(.small)
                } else {
                    ProgressView().controlSize(.small)
                }
                Button { run(false) { $0.cancelDownload(d.id) ? nil : "The helper did not answer" } } label: {
                    Image(systemName: "xmark.circle")
                }
                .buttonStyle(.borderless).help(d.state == .failed ? "Forget" : "Cancel (removes its partial files)")
            }
            if d.state != .failed {
                if d.state == .queued {
                    Text("Queued").font(.caption).foregroundStyle(.secondary)
                } else {
                    progressLine(d.progress)
                }
            }
        }
    }

    static func phaseSymbol(_ p: ModelFetcher.Progress.Phase) -> String {
        switch p {
        case .listing: "list.bullet"
        case .downloading: "arrow.down.circle"
        case .cloning: "doc.on.doc"
        case .checking: "checkmark.shield"
        case .converting: "arrow.triangle.2.circlepath"
        case .finishing: "shippingbox"
        case .done: "checkmark.circle"
        }
    }

    /// "<phase icon> file · X of Y" (the phase named in the icon's tooltip):
    /// the sizes always shown in full, the file name
    /// shortened in the middle to fit.
    @ViewBuilder func progressLine(_ p: ModelFetcher.Progress?) -> some View {
        if let p {
            HStack(spacing: 0) {
                Image(systemName: Self.phaseSymbol(p.phase)).help(p.phase.rawValue.capitalized)
                    .padding(.trailing, 3)
                Text(p.file).lineLimit(1).truncationMode(.middle)
                Text(" · \(size(Int(p.done))) of \(size(Int(p.total)))").lineLimit(1).fixedSize()
            }
            .font(.caption).foregroundStyle(.secondary)
        } else {
            Text("Starting…").font(.caption).foregroundStyle(.secondary)
        }
    }
}

/// The settings in a window of their own (opened from the panel).
struct SettingsWindow: View {
    static let id = "settings"
    @ObservedObject var model: Model

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if model.snapshot == nil {
                Text("The helper is not reachable: changes cannot be applied.")
                    .font(.caption).foregroundStyle(.orange).padding([.horizontal, .top], 16)
            }
            SettingsForm(draft: $model.draft, launchAtLogin: $model.loginDraft, editing: model.editing,
                         apply: model.applySettings, undo: model.undoSettings)
            if let m = model.message {
                Text(m).font(.caption).foregroundStyle(.orange).lineLimit(4).padding([.horizontal, .bottom], 16)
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
                Button("Quit MetalChicken") { NSApplication.shared.terminate(nil) }
                    .help("Quits the menu; the helper keeps serving")
            }
            .padding(16)
        }
        .frame(width: 460)
    }
}

struct SettingsForm: View {
    @Binding var draft: ModelHost.Settings
    @Binding var launchAtLogin: Bool
    let editing: Bool
    let apply: () -> Void
    let undo: () -> Void

    var body: some View {
        VStack(spacing: 0) { form; buttons }
    }

    var buttons: some View {
        HStack {
            Spacer()
            Button("Undo") { undo() }.disabled(!editing).help("Back to the settings in effect")
            Button("Apply") { apply() }.keyboardShortcut(.defaultAction).disabled(!editing)
        }
        .padding(.horizontal, 20).padding(.bottom, 12)
    }

    var form: some View {
        Form {
            TextField("Port", value: $draft.port, format: .number.grouping(.never))
            TextField("Context (tokens)", value: $draft.context, format: .number.grouping(.never))
            TextField("Idle minutes before releasing memory (0: never)", value: $draft.idleUnlockMinutes, format: .number)
            Toggle("Lock weights in memory while serving", isOn: $draft.lockWeights)
            Toggle("Speculative decoding (models with an MTP head)", isOn: $draft.speculative)
            Toggle("Prefix cache", isOn: $draft.prefixCache)
            Toggle("Load the last model when the helper starts", isOn: $draft.loadAtStart)
            Toggle("Open this menu at login", isOn: $launchAtLogin)
        }
        .formStyle(.grouped)
        // A grouped form scrolls: give it room for every row.
        .frame(height: 380)
    }
}

struct Panel: View {
    @ObservedObject var model: Model
    @Environment(\.openWindow) private var openWindow

    private func open(_ window: String) {
        // Close the menu panel first: it floats above normal windows, so
        // the window would open behind it.
        NSApplication.shared.keyWindow?.close()
        openWindow(id: window)
        NSApplication.shared.activate()     // no Dock icon: bring the window forward
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                StatusView(snapshot: model.snapshot, helperState: model.helperState) {
                    model.run { $0.unload() ? nil : "The helper did not answer" }
                }
                Spacer(minLength: 8)
                let served = model.served
                Button { open(ChatWindow.id) } label: { Image(systemName: "bubble.left.and.bubble.right") }
                    .buttonStyle(.borderless)
                    .disabled(model.snapshot?.endpoint == nil)
                    .help(model.snapshot?.endpoint == nil ? "No model loaded" : "Chat with this model")
                    .accessibilityLabel("Chat")
                ModelOptionsButton(model: served?.id, options: served?.options ?? [],
                                   chosen: served.flatMap { model.snapshot?.settings.modelOptions[$0.instance] } ?? [:]) { values in
                    if let id = served?.id { model.run { $0.setOptions(id, values) } }
                }
            }
            if let m = model.message {
                Text(m).font(.caption).foregroundStyle(.orange).lineLimit(4)
            }
            Divider()
            HStack(spacing: 4) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("Filter Models ...", text: $model.filter).textFieldStyle(.plain)
                if !model.filter.isEmpty {
                    Button { model.filter = "" } label: { Image(systemName: "xmark.circle.fill") }
                        .buttonStyle(.borderless).foregroundStyle(.secondary).help("Clear the filter")
                }
            }
            .padding(.horizontal, 6).padding(.vertical, 3)
            .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.12)))
            ScrollView(.vertical) {
                ModelList(entries: model.filtered, snapshot: model.snapshot, picked: $model.picked,
                          filtering: !model.filter.isEmpty) { refresh, work in
                    model.run(refresh: refresh, work)
                }
                .padding(.trailing, 14)     // clear of the scroll bar
            }
            // A fixed height: in a menu bar window a ScrollView shrinks to
            // its smallest size (one row) otherwise.
            .frame(height: 420)
            Divider()
            HStack {
                Button("Settings…") { open(SettingsWindow.id) }
                Spacer()
                Button("Free Memory") {
                    model.run { $0.freeMemory() ? nil : "Nothing to release (or a request is running)" }
                }
                .disabled(!(model.snapshot?.status.phase == .ready && (model.snapshot?.status.lockedBytes ?? 0) > 0))
                .help("Release the served model's locked memory now (it is locked again for the next request)")
            }
        }
        .padding(12)
        .frame(width: 380)
    }
}

@main
struct MetalChickenApp: App {
    @StateObject private var model = Model()
    @StateObject private var chat = Chat()

    init() {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let cmd = args.first, cmd.hasPrefix("--") else { return }
        print(Self.headless(cmd, args.dropFirst().first, Array(args.dropFirst(2))))
        exit(0)
    }

    nonisolated static func headless(_ cmd: String, _ arg: String?, _ more: [String] = []) -> String {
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
        case "--download": return arg.map { link.download($0) ?? "queued" } ?? "--download needs instance:format"
        case "--cancel": return arg.map { link.cancelDownload($0) ? "cancelled" : "no answer from the helper" } ?? "--cancel needs instance:format"
        case "--delete": return arg.map { link.delete($0) ?? "deleted" } ?? "--delete needs instance:format"
        case "--options":
            guard let id = arg else { return "--options needs instance:format" }
            var values: [String: ModelOption.Value] = [:]
            for a in more {
                let p = a.split(separator: "=", maxSplits: 1).map(String.init)
                guard p.count == 2 else { return "KEY=VALUE, not '\(a)'" }
                values[p[0]] = (try? JSONDecoder().decode(ModelOption.Value.self, from: Data(p[1].utf8))) ?? .text(p[1])
            }
            return link.setOptions(id, values) ?? "set"
        case "--watch":
            let until = Date().addingTimeInterval(TimeInterval(arg ?? "") ?? 10)
            let start = Date()
            @Sendable func line(_ s: ModelHost.Snapshot) -> String {
                let d = s.downloads.map { "\($0.id) \($0.state.rawValue) \($0.progress.map { "\($0.phase.rawValue) \($0.done)/\($0.total)" } ?? "")" }
                return String(format: "%6.2fs ", Date().timeIntervalSince(start))
                    + "\(s.status.phase.rawValue)\(s.pending ? " pending" : "") model=\(s.modelID ?? "-") catalog=\(s.catalogVersion) downloads=\(d)"
            }
            link.onPush = { s in print("push " + line(s)); fflush(stdout) }
            link.onLost = { [link] in       // as the menu does: subscribe again
                DispatchQueue.global().async {
                    print("lost; " + (link.subscribe().map { "subscribed again " + line($0) } ?? "no answer")); fflush(stdout)
                }
            }
            guard let first = link.subscribe() else { return "no answer from the helper" }
            print("subscribed " + line(first)); fflush(stdout)
            while Date() < until { RunLoop.current.run(until: min(until, Date().addingTimeInterval(0.2))) }
            return "done"
        case "--chat":
            guard let text = arg else { return "--chat needs a message" }
            guard let e = link.snapshot()?.endpoint, let url = URL(string: e) else { return "no model loaded" }
            let instance = link.snapshot()?.modelID?.split(separator: ":").first.map(String.init)
            let modes = link.catalog()?.first { $0.id == instance }?.thinking ?? []
            let mode = more.first.map { name in modes.first { $0.name.lowercased() == name.lowercased() } }
            if case .some(.none) = mode { return "modes: " + modes.map(\.name).joined(separator: ", ") }
            let set = (mode ?? nil)?.set ?? [:]
            let done = DispatchSemaphore(value: 0)
            Task.detached {
                var turn = ChatTurn(user: text)
                do { for try await e in ChatClient(endpoint: url).reply(to: ChatTurn.messages([turn]), template: set) { turn.add(e) } } catch {
                    turn.end(.failed(error.localizedDescription))
                }
                print("thinking: \(turn.reasoning.count) characters, \(turn.thinkingTokens) tokens, \(String(format: "%.1f", turn.wait())) s\nanswer: \(turn.answer)\nstate: \(turn.state)")
                done.signal()
            }
            done.wait()
            return "done"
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

        Window("MetalChicken Settings", id: SettingsWindow.id) {
            SettingsWindow(model: model)
        }
        .windowResizability(.contentSize)

        Window("Chat", id: ChatWindow.id) {
            ChatWindow(model: model, chat: chat)
        }
        .defaultSize(width: 560, height: 640)
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)
    }
}
