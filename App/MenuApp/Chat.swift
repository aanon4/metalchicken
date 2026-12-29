import AppKit
import MetalChicken
import SwiftUI

/// The chat in the chat window: kept until New Chat or quitting, not saved.
@MainActor
final class Chat: ObservableObject {
    @Published private(set) var turns: [ChatTurn] = []
    @Published var input = ""
    private var task: Task<Void, Never>?
    /// Text received and not shown yet: shown at most every 50 ms.
    private var pending: [ChatClient.Event] = []

    /// The thinking mode picked per instance (by name).
    @Published private var modes = UserDefaults.standard.dictionary(forKey: "thinking") as? [String: String] ?? [:]

    /// The mode in use for a model: the one picked, else its default.
    func mode(of e: ModelCatalog.Entry) -> ThinkingMode? {
        e.thinking.first { $0.name == modes[e.id] } ?? e.thinking.first { $0.set.isEmpty }
    }

    func pick(_ m: ThinkingMode, for e: ModelCatalog.Entry) {
        modes[e.id] = m.set.isEmpty ? nil : m.name
        UserDefaults.standard.set(modes, forKey: "thinking")
    }

    var running: Bool { turns.last?.state == .running }

    func send(to endpoint: URL, thinking: ThinkingMode?) {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !running else { return }
        input = ""
        turns.append(ChatTurn(user: text))
        let id = turns[turns.count - 1].id, messages = ChatTurn.messages(turns)
        task = Task {
            let show = Task {
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(50))
                    if !Task.isCancelled { flush(id) }
                }
            }
            defer { show.cancel() }
            do {
                for try await e in ChatClient(endpoint: endpoint).reply(to: messages, template: thinking?.set ?? [:])
                where !Task.isCancelled { pending.append(e) }
                if !Task.isCancelled { flush(id) }
            } catch {
                guard !Task.isCancelled else { return }
                flush(id)
                end(id, .failed(error.localizedDescription))
            }
        }
    }

    /// Ends the reply; what came so far stays.
    func stop() {
        guard running, let id = turns.last?.id else { return }
        task?.cancel()
        flush(id)
        end(id, .stopped)
    }

    func clear() {
        stop()
        turns = []
    }

    private func flush(_ id: UUID) {
        let events = pending
        pending = []
        guard !events.isEmpty, let i = turns.indices.last, turns[i].id == id, turns[i].state == .running else { return }
        var t = turns[i]
        events.forEach { t.add($0) }
        turns[i] = t
    }

    private func end(_ id: UUID, _ state: ChatTurn.State) {
        guard let i = turns.indices.last, turns[i].id == id, turns[i].state == .running else { return }
        turns[i].end(state)
    }
}

struct ChatWindow: View {
    static let id = "chat"
    @ObservedObject var model: Model
    @ObservedObject var chat: Chat
    @FocusState private var typing: Bool
    /// The view stays at the end of the reply.
    @State private var following = true

    /// Where to send messages: nil while no model is ready to answer.
    private var served: ModelCatalog.Entry? { model.served.flatMap { c in model.entries.first { $0.id == c.instance } } }

    private var endpoint: URL? {
        guard let s = model.snapshot, !s.pending else { return nil }
        return s.endpoint.flatMap { URL(string: $0) }
    }

    var body: some View {
        VStack(spacing: 0) {
            FollowingScroll(following: $following) {
                VStack(alignment: .leading, spacing: 18) {
                    ForEach(chat.turns) { t in
                        // Opening old thoughts must not jump to the end.
                        TurnView(turn: t) { if !chat.running { following = false } }
                    }
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .overlay { if chat.turns.isEmpty { empty } }
            Divider()
            HStack(alignment: .bottom, spacing: 8) {
                TextField("Message", text: $chat.input, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(1...8)
                    .focused($typing)
                    .onSubmit(send)
                    .padding(.horizontal, 10).padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.12)))
                if chat.running {
                    Button(action: chat.stop) { Image(systemName: "stop.circle.fill").font(.title2) }
                        .buttonStyle(.borderless).help("Stop (⌘.)").accessibilityLabel("Stop")
                        .keyboardShortcut(".", modifiers: .command)
                        .padding(.bottom, 4)
                } else {
                    Button(action: send) { Image(systemName: "arrow.up.circle.fill").font(.title2) }
                        .buttonStyle(.borderless).help("Send (Return)").accessibilityLabel("Send")
                        .disabled(endpoint == nil || chat.input.allSatisfy(\.isWhitespace))
                        .padding(.bottom, 4)
                }
            }
            .padding(12)
        }
        .frame(minWidth: 380, minHeight: 320)
        .navigationTitle("Chat")
        .navigationSubtitle(status)
        .toolbar {
            ToolbarItem {
                if let e = served, let mode = chat.mode(of: e) {
                    HStack(spacing: 6) {
                        Text("Thinking").font(.callout).foregroundStyle(.secondary)
                        Picker("Thinking", selection: Binding(get: { mode }, set: { chat.pick($0, for: e) })) {
                            ForEach(e.thinking, id: \.self) { Text($0.name).tag($0) }
                        }
                        .labelsHidden().controlSize(.small).fixedSize()
                    }
                    .help("How much \(e.id) thinks before it answers (from the next message)")
                }
            }
            .sharedBackgroundVisibility(.hidden)    // else the toolbar pads both into one large button
            ToolbarItem {
                Button { chat.clear(); typing = true } label: { Label("New Chat", systemImage: "square.and.pencil") }
                    .help("New chat").disabled(chat.turns.isEmpty)
                    .keyboardShortcut("n", modifiers: .command)
            }
        }
        .onAppear { typing = true }
        // Nobody reads it any more: do not keep the GPU busy.
        .onDisappear { chat.stop() }
    }

    private var status: String {
        guard let s = model.snapshot else { return "Helper not reachable" }
        if let name = s.status.model { return endpoint == nil ? "\(name): loading…" : name }
        return s.pending ? "Loading…" : "No model loaded"
    }

    private var empty: some View {
        VStack(spacing: 6) {
            Image(systemName: "bird").font(.largeTitle)
            Text(endpoint == nil ? "Load a model from the menu to chat" : "Ask \(model.snapshot?.status.model ?? "the model") something")
        }
        .foregroundStyle(.secondary)
    }

    private func send() {
        following = true
        if let endpoint { chat.send(to: endpoint, thinking: served.flatMap(chat.mode)) }
        typing = true
    }
}

/// A question and its reply: the thinking folded away, then the answer.
private struct TurnView: View {
    let turn: ChatTurn
    let onToggle: () -> Void
    @State private var showThinking = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(turn.user)
                .textSelection(.enabled)
                .padding(.horizontal, 12).padding(.vertical, 8)
                .background(RoundedRectangle(cornerRadius: 12).fill(Color.accentColor.opacity(0.18)))
                .padding(.leading, 48)
                .frame(maxWidth: .infinity, alignment: .trailing)
            if !turn.reasoning.isEmpty {
                // Not a DisclosureGroup: only its arrow takes clicks.
                Button { onToggle(); showThinking.toggle() } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "chevron.right").font(.caption.weight(.semibold))
                            .rotationEffect(.degrees(showThinking ? 90 : 0))
                        if waiting { clock("Thinking…") } else {
                            Text("Thought for \(Self.seconds(turn.wait()))\(tokens)").font(.callout).monospacedDigit()
                        }
                    }
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(showThinking ? "Hide the thinking" : "Show the thinking")
                .accessibilityValue(showThinking ? "expanded" : "collapsed")
                if showThinking {
                    Text(turn.reasoning.trimmingCharacters(in: .whitespacesAndNewlines))
                        .font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.leading, 16)
                }
            }
            if !turn.answer.isEmpty { MarkdownText(text: turn.answer) }
            switch turn.state {
            case .running: if waiting && turn.reasoning.isEmpty { clock("Waiting…") }
            case .done: if turn.answer.isEmpty { note("No answer") }
            case .full: note("The context is full: start a new chat, or raise the context in Settings")
            case .stopped: note("Stopped")
            case .failed(let why): Text(why).font(.caption).foregroundStyle(.red).textSelection(.enabled)
            }
        }
    }

    /// What it is doing and for how long, counting up.
    private func clock(_ what: String) -> some View {
        HStack(spacing: 6) {
            ProgressView().controlSize(.small)
            TimelineView(.periodic(from: turn.asked, by: 1)) { t in
                Text("\(what) \(Self.seconds(turn.wait(until: t.date)))\(tokens)").monospacedDigit()
            }
        }
        .font(.callout).foregroundStyle(.secondary)
    }

    /// " · 1,234 tokens" of thinking, once there are any.
    private var tokens: String {
        let n = turn.thinkingTokens
        return n == 0 ? "" : " · \(n.formatted()) token\(n == 1 ? "" : "s")"
    }

    static func seconds(_ t: TimeInterval) -> String {
        let s = Int(t.rounded())
        return s < 60 ? "\(s) s" : "\(s / 60) min \(s % 60) s"
    }

    private var waiting: Bool { turn.state == .running && turn.answer.isEmpty }
    private func note(_ s: String) -> some View { Text(s).font(.caption).foregroundStyle(.secondary) }
}

/// Simple Markdown: code blocks, headings, bullets and inline styles.
struct MarkdownText: View {
    let text: String

    enum Block: Equatable { case text(String), code(String) }

    /// Split at ``` lines; an open block (still being written) is code too.
    static func blocks(_ s: String) -> [Block] {
        var out: [Block] = [], lines: [Substring] = [], code = false
        func close() {
            let t = lines.joined(separator: "\n")
            if code { out.append(.code(t)) } else if !t.allSatisfy(\.isWhitespace) { out.append(.text(t.trimmingCharacters(in: .newlines))) }
            lines = []
        }
        for l in s.split(separator: "\n", omittingEmptySubsequences: false) {
            if l.drop(while: \.isWhitespace).hasPrefix("```") { close(); code.toggle() } else { lines.append(l) }
        }
        if !lines.isEmpty { close() }
        return out
    }

    static func styled(_ s: String) -> AttributedString {
        var out = AttributedString()
        for (i, line) in s.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            if i > 0 { out += AttributedString("\n") }
            let indent = line.prefix { $0 == " " }, rest = line.dropFirst(indent.count)
            let hashes = rest.prefix { $0 == "#" }.count
            let heading = (1...6).contains(hashes) && rest.dropFirst(hashes).first == " "
            let bullet = ["* ", "- ", "+ "].contains { rest.hasPrefix($0) }
            let body = heading ? String(rest.dropFirst(hashes + 1)) : bullet ? String(rest.dropFirst(2)) : String(rest)
            var a = (try? AttributedString(markdown: body, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
                ?? AttributedString(body)
            if heading { a.font = .headline }
            out += AttributedString(String(indent) + (bullet ? "•  " : "")) + a
        }
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(Self.blocks(text).enumerated()), id: \.offset) { _, b in
                switch b {
                case .text(let s): Text(Self.styled(s)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                case .code(let s):
                    ScrollView(.horizontal) {
                        Text(s).font(.system(.callout, design: .monospaced)).textSelection(.enabled).padding(10)
                    }
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.12)))
                }
            }
        }
    }
}
