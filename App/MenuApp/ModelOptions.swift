import MetalChicken
import SwiftUI

/// The button beside the served model's name: opens the options its recipe
/// declares (`ModelOption`); grey without a model or for one with none.
struct ModelOptionsButton: View {
    let model: String?          // copy id served or loading
    let options: [ModelOption]
    /// The choices in effect (without those at their defaults).
    let chosen: [String: ModelOption.Value]
    let apply: ([String: ModelOption.Value]) -> Void
    @State private var open = false

    var body: some View {
        Button { open.toggle() } label: { Image(systemName: "gearshape") }
            .buttonStyle(.borderless)
            .disabled(model == nil || options.isEmpty)
            .help(model == nil ? "No model loaded" : options.isEmpty ? "This model has no options" : "Model options")
            .accessibilityLabel("Model options")
            .popover(isPresented: $open, arrowEdge: .bottom) {
                ModelOptionsForm(options: options, chosen: chosen) { apply($0); open = false }
            }
            .onChange(of: model) { open = false }
    }
}

/// One control per option, from its kind alone.
struct ModelOptionsForm: View {
    let options: [ModelOption]
    let chosen: [String: ModelOption.Value]
    let apply: ([String: ModelOption.Value]) -> Void
    @State private var draft: [String: ModelOption.Value]

    init(options: [ModelOption], chosen: [String: ModelOption.Value], apply: @escaping ([String: ModelOption.Value]) -> Void) {
        self.options = options
        self.chosen = chosen
        self.apply = apply
        _draft = State(initialValue: Self.values(options, chosen))
    }

    /// Every option's value: the choice if there is a valid one, else the default.
    static func values(_ options: [ModelOption], _ chosen: [String: ModelOption.Value]) -> [String: ModelOption.Value] {
        Dictionary(uniqueKeysWithValues: options.map { o in
            (o.id, chosen[o.id].flatMap { o.accepts($0) ? $0 : nil } ?? o.defaultValue)
        })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(options) { o in
                VStack(alignment: .leading, spacing: 4) {
                    control(o)
                    if let d = o.description {
                        Text(d).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            Divider()
            Text("Applying reloads the model and ends running requests.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Defaults") { draft = Self.values(options, [:]) }
                    .disabled(draft == Self.values(options, [:]))
                Spacer()
                Button("Apply") { apply(draft) }
                    .keyboardShortcut(.defaultAction)
                    .disabled(draft == Self.values(options, chosen))
            }
        }
        .padding(14)
        .frame(width: 280)
    }

    private func binding(_ o: ModelOption) -> Binding<ModelOption.Value> {
        Binding(get: { draft[o.id] ?? o.defaultValue }, set: { draft[o.id] = $0 })
    }

    @ViewBuilder private func control(_ o: ModelOption) -> some View {
        let value = binding(o)
        switch o.kind {
        case .bool:
            Toggle(o.title, isOn: Binding(get: { value.wrappedValue == .bool(true) }, set: { value.wrappedValue = .bool($0) }))
        case .int(let lo, let hi) where hi - lo < 8:
            HStack {
                Text(o.title)
                Spacer()
                Picker(o.title, selection: value) {
                    ForEach(lo...hi, id: \.self) { Text("\($0)").tag(ModelOption.Value.int($0)) }
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
            }
        case .int(let lo, let hi):
            let number = Binding(get: { if case .int(let i) = value.wrappedValue { i } else { lo } },
                                 set: { value.wrappedValue = .int(min(hi, max(lo, $0))) })
            HStack {
                Text(o.title)
                Spacer()
                TextField(o.title, value: number, format: .number.grouping(.never)).labelsHidden().frame(width: 70)
                    .multilineTextAlignment(.trailing)
                Stepper(o.title, value: number, in: lo...hi).labelsHidden()
            }
        case .choice(let values):
            Picker(o.title, selection: value) {
                ForEach(values, id: \.self) { Text($0).tag(ModelOption.Value.text($0)) }
            }
        }
    }
}
