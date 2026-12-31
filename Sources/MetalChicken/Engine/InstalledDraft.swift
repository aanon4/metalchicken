import Foundation

/// Which draft model runs beside a model.
public enum DraftChoice: Sendable, Equatable {
    case none
    /// The one its instance names, where it is on this Mac (`BlockDraft.installed`).
    case installed
    case folder(URL)
}

extension BlockDraft {
    /// Its folder beside those of the model's formats: <models>/<instance>/draft.
    public static let folder = "draft"

    /// The draft model on this Mac for the model in `directory`: beside it, and
    /// of the repo and revision its instance names (another may be trained for other weights).
    public static func installed(for directory: URL, instances: InstanceBook? = nil) -> URL? {
        guard let source = ModelSource.of(directory: directory), let book = instances ?? (try? InstanceBook.standard()),
              let draft = book.instance(repo: source.repo, revision: source.revision)?.draft else { return nil }
        let dir = directory.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent(folder, isDirectory: true)
        return draft.isSource(of: dir) ? dir : nil
    }
}

extension DraftSource {
    /// Whether `dir` holds this draft model.
    func isSource(of dir: URL) -> Bool {
        guard let s = ModelSource.of(directory: dir) else { return false }
        return s.repo.lowercased() == repo.lowercased() && s.revision == revision
    }
}

extension Model {
    /// The model with its draft model. One that is installed but cannot be read is left out (`log` says why): the
    /// model gives the same answers without.
    public static func load(directory: URL, draft: DraftChoice, context: MetalContext, loops: Int? = nil, options: [String: ModelOption.Value] = [:],
                            memory: SystemMemory = .current, instances: InstanceBook? = nil, log: (String) -> Void = { _ in }) throws -> Model {
        func model(_ d: URL?) throws -> Model {
            try Model(directory: directory, context: context, loops: loops, draft: d, options: options, memory: memory)
        }
        switch draft {
        case .none: return try model(nil)
        case .folder(let d): return try model(d)
        case .installed:
            guard let d = BlockDraft.installed(for: directory, instances: instances) else { return try model(nil) }
            do { return try model(d) } catch let e as MetalChickenError {
                if case .outOfMemory = e { throw e }
                log("draft model left out: \(e)")
            } catch { log("draft model left out: \(error)") }
            return try model(nil)
        }
    }

    /// `ModelWeights.lockGPUFiles` for the model and its draft model.
    @discardableResult
    public func lockWeights() -> ModelWeights.LockResult {
        var r = weights.lockGPUFiles()
        if let d = blockDraft?.weights, r.shortage == nil {
            let x = d.lockGPUFiles()
            (r.locked, r.refused, r.shortage) = (r.locked + x.locked, r.refused + x.refused, x.shortage)
        }
        return r
    }

    public func unlockWeights() {
        weights.unlockGPUFiles()
        blockDraft?.weights.unlockGPUFiles()
    }
}
