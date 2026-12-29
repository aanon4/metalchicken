import Foundation

/// Step times measured when a model was loaded before, a small file per key
/// (`StepRunner.stepTimesKey`: the model and all that changes how fast its
/// steps run), so that a later load need not measure them again.
struct RememberedStepTimes {
    let url: URL
    init(directory: URL, key: String) { url = directory.appendingPathComponent(key + ".json") }

    /// nil: none, or not `count` sensible times.
    func load(count: Int) -> [Double]? {
        guard let d = try? Data(contentsOf: url), let t = try? JSONDecoder().decode([Double].self, from: d),
              t.count == count, t.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
        return t
    }
    /// Not being able to only means measuring again.
    func save(_ t: [Double]) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? JSONEncoder().encode(t).write(to: url, options: .atomic)
    }
    func forget() { try? FileManager.default.removeItem(at: url) }
}

extension Scheduler.Config {
    /// ~/Library/Caches/MetalChicken/step-times.
    public static var defaultStepTimesDirectory: URL? {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("MetalChicken/step-times", isDirectory: true)
    }
}
