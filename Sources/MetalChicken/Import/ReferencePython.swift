import Foundation

/// The Python `metalchicken import` checks its drafts with: transformers' own
/// model code is the reference, and that is Python. It is ours alone (in
/// ~/Library/Application Support/MetalChicken/Python, $METALCHICKEN_PYTHON):
/// uv, a fixed release checked by its SHA-256, installs a Python and the
/// packages of Reference/requirements.lock, each checked by hash. Nothing
/// else on the Mac is used or changed; deleting the folder undoes it.
struct ReferencePython {
    static let uvVersion = "0.14.0"
    static let uvSHA256 = "9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1"
    static let pythonVersion = "3.14"

    let directory: URL
    let log: (String) -> Void

    init(directory: URL = userDirectory(env: "METALCHICKEN_PYTHON", folder: "Python"), log: @escaping (String) -> Void) {
        self.directory = directory
        self.log = log
    }

    static var resources: URL { Bundle.module.resourceURL!.appendingPathComponent("Reference", isDirectory: true) }

    /// transformers has no class for the model.
    struct Unsupported: Error { let why: String }

    /// Writes the probe of `config` (a folder with config.json) to `out`:
    /// with the locked transformers, else, where that does not know the
    /// model, the newest release.
    func probe(config: URL, out: URL, repo: String?, revision: String?) throws {
        func run(_ python: URL) throws {
            var args = ["-I", Self.resources.appendingPathComponent("import_probe.py").path, config.path, out.path]
            if let repo, let revision { args += ["--repo", repo, "--revision", revision] }
            let (status, tail) = try Self.run(python, args, environment: environment, log: log)
            if status == 3 { throw Unsupported(why: tail.last { $0.hasPrefix("unsupported: ") }.map { String($0.dropFirst(13)) } ?? "unsupported") }
            guard status == 0 else { throw ImportError("the transformers probe failed:\n" + tail.suffix(12).joined(separator: "\n")) }
        }
        do { try run(install()) } catch let e as Unsupported {
            guard let v = try newest() else { throw e }
            log("\(e.why); trying the newest release, transformers \(v)")
            try run(install(transformers: v))
        }
    }

    /// Only what the tools need: nothing of the user's environment.
    var environment: [String: String] {
        ["HOME": NSHomeDirectory(), "PATH": "/usr/bin:/bin", "TMPDIR": NSTemporaryDirectory(), "LANG": "en_US.UTF-8",
         "UV_NO_CONFIG": "1", "UV_PYTHON_PREFERENCE": "only-managed", "UV_PYTHON_INSTALL_BIN": "0",
         "UV_PYTHON_INSTALL_DIR": directory.appendingPathComponent("python").path,
         "UV_CACHE_DIR": directory.appendingPathComponent("cache").path,
         "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1", "HF_HOME": directory.appendingPathComponent("huggingface").path]
    }

    /// The Python with the locked packages (and transformers `version`
    /// instead of the locked one), installed if it is not there yet.
    func install(transformers version: String? = nil) throws -> URL {
        let fm = FileManager.default
        let lockFile = Self.resources.appendingPathComponent("requirements.lock")
        let stamp = try "\(Self.uvVersion) \(Self.pythonVersion) \(FileHash.sha256(lockFile)) \(version ?? "")"
        let env = directory.appendingPathComponent(version == nil ? "env" : "env-newest")
        let python = env.appendingPathComponent("bin/python"), stampFile = env.appendingPathComponent("metalchicken.txt")
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        // One installation at a time.
        let fd = open(directory.appendingPathComponent("lock").path, O_CREAT | O_RDWR | O_CLOEXEC, 0o600)
        guard fd >= 0, flock(fd, LOCK_EX) == 0 else { throw ImportError("cannot lock \(directory.path)") }
        defer { close(fd) }
        if (try? String(contentsOf: stampFile, encoding: .utf8)) == stamp, fm.isExecutableFile(atPath: python.path) { return python }
        log("setting up the reference Python in \(directory.path) (once; about 1 GB on disk)")
        let uv = try installUV()
        func step(_ what: String, _ args: [String]) throws {
            log("  \(what)")
            let (status, tail) = try Self.run(uv, args, environment: environment, log: { _ in })
            guard status == 0 else { throw ImportError("\(what) failed:\n" + tail.suffix(8).joined(separator: "\n")) }
        }
        try step("Python \(Self.pythonVersion)", ["venv", "--clear", "--python", Self.pythonVersion, env.path])
        try step("PyTorch and transformers", ["pip", "install", "--python", python.path, "--only-binary", ":all:", "--require-hashes", "-r", lockFile.path])
        if let version {
            try step("transformers \(version)", ["pip", "install", "--python", python.path, "--only-binary", ":all:", "transformers==\(version)"])
        }
        try stamp.write(to: stampFile, atomically: true, encoding: .utf8)
        return python
    }

    private func installUV() throws -> URL {
        let fm = FileManager.default
        let folder = directory.appendingPathComponent("uv-\(Self.uvVersion)"), uv = folder.appendingPathComponent("uv")
        if fm.isExecutableFile(atPath: uv.path) { return uv }
        log("  uv \(Self.uvVersion)")
        let url = URL(string: "https://github.com/astral-sh/uv/releases/download/\(Self.uvVersion)/uv-aarch64-apple-darwin.tar.gz")!
        let (data, _) = try HubClient(token: nil).get(url, what: "uv \(Self.uvVersion)", repo: "uv")
        let work = directory.appendingPathComponent("uv-\(UUID().uuidString)")
        try fm.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: work) }
        let archive = work.appendingPathComponent("uv.tar.gz")
        try data.write(to: archive)
        guard try FileHash.sha256(archive) == Self.uvSHA256 else { throw ImportError("uv \(Self.uvVersion): the download has the wrong SHA-256") }
        let (status, tail) = try Self.run(URL(fileURLWithPath: "/usr/bin/tar"),
                                          ["-xzf", archive.path, "-C", work.path, "--strip-components", "1"], environment: environment, log: { _ in })
        guard status == 0 else { throw ImportError("unpacking uv failed: " + tail.joined(separator: "\n")) }
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        try fm.moveItem(at: work.appendingPathComponent("uv"), to: uv)
        return uv
    }

    /// The newest transformers release, if it is not the locked one.
    func newest() throws -> String? {
        let (data, _) = try HubClient(token: nil).get(URL(string: "https://pypi.org/pypi/transformers/json")!, what: "transformers' releases", repo: "transformers")
        guard let o = try JSONSerialization.jsonObject(with: data) as? [String: Any], let v = (o["info"] as? [String: Any])?["version"] as? String,
              v.wholeMatch(of: #/[0-9A-Za-z.]+/#) != nil else { return nil }
        let lock = try String(contentsOf: Self.resources.appendingPathComponent("requirements.lock"), encoding: .utf8)
        return lock.contains("transformers==\(v) ") ? nil : v
    }

    /// Runs a program; its output lines go to `log` as they come. Returns
    /// its status and last lines.
    static func run(_ program: URL, _ args: [String], environment: [String: String], log: (String) -> Void) throws -> (Int32, [String]) {
        let p = Process(), pipe = Pipe()
        p.executableURL = program
        p.arguments = args
        p.environment = environment
        p.currentDirectoryURL = URL(fileURLWithPath: NSTemporaryDirectory())
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = pipe
        p.standardError = pipe
        try p.run()
        var rest = Data(), tail: [String] = []
        func line(_ d: Data) {
            let s = String(decoding: d, as: UTF8.self)
            log(s)
            tail.append(s)
            if tail.count > 40 { tail.removeFirst() }
        }
        while case let d = pipe.fileHandleForReading.availableData, !d.isEmpty {
            rest += d
            while let i = rest.firstIndex(of: 10) {
                line(rest[..<i])
                rest = Data(rest[(i + 1)...])
            }
        }
        if !rest.isEmpty { line(rest) }
        p.waitUntilExit()
        return (p.terminationStatus, tail)
    }
}
