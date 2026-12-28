import CryptoKit
import Foundation

/// One file of a Hugging Face repo at a revision.
public struct HubFile: Sendable, Equatable {
    public let path: String
    public let size: Int64
    /// The git object id (SHA-1 of the blob) for files stored in git.
    public let gitOID: String?
    /// SHA-256 for files stored in LFS (weights).
    public let sha256: String?

    public init(path: String, size: Int64, gitOID: String?, sha256: String?) {
        self.path = path; self.size = size; self.gitOID = gitOID; self.sha256 = sha256
    }
}

/// Where model files come from: the Hugging Face hub (`HubClient`), or a
/// stand-in in tests.
public protocol HubSource: Sendable {
    /// Every file of `repo` at `revision`.
    func files(repo: String, revision: String) throws -> [HubFile]
    /// Appends `file`'s bytes from `offset` to `to` (resuming a partial
    /// download), reporting bytes written so far; stops with
    /// `HubError.cancelled` when `cancelled()` turns true.
    func download(repo: String, revision: String, file: HubFile, to: URL, from offset: Int64,
                  progress: @escaping @Sendable (Int64) -> Void, cancelled: @escaping @Sendable () -> Bool) throws
}

public enum HubError: Error, CustomStringConvertible, Equatable {
    case http(Int, String)
    case gated(String)
    case network(String)
    case badListing(String)
    case cancelled

    public var description: String {
        switch self {
        case .http(let code, let what): "Hugging Face answered \(code) for \(what)"
        case .gated(let repo): "\(repo) is gated: accept its licence on https://huggingface.co/\(repo) and log in with `hf auth login` (its token is used)"
        case .network(let why): "download failed: \(why)"
        case .badListing(let why): "unexpected file listing: \(why)"
        case .cancelled: "cancelled"
        }
    }
}

/// The Hugging Face hub over HTTPS. The token (the hf client's, for gated
/// repos) is sent to the hub's own host only: a redirect elsewhere (its
/// file CDN, whose links are signed) goes without it.
public final class HubClient: HubSource, @unchecked Sendable {
    public let endpoint: URL
    let token: String?
    static let userAgent = "metalchicken/1"

    public init(endpoint: URL = URL(string: "https://huggingface.co")!, token: String? = HubClient.savedToken()) {
        self.endpoint = endpoint
        self.token = token
    }

    /// The hf client's token: $HF_TOKEN, else $HF_TOKEN_PATH, else
    /// $HF_HOME/token, else ~/.cache/huggingface/token (as huggingface_hub
    /// resolves it).
    public static func savedToken() -> String? {
        let env = ProcessInfo.processInfo.environment
        if let t = env["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty { return t }
        let path: URL
        if let p = env["HF_TOKEN_PATH"], !p.isEmpty { path = URL(fileURLWithPath: p) }
        else if let h = env["HF_HOME"], !h.isEmpty { path = URL(fileURLWithPath: h).appendingPathComponent("token") }
        else { path = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/token") }
        let t = (try? String(contentsOf: path, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        return t?.isEmpty == false ? t : nil
    }

    static func encoded(_ path: String) -> String {
        path.split(separator: "/", omittingEmptySubsequences: false).map {
            $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed.subtracting(CharacterSet(charactersIn: "/?#"))) ?? String($0)
        }.joined(separator: "/")
    }

    func request(_ url: URL, range: Int64? = nil) -> URLRequest {
        var r = URLRequest(url: url)
        r.setValue(Self.userAgent, forHTTPHeaderField: "User-Agent")
        if let token, url.host == endpoint.host { r.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        if let range, range > 0 { r.setValue("bytes=\(range)-", forHTTPHeaderField: "Range") }
        return r
    }

    /// Strips the token from redirects that leave the hub's host, and
    /// streams bodies to a handler.
    final class Delegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        let hubHost: String?
        var onResponse: ((HTTPURLResponse) -> Bool)?
        var onData: ((Data) -> Bool)?
        var finished = DispatchSemaphore(value: 0)
        var error: Error?
        var status = 0
        init(hubHost: String?) { self.hubHost = hubHost }

        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            var r = request
            if request.url?.host != hubHost { r.setValue(nil, forHTTPHeaderField: "Authorization") }
            completionHandler(r)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            let h = response as? HTTPURLResponse
            status = h?.statusCode ?? 0
            completionHandler(h.map { onResponse?($0) ?? true } ?? false ? .allow : .cancel)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            if onData?(data) == false { dataTask.cancel() }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if let error, self.error == nil { self.error = error }
            finished.signal()
        }
    }

    /// Runs `request`, handing the body to `onData` (false: stop).
    func run(_ request: URLRequest, onResponse: @escaping (HTTPURLResponse) -> Bool, onData: @escaping (Data) -> Bool) throws -> Int {
        let d = Delegate(hubHost: endpoint.host)
        d.onResponse = onResponse
        d.onData = onData
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 60
        let session = URLSession(configuration: config, delegate: d, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        session.dataTask(with: request).resume()
        d.finished.wait()
        if let e = d.error as? URLError, e.code == .cancelled { return d.status }
        if let e = d.error { throw HubError.network(e.localizedDescription) }
        return d.status
    }

    /// The commit `revision` (a branch, tag or commit) names.
    func commit(repo: String, revision: String) throws -> String {
        let (data, _) = try get(URL(string: "\(endpoint.absoluteString)/api/models/\(repo)/revision/\(Self.encoded(revision))")!,
                                what: "\(repo)@\(revision)", repo: repo)
        guard let o = try JSONSerialization.jsonObject(with: data) as? [String: Any], let sha = o["sha"] as? String,
              sha.count == 40, sha.allSatisfy(\.isHexDigit) else { throw HubError.badListing("no commit for \(repo)@\(revision)") }
        return sha
    }

    /// `count` bytes of a file from `offset` (fewer at its end).
    func bytes(repo: String, revision: String, path: String, offset: Int, count: Int) throws -> Data {
        var r = request(URL(string: "\(endpoint.absoluteString)/\(repo)/resolve/\(revision)/\(Self.encoded(path))")!)
        r.setValue("bytes=\(offset)-\(offset + count - 1)", forHTTPHeaderField: "Range")
        var body = Data(), ranged = false
        let status = try run(r, onResponse: { ranged = $0.statusCode == 206; return ranged },
                             onData: { body.append($0); return body.count <= count })
        if status == 401 || status == 403 { throw HubError.gated(repo) }
        guard ranged, body.count <= count else { throw HubError.http(status, "part of \(path)") }
        return body
    }

    func get(_ url: URL, what: String, repo: String) throws -> (Data, HTTPURLResponse?) {
        var body = Data(), resp: HTTPURLResponse?
        let status = try run(request(url), onResponse: { resp = $0; return true }, onData: { body.append($0); return true })
        if status == 401 || status == 403 { throw HubError.gated(repo) }
        guard status == 200 else { throw HubError.http(status, what) }
        return (body, resp)
    }

    public func files(repo: String, revision: String) throws -> [HubFile] {
        var out: [HubFile] = []
        var next: URL? = URL(string: "\(endpoint.absoluteString)/api/models/\(repo)/tree/\(revision)?recursive=true")
        while let url = next {
            let (data, resp) = try get(url, what: "the file list of \(repo)@\(revision)", repo: repo)
            guard let items = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
                throw HubError.badListing("not a list")
            }
            for i in items where i["type"] as? String == "file" {
                guard let path = i["path"] as? String, let size = (i["size"] as? NSNumber)?.int64Value else {
                    throw HubError.badListing("an entry without path or size")
                }
                let lfs = i["lfs"] as? [String: Any]
                out.append(HubFile(path: path, size: size, gitOID: i["oid"] as? String, sha256: lfs?["oid"] as? String))
            }
            // Paged listings: Link: <url>; rel="next".
            next = (resp?.value(forHTTPHeaderField: "Link")).flatMap { link in
                link.components(separatedBy: ",").first { $0.contains("rel=\"next\"") }.flatMap { part in
                    part.split(separator: ";").first.map { URL(string: $0.trimmingCharacters(in: CharacterSet(charactersIn: " <>"))) } ?? nil
                }
            }
        }
        return out
    }

    public func download(repo: String, revision: String, file: HubFile, to: URL, from offset: Int64,
                         progress: @escaping @Sendable (Int64) -> Void, cancelled: @escaping @Sendable () -> Bool) throws {
        let url = URL(string: "\(endpoint.absoluteString)/\(repo)/resolve/\(revision)/\(Self.encoded(file.path))")!
        if !FileManager.default.fileExists(atPath: to.path) { FileManager.default.createFile(atPath: to.path, contents: nil) }
        let fh = try FileHandle(forWritingTo: to)
        defer { try? fh.close() }
        var written = offset
        var failure: Error?
        let status = try run(request(url, range: offset), onResponse: { r in
            do {
                switch r.statusCode {
                case 206: try fh.seek(toOffset: UInt64(offset))
                case 200: try fh.truncate(atOffset: 0); written = 0          // no range support: from the start
                default: return false
                }
                return true
            } catch { failure = error; return false }
        }, onData: { data in
            if cancelled() { return false }
            do { try fh.write(contentsOf: data) } catch { failure = error; return false }
            written += Int64(data.count)
            progress(written)
            return true
        })
        if let failure { throw failure }
        if cancelled() { throw HubError.cancelled }
        if status == 401 || status == 403 { throw HubError.gated(repo) }
        guard status == 200 || status == 206 else { throw HubError.http(status, file.path) }
    }
}

enum FileHash {
    /// Hex SHA-256 of a file (read in 16 MB pieces).
    static func sha256(_ url: URL) throws -> String {
        var h = SHA256()
        try read(url) { h.update(data: $0) }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Git's blob id: SHA-1 of "blob <size>\0" + the bytes.
    static func gitOID(_ url: URL) throws -> String {
        let size = (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
        var h = Insecure.SHA1()
        h.update(data: Data("blob \(size)\0".utf8))
        try read(url) { h.update(data: $0) }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func read(_ url: URL, _ body: (Data) -> Void) throws {
        let fh = try FileHandle(forReadingFrom: url)
        defer { try? fh.close() }
        while let d = try fh.read(upToCount: 16 << 20), !d.isEmpty { body(d) }
    }

    /// Whether `url` is `file` (by SHA-256 for LFS files, else git's id).
    static func matches(_ url: URL, _ file: HubFile) throws -> Bool {
        if let s = file.sha256 { return try sha256(url) == s.lowercased() }
        if let g = file.gitOID { return try gitOID(url) == g.lowercased() }
        return false
    }
}
