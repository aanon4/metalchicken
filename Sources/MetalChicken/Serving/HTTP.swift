import Foundation

/// A parsed HTTP/1.1 request (just what the completion server needs).
public struct HTTPRequest: Sendable, Equatable {
    public var method: String
    /// The target without its query string.
    public var path: String
    /// Header names lowercased.
    public var headers: [String: String]
    public var body: Data
}

/// Incremental HTTP/1.1 request parser: feed bytes as they arrive.
/// Bodies need Content-Length (chunked request bodies are refused).
public struct HTTPRequestParser: Sendable {
    public enum Result: Sendable, Equatable {
        case needMore
        case request(HTTPRequest)
        /// Respond with this status and close.
        case error(status: Int, message: String)
    }

    public static let maxHeaderBytes = 64 * 1024
    public let maxBodyBytes: Int
    private var buffer = Data()
    private var head: (method: String, path: String, headers: [String: String], bodyLength: Int)?

    public init(maxBodyBytes: Int = 16 << 20) { self.maxBodyBytes = maxBodyBytes }

    /// True once the request head is parsed and announced a 100-continue.
    public var expectsContinue: Bool { head?.headers["expect"]?.lowercased() == "100-continue" }

    public mutating func feed(_ data: Data) -> Result {
        buffer.append(data)
        if head == nil {
            guard let end = buffer.range(of: Data("\r\n\r\n".utf8)) else {
                return buffer.count > Self.maxHeaderBytes ? .error(status: 431, message: "request header too large") : .needMore
            }
            guard end.lowerBound <= Self.maxHeaderBytes else { return .error(status: 431, message: "request header too large") }
            guard let text = String(data: buffer[buffer.startIndex..<end.lowerBound], encoding: .utf8) else {
                return .error(status: 400, message: "request header is not UTF-8")
            }
            var lines = text.components(separatedBy: "\r\n")
            let parts = lines.removeFirst().split(separator: " ", omittingEmptySubsequences: false)
            guard parts.count == 3, parts[2].hasPrefix("HTTP/1.") else { return .error(status: 400, message: "bad request line") }
            var headers: [String: String] = [:]
            for line in lines {
                guard let colon = line.firstIndex(of: ":") else { return .error(status: 400, message: "bad header line") }
                let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[name] = headers[name].map { "\($0), \(value)" } ?? value
            }
            if headers["transfer-encoding"] != nil {
                return .error(status: 411, message: "chunked request bodies are not supported; send Content-Length")
            }
            var length = 0
            if let v = headers["content-length"] {
                guard let n = Int(v), n >= 0 else { return .error(status: 400, message: "bad Content-Length") }
                length = n
            }
            guard length <= maxBodyBytes else { return .error(status: 413, message: "request body too large") }
            let target = String(parts[1])
            let path = String(target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false).first ?? "")
            head = (String(parts[0]), path, headers, length)
            buffer.removeSubrange(buffer.startIndex..<end.upperBound)
        }
        guard let head, buffer.count >= head.bodyLength else { return .needMore }
        let body = Data(buffer.prefix(head.bodyLength))
        return .request(HTTPRequest(method: head.method, path: head.path, headers: head.headers, body: body))
    }
}

enum HTTPResponse {
    static func reason(_ status: Int) -> String {
        switch status {
        case 100: "Continue"
        case 200: "OK"
        case 400: "Bad Request"
        case 404: "Not Found"
        case 405: "Method Not Allowed"
        case 411: "Length Required"
        case 413: "Content Too Large"
        case 431: "Request Header Fields Too Large"
        case 500: "Internal Server Error"
        case 503: "Service Unavailable"
        default: "Status"
        }
    }

    /// A complete response; the connection closes after it.
    static func full(_ status: Int, contentType: String = "application/json", body: Data,
                     extraHeaders: [String] = []) -> Data {
        var head = "HTTP/1.1 \(status) \(reason(status))\r\nContent-Type: \(contentType)\r\n"
            + "Content-Length: \(body.count)\r\nConnection: close\r\n"
        for h in extraHeaders { head += h + "\r\n" }
        var d = Data((head + "\r\n").utf8)
        d.append(body)
        return d
    }

    /// The head of a server-sent-events stream; the body ends when the connection closes.
    static func eventStreamHead() -> Data {
        Data(("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
              + "Connection: close\r\n\r\n").utf8)
    }

    static func event(_ json: Data) -> Data {
        var d = Data("data: ".utf8)
        d.append(json)
        d.append(Data("\n\n".utf8))
        return d
    }

    /// OpenAI-style error body.
    static func error(_ status: Int, _ message: String) -> Data {
        let type = status >= 500 ? "server_error" : "invalid_request_error"
        let body = (try? JSONSerialization.data(withJSONObject: ["error": ["message": message, "type": type]],
                                                options: [.sortedKeys])) ?? Data()
        return full(status, body: body)
    }
}
