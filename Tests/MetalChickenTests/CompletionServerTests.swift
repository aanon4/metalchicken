import Foundation
import Testing
@testable import MetalChicken

/// The HTTP front end: requests over real connections get the scheduler's
/// (= solo) tokens, as one body or streamed events; bad requests are
/// refused; a client that disconnects cancels its request.
@Suite struct CompletionServerTests {
    /// One token per byte (the synthetic models have 256 ids and no
    /// tokenizer); larger ids decode as "<id>".
    final class ByteTokenizer: Tokenizer {
        var bosTokenID: Int? { nil }
        var eosTokenID: Int? { nil }
        var vocabSize: Int { 256 }
        func encode(_ text: String, addBOS: Bool) throws -> [Int] { text.utf8.map(Int.init) }
        func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String {
            var bytes: [UInt8] = []
            for id in ids { bytes += id < 256 ? [UInt8(id)] : Array("<\(id)>".utf8) }
            return String(decoding: bytes, as: UTF8.self)
        }
        func isSpecial(_ id: Int) -> Bool { false }
    }

    /// A server on a free local port, stepping on its own thread.
    final class Running: @unchecked Sendable {
        let server: CompletionServer
        let finished = DispatchSemaphore(value: 0)
        init(_ model: MetalChicken.Model, context: Int, chunk: Int, sessions: Int) throws {
            server = try CompletionServer(
                model: model, tokenizer: ByteTokenizer(),
                config: .init(port: 0, modelName: "test-model",
                              scheduler: .init(maxContext: context, chunkTokens: chunk, stepTokens: chunk + 4,
                                               maxSessions: sessions)))
            try server.start()
            Thread { [self] in
                do { try server.run() } catch { Issue.record("server run failed: \(error)") }
                finished.signal()
            }.start()
        }
        var base: String { "http://127.0.0.1:\(server.port)" }
        func stop() {
            server.stop()
            finished.wait()
        }
    }

    static func post(_ base: String, _ body: [String: Any]) async throws -> (Int, Data) {
        var r = URLRequest(url: URL(string: base + "/v1/completions")!)
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: r)
        return ((response as! HTTPURLResponse).statusCode, data)
    }

    static func object(_ d: Data) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] ?? [:]
    }

    static func choice(_ o: [String: Any]) -> [String: Any] {
        (o["choices"] as? [[String: Any]])?.first ?? [:]
    }

    @Test func parserHandlesFragmentsAndLimits() {
        var p = HTTPRequestParser()
        let raw = "POST /v1/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\nhello"
        let bytes = Array(raw.utf8)
        var result = HTTPRequestParser.Result.needMore
        for (i, b) in bytes.enumerated() {
            result = p.feed(Data([b]))
            if i < bytes.count - 1 { #expect(result == .needMore, "byte \(i)") }
            if i == bytes.count - 6 { #expect(p.expectsContinue) }
        }
        #expect(result == .request(HTTPRequest(method: "POST", path: "/v1/completions",
                                               headers: ["host": "a", "content-length": "5", "expect": "100-continue"],
                                               body: Data("hello".utf8))))
        func status(_ s: String, maxBody: Int = 1 << 20) -> Int? {
            var p = HTTPRequestParser(maxBodyBytes: maxBody)
            if case .error(let status, _) = p.feed(Data(s.utf8)) { return status }
            return nil
        }
        #expect(status("GET / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n") == 411)
        #expect(status("GET /\r\n\r\n") == 400)
        #expect(status("GET / HTTP/1.1\r\nno colon\r\n\r\n") == 400)
        #expect(status("POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\n", maxBody: 10) == 413)
        #expect(status("GET / HTTP/1.1\r\nX: " + String(repeating: "a", count: HTTPRequestParser.maxHeaderBytes)) == 431)
    }

    /// Concurrent requests, more than sessions, text and token-id prompts,
    /// streamed and whole: each gets its solo tokens' text.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func completionsMatchSolo(_ m: ReferenceHarnessTests.Model) async throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let running = try Running(model, context: SchedulerTests.context, chunk: SchedulerTests.chunk, sessions: 3)
        defer { running.stop() }
        let tok = ByteTokenizer()
        struct Case { let prompt: Any; let ids: [Int]; let maxNew: Int; let stream: Bool }
        let text = "Once upon a time, a chicken"
        let cases = [
            Case(prompt: text, ids: try tok.encode(text, addBOS: true), maxNew: 7, stream: false),
            Case(prompt: text, ids: try tok.encode(text, addBOS: true), maxNew: 7, stream: true),
            Case(prompt: SchedulerTests.prompt(ids, 1, 45), ids: SchedulerTests.prompt(ids, 1, 45), maxNew: 9, stream: true),
            Case(prompt: SchedulerTests.prompt(ids, 2, 12), ids: SchedulerTests.prompt(ids, 2, 12), maxNew: 5, stream: false),
            Case(prompt: SchedulerTests.prompt(ids, 3, 3), ids: SchedulerTests.prompt(ids, 3, 3), maxNew: 8, stream: true),
        ]
        let base = running.base
        let results = try await withThrowingTaskGroup(of: (Int, Int, Data).self) { group in
            for (i, c) in cases.enumerated() {
                let body: [String: Any] = ["prompt": c.prompt, "max_tokens": c.maxNew, "stream": c.stream]
                group.addTask { let (s, d) = try await Self.post(base, body); return (i, s, d) }
            }
            var out: [Int: (Int, Data)] = [:]
            for try await (i, s, d) in group { out[i] = (s, d) }
            return out
        }
        let stops = Set(model.arch.eosTokenIDs)
        for (i, c) in cases.enumerated() {
            let solo = try SchedulerTests.solo(model, c.ids, c.maxNew)
            let want = tok.decode(solo, skipSpecialTokens: true)
            let reason = stops.contains(solo.last!) ? "stop" : "length"
            let (status, data) = results[i]!
            #expect(status == 200, "case \(i)")
            if c.stream {
                let events = String(decoding: data, as: UTF8.self).components(separatedBy: "\n\n").filter { !$0.isEmpty }
                #expect(events.last == "data: [DONE]", "case \(i)")
                let chunks = events.dropLast().map { Self.object(Data($0.dropFirst("data: ".count).utf8)) }
                #expect(chunks.allSatisfy { $0["object"] as? String == "text_completion" && $0["model"] as? String == "test-model" })
                #expect(chunks.map { Self.choice($0)["text"] as? String ?? "?" }.joined() == want, "case \(i)")
                #expect(chunks.dropLast().allSatisfy { Self.choice($0)["finish_reason"] is NSNull }, "case \(i)")
                #expect(Self.choice(chunks.last ?? [:])["finish_reason"] as? String == reason, "case \(i)")
            } else {
                let o = Self.object(data)
                #expect(Self.choice(o)["text"] as? String == want, "case \(i)")
                #expect(Self.choice(o)["finish_reason"] as? String == reason, "case \(i)")
                let usage = o["usage"] as? [String: Int] ?? [:]
                #expect(usage == ["prompt_tokens": c.ids.count, "completion_tokens": solo.count,
                                  "total_tokens": c.ids.count + solo.count], "case \(i)")
            }
        }
        #expect(running.server.finishedCounts.values.reduce(0, +) == cases.count)
        #expect(running.server.scheduler.counts == (0, 0))
    }

    @Test func refusesBadRequests() async throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let running = try Running(try SchedulerTests.model(m), context: 32, chunk: 8, sessions: 1)
        defer { running.stop() }
        let base = running.base
        func refused(_ body: [String: Any], _ fragment: String) async throws {
            let (status, data) = try await Self.post(base, body)
            #expect(status == 400, "\(body)")
            let message = (Self.object(data)["error"] as? [String: Any])?["message"] as? String ?? ""
            #expect(message.contains(fragment), "\(body): \(message)")
        }
        try await refused(["prompt": "hi", "temperature": 0.7], "greedy")
        try await refused(["prompt": "hi", "stop": ["\n"]], "stop")
        try await refused(["prompt": "hi", "n": 2], "n must be 1")
        try await refused(["prompt": "hi", "max_tokens": 0], "max_tokens")
        try await refused(["prompt": [1, 999]], "token ids")
        try await refused(["prompt": ""], "empty")
        try await refused(["prompt": String(repeating: "a", count: 30), "max_tokens": 4], "exceeds")
        try await refused(["max_tokens": 4], "prompt must be")
        // Accepted defaults: temperature 0, empty stop list.
        let (ok, _) = try await Self.post(base, ["prompt": "hi", "max_tokens": 2, "temperature": 0, "stop": []])
        #expect(ok == 200)

        let (models, response) = try await URLSession.shared.data(from: URL(string: base + "/v1/models")!)
        #expect((response as! HTTPURLResponse).statusCode == 200)
        #expect(((Self.object(models)["data"] as? [[String: Any]])?.first?["id"] as? String) == "test-model")
        let (_, missing) = try await URLSession.shared.data(from: URL(string: base + "/v2/nothing")!)
        #expect((missing as! HTTPURLResponse).statusCode == 404)
        let (_, method) = try await URLSession.shared.data(from: URL(string: base + "/v1/completions")!)
        #expect((method as! HTTPURLResponse).statusCode == 405)
        #expect(running.server.scheduler.counts == (0, 0))
    }

    /// A streaming client that reads its first event and hangs up: the
    /// request is cancelled long before its token limit.
    @Test func disconnectCancels() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let running = try Running(try SchedulerTests.model(m), context: 1024, chunk: 8, sessions: 1)
        defer { running.stop() }
        let body = #"{"prompt": "hello", "max_tokens": 1000, "stream": true, "ignore_eos": true}"#
        let request = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            + "Content-Length: \(body.utf8.count)\r\n\r\n" + body

        let fd = socket(AF_INET, SOCK_STREAM, 0)
        #expect(fd >= 0)
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(running.server.port).bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let connected = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        #expect(connected == 0)
        _ = request.withCString { write(fd, $0, strlen($0)) }
        var received = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while !String(decoding: received, as: UTF8.self).contains("\"text_completion\"") {
            let n = read(fd, &buffer, buffer.count)
            guard n > 0 else { break }
            received.append(contentsOf: buffer[0..<n])
        }
        close(fd)
        #expect(String(decoding: received, as: UTF8.self).hasPrefix("HTTP/1.1 200 OK"))

        let deadline = Date().addingTimeInterval(20)
        while running.server.finishedCounts[.cancelled] == nil && Date() < deadline { usleep(10_000) }
        #expect(running.server.finishedCounts == [.cancelled: 1])
        #expect(running.server.scheduler.counts == (0, 0))
    }
}
