import Foundation
import MetalChicken

// Thin front end. Subcommands grow with the milestones.
let args = Array(CommandLine.arguments.dropFirst())

func usage() -> Never {
    print("""
    usage: metalchicken <command>

    commands:
      info                       print the Metal device and its kernel tuning
      models [--all] [--dir D]   the instances with a copy on this Mac (in
                                 ~/Library/Application Support/MetalChicken/
                                 Models), each copy (instance:format) and
                                 whether it runs here; --all lists every
                                 instance; --dir adds a models folder
                                 (also: instances)
      get <instance> [--format F] [--draft-only]
                                 download an instance's files at its revision
                                 (checked by hash; cloned from the Hugging
                                 Face cache where it has them) and convert
                                 them to format F (default: its first
                                 verified one) in ~/Library/Application
                                 Support/MetalChicken/Models/<instance>/<F>
                                 and its draft model, if it has one, in
                                 .../<instance>/draft (--draft-only: just that)
      convert <src> <dst> [--linears] [--head] [--floats] [--source ORG/NAME@REV]
              [--chat-template NAME]
                                 convert a Hugging Face checkpoint for this
                                 engine: routed experts int4 (MXFP4 kept),
                                 with --linears / --head the plain linears /
                                 lm_head too; --floats: no quantisation (F16
                                 becomes BF16); writes metalchicken.json
      selftest                   compile the trivial kernel and run it on the GPU
      inspect <model-dir> [--json]  parse config.json and summarise the weights
                                 (--json: the architecture description as JSON)
      import <org/name[@rev] | model-dir | probe-dir> [--no-check] [--output DIR]
            [--hide RECIPES] [--verbose] [--thinking-only]
                                 write a recipe and an instance for a model,
                                 without downloading its weights: fits the
                                 recipes to the weights' names and shapes, then
                                 checks against transformers on a tiny model
                                 (the first time this sets up a Python of its
                                 own, about 1 GB); --no-check, or a model
                                 transformers does not know: the result is
                                 marked unverified; writes Recipes/ and
                                 Instances/ to DIR (default import-NAME);
                                 --hide leaves recipes out (comma-separated);
                                 --verbose logs every base's search. The
                                 instance always gets the thinking modes its
                                 chat template offers; --thinking-only prints
                                 those and does nothing else
      tokenize <model-dir> TEXT  print token IDs for TEXT (BOS prepended)
      generate <model-dir> [--] TEXT [-n N] [--no-lock] [--no-speculative] [--draft-vocab K]
               [--draft-model none|DIR] [--temperature T] [--top-k K] [--top-p P] [--seed S] [--loops N]
                                 continuation of TEXT (default 64 tokens), greedy
                                 unless T > 0 (then sampled, top-k / top-p off by
                                 default, seed random unless given; not speculative);
                                 weights are locked in memory unless --no-lock;
                                 models with an MTP head draft with it (same
                                 tokens, fewer steps), others copy drafts from
                                 the text so far, unless --no-speculative;
                                 the draft model installed with the model
                                 (metalchicken get) drafts instead of its head,
                                 unless --draft-model none; DIR: another;
                                 drafts are among the first K token ids (default 65536,
                                 0: all); models that run layers in a loop
                                 (Dory2) make N passes per token (default:
                                 the model's; also for serve and profile);
                                 options go before "--", if any
      serve <model> [--host H] [--port P] [--context N] [--chunk N] [--sessions N]
            [--name NAME] [--no-lock] [--no-speculative] [--speculate N] [--draft-vocab K]
            [--draft-model none|DIR] [--no-prefix-cache] [--prefix-cache-mb N] [--prefix-cache-disk-mb N]
            [--prefix-cache-dir DIR] [--no-preemption] [--time-slice S] [--idle-unlock MIN]
            [--loops N]
                                 HTTP completions server (OpenAI-style
                                 POST /v1/completions, /v1/chat/completions
                                 if the model has a chat template,
                                 GET /v1/models)
                                 on 127.0.0.1:8080 by default; requests share
                                 batched steps; up to N tokens per request
                                 (default 32768, at most the model's), prompts in N-token chunks
                                 (default 256; 512 on M5 Max); sessions as fit in memory
                                 unless --sessions; models with an MTP head
                                 draft with it while at most N requests are
                                 decoding (default: this Mac's tuning, see
                                 info; same tokens) unless --no-speculative;
                                 prompts' states at their last chunk boundary
                                 are kept (same tokens) for requests that
                                 start the same way: in memory (N MB, default
                                 whatever is free), then on disk (N MB,
                                 default 25% of free space up to 32 GB, 0:
                                 none; files hold prompt tokens, owner only)
                                 in DIR (default ~/Library/Caches/MetalChicken/
                                 prefix), unless --no-prefix-cache;
                                 a request with a better (lower) "priority"
                                 pauses a worse running one, and equal ones
                                 take turns every S seconds (default 2, 0:
                                 priorities only) while others wait; paused
                                 requests resume with the same tokens (state
                                 in memory, then on disk, as the prefix
                                 cache), unless --no-preemption; weights are
                                 locked in memory while serving, released
                                 after MIN minutes without requests (default
                                 5, 0: never) and locked again on the next
      profile <model-dir> [context]   GPU time per block of one decode step
              [--loops N]
              [--sessions 1,2,4,8]    instead: of steps shared by that many sessions
      tune <model-dir> [--dry-run] [--output FILE]
                                 measure performance settings on this Mac and
                                 write them to its tuning file (see info)
    """)
    exit(2)
}

/// Wires the model's GPU weights into memory so decode never re-reads them
/// from disk; warns when the system's wire limit refuses some.
func lockInMemory(_ model: Model) throws {
    let t0 = Date()
    model.prepareKernels()
    let r = model.lockWeights()
    if let why = r.shortage {
        model.unlockWeights()
        throw MetalChickenError.outOfMemory(why)
    }
    let gb = { (b: Int) in String(format: "%.2f GB", Double(b) / 1e9) }
    var msg = "[locked \(gb(r.locked)) of weights in memory in " + String(format: "%.1f s", Date().timeIntervalSince(t0)) + "]\n"
    if r.refused > 0 {
        msg += "warning: \(gb(r.refused)) of weights could not be locked (system wire limit); "
            + "they may be re-read from disk while generating\n"
    }
    FileHandle.standardError.write(Data(msg.utf8))
}

/// The catalog name of the last model argument resolved by name.
nonisolated(unsafe) var catalogName: String?

/// A model argument: a folder, else a copy from the catalog (`metalchicken
/// models`: "instance:format", or an instance's name).
func modelDir(_ i: Int) -> URL {
    guard args.count > i else { usage() }
    var isDir: ObjCBool = false
    if FileManager.default.fileExists(atPath: args[i], isDirectory: &isDir), isDir.boolValue {
        return URL(fileURLWithPath: args[i], isDirectory: true)
    }
    let catalog = ModelCatalog(gpuBudget: gpuBudget())
    guard let e = catalog.resolve(args[i]) else {
        FileHandle.standardError.write(Data("no model folder or catalog entry '\(args[i])' (see metalchicken models)\n".utf8))
        exit(1)
    }
    if let why = e.support.reason {
        FileHandle.standardError.write(Data("\(e.id) cannot run here: \(why)\n".utf8))
        exit(1)
    }
    catalogName = e.instance
    return e.directory
}

/// --draft-model: "none", a folder, or (nil) the one installed with the model.
func draftChoice(_ text: String?) -> DraftChoice {
    text.map { $0 == "none" ? .none : .folder(URL(fileURLWithPath: $0, isDirectory: true)) } ?? .installed
}

func gpuBudget() -> Int {
    (try? MetalContext()).map { Int($0.device.recommendedMaxWorkingSetSize) } ?? 0
}

if let command = args.first, let why = CommandOptions.commands[command]?.problem(Array(args.dropFirst())) {
    FileHandle.standardError.write(Data("metalchicken \(command): \(why)\n".utf8))
    exit(2)
}

do {
    switch args.first {
    case "models", "instances":
        var rest = Array(args.dropFirst())
        let all = rest.contains("--all")
        rest.removeAll { $0 == "--all" }
        var dirs = [ModelCatalog.defaultModelsDirectory]
        while let i = rest.firstIndex(of: "--dir"), i + 1 < rest.count {
            dirs.append(URL(fileURLWithPath: rest[i + 1], isDirectory: true))
            rest.removeSubrange(i...(i + 1))
        }
        guard rest.isEmpty else { usage() }
        let book = try InstanceBook.standard()
        let catalog = ModelCatalog(instances: book, modelsDirectories: dirs, gpuBudget: gpuBudget())
        print("models folder: \(ModelCatalog.defaultModelsDirectory.path)")
        let shown = catalog.entries.filter { all || !$0.copies.isEmpty }
        if shown.isEmpty { print("(no instance has a copy here; --all lists every instance)") }
        for e in shown {
            print("\(e.id)  \(e.repo)@\(e.revision.prefix(8))  [\(e.license ?? "licence ?")\(e.gated ? ", gated" : "")]"
                  + "  formats: \(e.formats.joined(separator: ", "))")
            for c in e.copies {
                let mark = c.support.isSupported ? "+" : "-"
                print("  \(mark) \(c.id)  \(ModelCatalog.size(c.gpuBytes)) GPU" + (c.verified ? ", verified" : ", not verified")
                      + "  \(c.directory.path)")
                if let why = c.support.reason { print("      not runnable: \(why)") }
            }
            if let d = e.draft, !e.copies.isEmpty {
                print("    draft model \(d.repo): " + (d.directory?.path ?? "metalchicken get \(e.id) --draft-only"))
            }
            let missing = e.formats.filter { e.copy(format: $0) == nil }
            if !missing.isEmpty { print("    get: " + missing.map { "metalchicken get \(e.id) --format \($0)" }.joined(separator: "; ")) }
        }
    case "info":
        let ctx = try MetalContext()
        print(ctx.deviceSummary)
        print("kernel tuning: \(ctx.tuningSource)")
        print("numerics fingerprint: \(try ctx.numericsFingerprint)")
        if let file = KernelTuning.defaultFile(for: ctx.info) { print("tuning file:   \(file.path)") }
        print(ctx.tuning.json)
    case "selftest":
        let ctx = try MetalContext()
        let n = 1 << 20
        let a = (0..<n).map { Float($0) }
        let b = (0..<n).map { Float(2 * $0) }
        let out = try gpuVectorAdd(a, b, context: ctx)
        let bad = zip(out.indices, out).first { i, v in v != a[i] + b[i] }
        if let (i, v) = bad {
            print("selftest FAILED at \(i): got \(v), expected \(a[i] + b[i])")
            exit(1)
        }
        print("selftest OK: vector_add over \(n) elements on \(ctx.device.name)")
    case "import":
        guard args.count > 1 else { usage() }
        let rest = Array(args.dropFirst(2))
        var importer = ImportCommand(source: args[1])
        if let i = rest.firstIndex(of: "--hide"), i + 1 < rest.count {
            importer.hide = Set(rest[i + 1].split(separator: ",").map(String.init))
        }
        if let i = rest.firstIndex(of: "--output"), i + 1 < rest.count { importer.output = URL(fileURLWithPath: rest[i + 1]) }
        importer.check = !rest.contains("--no-check")
        importer.verbose = rest.contains("--verbose")
        setvbuf(stdout, nil, _IOLBF, 0)     // in order with errors when piped
        let done = try rest.contains("--thinking-only") ? importer.thinking(log: { print($0) }) : importer.run(log: { print($0) })
        if done == .failed { exit(1) }
    case "get":
        guard args.count > 1 else { usage() }
        let rest = Array(args.dropFirst(2))
        guard let inst = try InstanceBook.standard().instance(named: args[1]) else {
            print("no instance '\(args[1])' (metalchicken instances lists them)"); exit(1)
        }
        var format = inst.offeredFormats.first ?? inst.formats.keys.sorted().first!
        if let i = rest.firstIndex(of: "--format"), i + 1 < rest.count { format = rest[i + 1] }
        else if inst.offeredFormats.count > 1 { print("formats: \(inst.offeredFormats.joined(separator: ", ")); getting \(format)") }
        func fetch(_ fetcher: ModelFetcher) throws {
            final class Last: @unchecked Sendable { var line = ""; var at = Date.distantPast }
            let last = Last()
            let t0 = Date()
            let dst = try fetcher.run(progress: { p in
                let pct = p.total > 0 ? Int(100 * Double(p.done) / Double(p.total)) : 0
                let line = "\(p.phase.rawValue) \(p.file)"
                guard line != last.line || Date().timeIntervalSince(last.at) > 2 else { return }
                last.line = line
                last.at = Date()
                print("[\(pct)%] \(line)  \(ModelCatalog.size(Int(p.done))) of \(ModelCatalog.size(Int(p.total)))  (\(Int(Date().timeIntervalSince(t0)))s)")
            })
            print("ready: \(dst.path)")
        }
        let draftOnly = rest.contains("--draft-only")
        if !draftOnly { try fetch(ModelFetcher(instance: inst, format: format)) }
        if let draft = ModelFetcher(draftOf: inst) {
            if ModelFetcher.hasDraft(inst) { print("its draft model is here: \(draft.destination.path)") }
            else { print("its draft model, \(inst.draft!.repo):"); try fetch(draft) }
        } else if draftOnly {
            print("\(inst.name) has no draft model"); exit(1)
        }
    case "convert":
        guard args.count > 2 else { usage() }
        let src = URL(fileURLWithPath: args[1]), dst = URL(fileURLWithPath: args[2])
        let rest = Array(args.dropFirst(3))
        let options = ConversionOptions(experts: !rest.contains("--floats"), linears: rest.contains("--linears"),
                                        head: rest.contains("--head"), fitted: rest.contains("--fitted"))
        // A converted folder converted further keeps its source and instance.
        var info = (try? JSONDecoder().decode(ModelCatalog.ConvertedInfo.self, from: Data(contentsOf:
            src.appendingPathComponent(ModelCatalog.convertedInfoFile)))).map {
            ModelCatalog.ConvertedInfo(source: $0.source, revision: $0.revision, instance: $0.instance)
        } ?? ModelCatalog.ConvertedInfo()
        if let i = rest.firstIndex(of: "--source"), i + 1 < rest.count {
            let parts = rest[i + 1].split(separator: "@", maxSplits: 1).map(String.init)
            info.source = parts[0]
            info.revision = parts.count > 1 ? parts[1] : nil
        }
        var template: String? = nil
        if let i = rest.firstIndex(of: "--chat-template"), i + 1 < rest.count { template = rest[i + 1] }
        let config = try Data(contentsOf: src.appendingPathComponent("config.json"))
        if BlockDraftConverter.isDraft(config: config) {
            guard options == ConversionOptions(), template == nil else {
                throw ConversionError.refused("a draft model is converted one way only (int4, fitted): no options but --source")
            }
            let of = try InstanceBook.standard().instances.first { i in
                i.draft.map { $0.repo.lowercased() == info.source?.lowercased() && $0.revision == info.revision } ?? false
            }
            if of == nil { print("no instance names this draft (--source ORG/NAME@REV): converted with its own config.json only") }
            info.instance = of?.name
            try BlockDraftConverter(source: of?.draft).convertAll(source: src, into: dst, info: info)
            print("ready: \(dst.path)")
            break
        }
        let conv = try Converter(config: config, options: options)
        let t0 = Date()
        let st = try conv.convertAll(source: src, into: dst, info: info, chatTemplate: template) { i, n, f in
            print("[\(i)/\(n)] \(f)  (\(Int(Date().timeIntervalSince(t0)))s)")
        }
        print("quantised \(st.quantized) matrices, rewrote \(st.fp4) MXFP4, \(st.tableRows) table rows; "
              + "copied \(st.copied) tensors, dropped \(st.dropped)")
    case "inspect":
        let dir = modelDir(1)
        let arch = try ModelArchitecture.load(directory: dir)
        if args.dropFirst(2).contains("--json") {
            print(String(decoding: try arch.jsonData(), as: UTF8.self))
            break
        }
        print(arch.summary)
        if let i = try InstanceBook.standard().instance(for: dir) {
            print("instance       \(i.name) (\(i.repo)@\(i.revision.prefix(8)), recipe \(i.recipe))" + (i.hasOverrides ? ", with overrides" : "")
                  + (i.verified.isEmpty ? "" : "; verified: " + i.verified.map(\.format).joined(separator: ", ")))
        }
        if let store = try? WeightStore(directory: dir) {
            var byType: [DType: (count: Int, bytes: Int)] = [:]
            for name in store.tensorNames {
                let t = try store.info(name)
                byType[t.dtype, default: (0, 0)].count += 1
                byType[t.dtype, default: (0, 0)].bytes += t.byteCount
            }
            let parts = byType.sorted { $0.key.rawValue < $1.key.rawValue }
                .map { "\($0.value.count) \($0.key.rawValue) (\(ByteCountFormatter.string(fromByteCount: Int64($0.value.bytes), countStyle: .memory)))" }
            print("weights        \(store.files.count) file(s), \(store.tensorNames.count) tensors: \(parts.joined(separator: ", "))")
        } else {
            print("weights        none found")
        }
    case "tokenize":
        let dir = modelDir(1)
        guard args.count > 2 else { usage() }
        let tok = try loadTokenizer(directory: dir)
        let ids = try tok.encode(args[2...].joined(separator: " "), addBOS: true)
        print(ids.map(String.init).joined(separator: " "))
        print(ids.map { tok.decode([$0]).debugDescription }.joined(separator: " "))
    case "tune":
        let dir = modelDir(1)
        let rest = Array(args.dropFirst(2))
        let dryRun = rest.contains("--dry-run")
        let ctx = try MetalContext()
        var output = KernelTuning.defaultFile(for: ctx.info)
        if let i = rest.firstIndex(of: "--output") {
            guard i + 1 < rest.count else { usage() }
            output = URL(fileURLWithPath: rest[i + 1])
        }
        print("tuning on \(ctx.deviceSummary)")
        print("starting from: \(ctx.tuningSource)")
        let result = try Tuner(directory: dir, start: ctx.tuning).run()
        print("")
        result.report.forEach { print($0) }
        let json = result.tuning.performanceJSON
        if dryRun || output == nil {
            print("\n(dry run, not written)\n\(json)")
        } else if let output {
            try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data((json + "\n").utf8).write(to: output)
            print("\nwrote \(output.path)")
        }
    case "profile":
        var rest = Array(args.dropFirst(2)), counts: [Int]? = nil
        if let i = rest.firstIndex(of: "--sessions") {
            guard i + 1 < rest.count else { usage() }
            let c = rest[i + 1].split(separator: ",", omittingEmptySubsequences: false).map { Int($0) ?? 0 }
            guard c.allSatisfy({ (1...32).contains($0) }), zip(c, c.dropFirst()).allSatisfy({ $0 < $1 }) else { usage() }
            counts = c
            rest.removeSubrange(i...(i + 1))
        }
        var loops: Int? = nil
        if let i = rest.firstIndex(of: "--loops"), i + 1 < rest.count {
            loops = Int(rest[i + 1])
            rest.removeSubrange(i...(i + 1))
        }
        var chunk = 512
        if let i = rest.firstIndex(of: "--chunk"), i + 1 < rest.count {
            guard let c = Int(rest[i + 1]), c > 0 else { usage() }
            chunk = c
            rest.removeSubrange(i...(i + 1))
        }
        let model = try Model(directory: modelDir(1), context: MetalContext(), loops: loops)
        try lockInMemory(model)
        let n = rest.first.flatMap { Int($0) } ?? 32
        if let counts {
            print(try model.profileSessions(counts, context: n))
            break
        }
        print(try model.profileDecode(context: n, prefill: chunk))
    case "serve":
        let dir = modelDir(1)
        var rest = Array(args.dropFirst(2))
        func option(_ name: String) -> String? {
            guard let i = rest.firstIndex(of: name) else { return nil }
            guard i + 1 < rest.count else { usage() }
            defer { rest.removeSubrange(i...(i + 1)) }
            return rest[i + 1]
        }
        func number(_ name: String) -> Int? {
            guard let v = option(name) else { return nil }
            guard let n = Int(v), n >= 0 else { usage() }
            return n
        }
        let host = option("--host") ?? "127.0.0.1"
        let port = number("--port") ?? 8080
        let context = number("--context") ?? Scheduler.Config.defaultContext
        let chunk = number("--chunk")
        let sessions = number("--sessions")
        let loops = number("--loops")
        let speculateUpTo = number("--speculate")
        let draftVocab = number("--draft-vocab") ?? Session.defaultDraftVocabulary
        let draftModel = draftChoice(option("--draft-model"))
        let name = option("--name") ?? catalogName ?? dir.lastPathComponent
        let cacheMB = number("--prefix-cache-mb"), diskMB = number("--prefix-cache-disk-mb")
        let cacheDir = option("--prefix-cache-dir").map { URL(fileURLWithPath: $0, isDirectory: true) }
        var prefixCache: PrefixCache.Config? = .init(memoryBytes: cacheMB.map { $0 << 20 },
                                                     directory: diskMB == 0 ? nil : cacheDir ?? PrefixCache.defaultDirectory,
                                                     diskBytes: diskMB.map { $0 << 20 })
        if let i = rest.firstIndex(of: "--no-prefix-cache") {
            prefixCache = nil
            rest.remove(at: i)
        }
        var preemption: Scheduler.Config.Preemption? = nil
        if let i = rest.firstIndex(of: "--no-preemption") {
            rest.remove(at: i)
        } else {
            let sliceText = option("--time-slice")
            guard let slice = sliceText.map({ Double($0) }) ?? 2, slice >= 0 else { usage() }
            preemption = .init(timeSlice: slice > 0 ? slice : nil,
                               store: .init(memoryBytes: cacheMB.map { $0 << 20 },
                                            directory: diskMB == 0 ? nil : cacheDir ?? PrefixCache.defaultDirectory,
                                            diskBytes: diskMB.map { $0 << 20 }))
        }
        var lockWeights = true
        if let i = rest.firstIndex(of: "--no-lock") {
            lockWeights = false
            rest.remove(at: i)
        }
        var speculative = true
        if let i = rest.firstIndex(of: "--no-speculative") {
            speculative = false
            rest.remove(at: i)
        }
        let idleMinutes = option("--idle-unlock").map { Double($0) ?? -1 } ?? 5
        guard rest.isEmpty, port <= Int(UInt16.max), context >= 1, (chunk ?? 1) >= 1, (sessions ?? 1) >= 1,
              idleMinutes >= 0 else { usage() }
        var serving = Scheduler.Config(maxContext: context, chunkTokens: chunk, maxSessions: sessions,
                                       speculative: speculative, speculativeMaxDecoding: speculateUpTo,
                                       draftVocabulary: draftVocab, prefixCache: prefixCache, preemption: preemption)
        serving.stepTimesDirectory = Scheduler.Config.defaultStepTimesDirectory
        let service = ModelService(config: .init(
            host: host, port: UInt16(port), scheduler: serving,
            lockWeights: lockWeights, idleUnlockAfter: idleMinutes > 0 ? idleMinutes * 60 : nil, loops: loops, draft: draftModel))
        service.log = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
        let lockStart = Date()
        try service.load(directory: dir, name: name)
        let loaded = service.loaded!
        let (model, scheduler, server, chat) = (loaded.model, loaded.scheduler, loaded.server, loaded.chatTemplate)
        if lockWeights {
            let st = service.status
            let gb = { (b: Int) in String(format: "%.2f GB", Double(b) / 1e9) }
            var msg = "[loaded and locked \(gb(st.lockedBytes)) of weights in memory in "
                + String(format: "%.1f s", Date().timeIntervalSince(lockStart)) + "]\n"
            if st.refusedBytes > 0 {
                msg += "warning: \(gb(st.refusedBytes)) of weights could not be locked (system wire limit); "
                    + "they may be re-read from disk while generating\n"
            }
            FileHandle.standardError.write(Data(msg.utf8))
        }
        // onChange runs on one serial queue: the last phase needs no lock.
        final class LastPhase: @unchecked Sendable { var phase = ModelService.Phase.ready }
        let last = LastPhase()
        service.onChange = { st in
            // Lock changes only: the rest is per request.
            defer { last.phase = st.phase }
            guard st.phase != last.phase, [.unlocked, .warming].contains(st.phase) || last.phase == .warming else { return }
            let note = st.phase == .unlocked ? "[idle: weights unlocked]"
                : st.phase == .warming ? "[locking weights again]"
                : "[locked \(String(format: "%.2f GB", Double(st.lockedBytes) / 1e9))]"
            FileHandle.standardError.write(Data((note + "\n").utf8))
        }
        let limit = sessions.map(String.init) ?? "as fit in memory, up to \(scheduler.sessionLimit)"
        var cacheNote = preemption.map { p in
            "; preemption: priorities" + (p.timeSlice.map { ", turns every \($0) s" } ?? "")
        } ?? ""
        if let pc = scheduler.runner.prefixCache {
            let memory: String = cacheMB.map { "\($0) MB" } ?? "as free"
            cacheNote += "; prefix cache: memory " + memory
            if let d = pc.diskDirectory {
                cacheNote += ", disk \(pc.diskBudget >> 20) MB in \(d.path) (\(pc.diskEntryCount) saved)"
            }
        }
        FileHandle.standardError.write(Data(("serving \(name) on http://\(host):\(server.port)/v1 "
            + "(context \(context), chunks of \(scheduler.chunkTokens), sessions: \(limit)"
            + (scheduler.runner.verifies
               ? (model.blockDraft.map { ", draft model \($0.source?.repo ?? $0.weights.store.directory.path)" } ?? "") + ", speculative up to \(speculateUpTo ?? model.context.tuning.performance.speculativeMaxDecoding) decoding"
               : "")
            + (chat == nil ? "; no chat template" : "") + cacheNote
            + (lockWeights ? "; weights unlocked after " + (idleMinutes > 0 ? "\(idleMinutes) min idle" : "never") : "")
            + ")\n").utf8))
        service.wait()
        if let e = service.status.error {
            FileHandle.standardError.write(Data("error: \(e)\n".utf8))
            exit(1)
        }
    case "generate":
        let dir = modelDir(1)
        // Words after "--" are text, whatever they look like.
        let split = args.firstIndex(of: "--") ?? args.count
        var rest = Array(args[..<split].dropFirst(2))
        let literal = args.dropFirst(split + 1)
        var maxTokens = 64
        var lockWeights = true
        if let i = rest.firstIndex(of: "--no-lock") {
            lockWeights = false
            rest.remove(at: i)
        }
        var draftVocab = Session.defaultDraftVocabulary
        if let i = rest.firstIndex(of: "--draft-vocab"), i + 1 < rest.count, let k = Int(rest[i + 1]) {
            draftVocab = k
            rest.removeSubrange(i...(i + 1))
        }
        var allowSpeculative = true
        if let i = rest.firstIndex(of: "--no-speculative") {
            allowSpeculative = false
            rest.remove(at: i)
        }
        if let i = rest.firstIndex(of: "-n"), i + 1 < rest.count, let n = Int(rest[i + 1]) {
            maxTokens = n
            rest.removeSubrange(i...(i + 1))
        }
        func value(_ name: String) -> String? {
            guard let i = rest.firstIndex(of: name) else { return nil }
            guard i + 1 < rest.count else { usage() }
            defer { rest.removeSubrange(i...(i + 1)) }
            return rest[i + 1]
        }
        let temperature = value("--temperature").map { Float($0) ?? -1 } ?? 0
        let topK = value("--top-k").map { Int($0) ?? -1 } ?? 0
        let topP = value("--top-p").map { Float($0) ?? -1 } ?? 1
        let seedText = value("--seed")
        let loops = value("--loops").flatMap { Int($0) }
        let draftModel = draftChoice(value("--draft-model"))
        guard temperature >= 0, topK >= 0, topP > 0, topP <= 1 else { usage() }
        var sampling: SamplingParams? = nil
        if temperature > 0 {
            guard let seed = seedText.map({ UInt64($0) }) ?? SamplingParams.randomSeed() else { usage() }
            sampling = SamplingParams(temperature: temperature, topK: topK, topP: topP, seed: seed)
        }
        rest += literal
        guard !rest.isEmpty else { usage() }
        let text = rest.joined(separator: " ")
        let ctx = try MetalContext()
        let model = try Model.load(directory: dir, draft: allowSpeculative ? draftModel : .none, context: ctx, loops: loops) {
            FileHandle.standardError.write(Data(($0 + "\n").utf8))
        }
        if lockWeights { try lockInMemory(model) }
        // Speculative decoding wins when over ~half the drafts are accepted
        // (measured 64-88% on Qwen4 across prose, code, translation, random hex).
        let speculative = allowSpeculative && model.mtp != nil && sampling == nil
        let tok = try loadTokenizer(directory: dir)
        let prompt = try tok.encode(text, addBOS: true)
        let context = prompt.count + maxTokens + 1
        // With a draft model, or without a head: drafts copied from the text
        // so far, where the scheduler can tell which are worth checking.
        var copying: Scheduler? = nil
        var emit: (Int) -> Void = { _ in }
        if allowSpeculative && model.mtp == nil && maxTokens > 0
            && (model.blockDraft != nil || model.context.tuning.performance.measuresStepTimes) {
            var c = Scheduler.Config(maxContext: context, chunkTokens: min(model.context.tuning.numerics.prefillChunk, context),
                                     maxSessions: 1)
            c.stepTimesDirectory = Scheduler.Config.defaultStepTimesDirectory
            let s = try Scheduler(model: model, config: c) { if case .token(_, let t, _) = $0 { emit(t) } }
            if s.copiesDrafts || s.speculative { copying = s; try s.prepare() }
        }
        // Stream: re-decode the generated ids and print only the new suffix,
        // so multi-byte characters split across tokens print correctly.
        var generated: [Int] = []
        var printed = ""
        print(text, terminator: "")
        let start = Date()
        let onToken: (Int) -> Void = { id in
            generated.append(id)
            let s = tok.decode(generated, skipSpecialTokens: true, continuation: true)
            if s.hasPrefix(printed), !s.hasSuffix("\u{FFFD}") {
                print(s.dropFirst(printed.count), terminator: "")
                fflush(stdout)
                printed = s
            }
        }
        var stats = SpeculativeStats()
        if let copying {
            emit = onToken
            _ = try copying.submit(prompt: prompt, maxNewTokens: maxTokens, sampling: sampling)
            try copying.runUntilIdle()
            stats = copying.speculativeStats
        } else if speculative {
            let session = try model.makeSession(maxContext: context)
            _ = try session.generateSpeculative(prompt: prompt, maxNewTokens: maxTokens, draftVocabulary: draftVocab,
                                                onToken: onToken)
            stats = session.lastSpeculativeStats
        } else {
            _ = try model.makeSession(maxContext: context).generate(prompt: prompt, maxNewTokens: maxTokens, sampling: sampling, onToken: onToken)
        }
        let secs = Date().timeIntervalSince(start)
        var note = sampling.map { ", seed \($0.seed)" } ?? ""
        if stats.drafted > 0 { note += ", \(stats.accepted) of \(stats.drafted) drafts accepted" }
        print("\n[\(prompt.count) prompt + \(generated.count) generated tokens in "
              + String(format: "%.2f s, %.1f tok/s", secs, Double(generated.count) / secs) + note + "]")
    default:
        usage()
    }
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
