import Foundation
import MetalChicken

// Thin front end. Subcommands grow with the milestones.
let args = Array(CommandLine.arguments.dropFirst())

func usage() -> Never {
    print("""
    usage: chicken <command>

    commands:
      info                       print Metal device info
      selftest                   compile the trivial kernel and run it on the GPU
      inspect <model-dir>        parse config.json and summarise the weights
      tokenize <model-dir> TEXT  print token IDs for TEXT (BOS prepended)
    """)
    exit(2)
}

func modelDir(_ i: Int) -> URL {
    guard args.count > i else { usage() }
    return URL(fileURLWithPath: args[i], isDirectory: true)
}

do {
    switch args.first {
    case "info":
        let ctx = try MetalContext()
        print(ctx.deviceSummary)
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
    case "inspect":
        let dir = modelDir(1)
        let arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
        print(arch.summary)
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
        let tok = try BPETokenizer(contentsOf: dir.appendingPathComponent("tokenizer.json"))
        let ids = try tok.encode(args[2...].joined(separator: " "), addBOS: true)
        print(ids.map(String.init).joined(separator: " "))
        print(ids.map { tok.decode([$0]).debugDescription }.joined(separator: " "))
    default:
        usage()
    }
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
