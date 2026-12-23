import Foundation
import MetalChicken

// Thin front end. Subcommands grow with the milestones.
let args = Array(CommandLine.arguments.dropFirst())

func usage() -> Never {
    print("""
    usage: chicken <command>

    commands:
      info       print Metal device info
      selftest   compile the trivial kernel and run it on the GPU
    """)
    exit(2)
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
    default:
        usage()
    }
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
