// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MetalChicken",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "MetalChicken", targets: ["MetalChicken"]),
        .executable(name: "metalchicken", targets: ["MetalChickenCLI"]),
    ],
    targets: [
        .target(
            name: "MetalChicken",
            // Kernels are shipped as source and compiled at runtime
            // (MTLDevice.makeLibrary(source:)), so the draft kernels in this
            // folder are bundled but never compiled until explicitly loaded.
            resources: [.copy("Kernels"), .copy("Recipes"), .copy("Instances"), .copy("ChatTemplates"), .copy("Reference")]
        ),
        .executableTarget(
            // Not "metalchicken": module names must differ from the library's
            // by more than case (macOS file names ignore it).
            name: "MetalChickenCLI",
            dependencies: ["MetalChicken"],
            path: "Sources/CLI"
        ),
        .testTarget(
            name: "MetalChickenTests",
            dependencies: ["MetalChicken"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
