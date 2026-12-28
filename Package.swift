// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MetalChicken",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "MetalChicken", targets: ["MetalChicken"]),
        .executable(name: "chicken", targets: ["chicken"]),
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
            name: "chicken",
            dependencies: ["MetalChicken"]
        ),
        .testTarget(
            name: "MetalChickenTests",
            dependencies: ["MetalChicken"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
