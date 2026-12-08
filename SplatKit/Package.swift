// swift-tools-version: 6.2
import PackageDescription

var products: [Product] = [
    .library(name: "SplatCore", targets: ["SplatCore"]),
    .library(name: "SplatIO", targets: ["SplatIO"]),
    .library(name: "SplatWorkProtocol", targets: ["SplatWorkProtocol"]),
]

var dependencies: [Package.Dependency] = []

var targets: [Target] = [
    .target(name: "SplatCore"),
    .target(name: "SplatIO", dependencies: ["SplatCore"]),
    // Work messages between the Mac and a companion device (v1.6 alpha). Platform-neutral: no Metal, no Core ML.
    .target(name: "SplatWorkProtocol", dependencies: ["SplatCore", "SplatIO"]),
    .testTarget(name: "SplatWorkProtocolTests", dependencies: ["SplatWorkProtocol", "SplatCore", "SplatIO"]),
    .testTarget(name: "SplatCoreTests", dependencies: ["SplatCore"], resources: [.copy("Fixtures")]),
    .testTarget(name: "SplatIOTests", dependencies: ["SplatIO"], resources: [.copy("Fixtures")]),
]

#if os(macOS)
products.append(.library(name: "SplatMetal", targets: ["SplatMetal"]))
products.append(.library(name: "SplatTraining", targets: ["SplatTraining"]))
products.append(.library(name: "SplatDepth", targets: ["SplatDepth"]))
products.append(.library(name: "SplatLingBot", targets: ["SplatLingBot"]))
// mlx-swift (MIT, Apple ml-explore): the MLX runtime for the LingBot-Map pose and depth model. Approved by the user
// for v1.7; macOS only, so Linux and the companion build never see it.
dependencies.append(.package(url: "https://github.com/ml-explore/mlx-swift", from: "0.33.0"))
targets += [
    // LingBot-Map (video pose and depth source). Nonisolated default isolation, like the other library modules.
    .target(
        name: "SplatLingBot",
        dependencies: [
            "SplatCore",
            "SplatIO",
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
        ]
    ),
    .testTarget(
        name: "SplatLingBotTests",
        dependencies: ["SplatLingBot", "SplatCore"],
        resources: [.copy("Fixtures")]
    ),
    .target(
        name: "SplatMetal",
        dependencies: ["SplatCore"],
        resources: [.copy("Shaders")]
    ),
    .testTarget(
        name: "SplatMetalTests",
        dependencies: ["SplatMetal", "SplatCore"],
        resources: [.copy("Fixtures")]
    ),
    // Phase 3 Task 15. Nonisolated default isolation: never set defaultIsolation(MainActor.self) here.
    .target(
        name: "SplatTraining",
        dependencies: ["SplatCore", "SplatMetal", "SplatIO", "SplatDepth"]
    ),
    .testTarget(
        name: "SplatTrainingTests",
        dependencies: ["SplatTraining", "SplatMetal", "SplatCore", "SplatIO", "SplatDepth"]
    ),
    // Phase 4 Task 5: depth alignment, providers and preparation. Phase 4 Task 20: the Core ML
    // depth estimator, which loads its model through SplatIO's ModelStore. Nonisolated default isolation.
    .target(
        name: "SplatDepth",
        // SplatLingBot: the LingBot-Map depth estimator (v1.7). macOS only, like SplatDepth itself.
        dependencies: ["SplatCore", "SplatIO", "SplatWorkProtocol", "SplatLingBot"]
    ),
    .testTarget(
        name: "SplatDepthTests",
        dependencies: ["SplatDepth", "SplatCore", "SplatIO", "SplatLingBot"]
    ),
]
#endif

let package = Package(
    name: "SplatKit",
    platforms: [.macOS(.v26), .iOS(.v26)],
    products: products,
    dependencies: dependencies,
    targets: targets
)
