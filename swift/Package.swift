// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "trnscrb",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "TrnscrbCore", targets: ["TrnscrbCore"]),
        .executable(name: "trnscrb", targets: ["TrnscrbApp"]),
    ],
    targets: [
        .target(
            name: "TrnscrbCore",
            dependencies: ["TrnscrbCT2", "TrnscrbONNX"],
            path: "Sources/TrnscrbCore"
        ),
        .target(name: "TrnscrbCT2", path: "Sources/TrnscrbCT2"),
        .target(name: "TrnscrbONNX", path: "Sources/TrnscrbONNX"),
        .executableTarget(
            name: "TrnscrbApp",
            dependencies: ["TrnscrbCore", "TrnscrbCT2"],
            path: "Sources/TrnscrbApp"
        ),
        .testTarget(
            name: "TrnscrbCoreTests",
            dependencies: ["TrnscrbCore"],
            path: "Tests/TrnscrbCoreTests",
            resources: [.copy("Fixtures")]
        ),
    ]
)