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
        .target(
            name: "TrnscrbCT2",
            dependencies: [],
            path: "Sources/TrnscrbCT2",
            sources: ["ct2_shim_real.cpp"],
            publicHeadersPath: "public",
            cxxSettings: [
                .headerSearchPath("include"),
                .headerSearchPath("include/half_float"),
                .headerSearchPath("include/nlohmann"),
                .unsafeFlags(["-std=c++17"]),
            ],
            linkerSettings: [
                .linkedLibrary("ctranslate2-f05ccfd2"),
                .unsafeFlags(["-L/usr/local/lib"]),
            ]
        ),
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