// swift-tools-version:5.10
import Foundation
import PackageDescription

// The CT2 runtime ships under an auditwheel-hashed name
// (libctranslate2-f05ccfd2.so*) inside the ctranslate2 pip wheel.
// The search dir is overridable so the Homebrew formula (and CI) can
// point the linker at a staged copy; the default matches the local
// dev layout (wheel linked into /usr/local/lib).
let trnscrbEnv = ProcessInfo.processInfo.environment
let ct2LibDir = trnscrbEnv["TRNSCRB_CT2_LIB_DIR"] ?? "/usr/local/lib"

let package = Package(
    name: "trnscrb",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "TrnscrbCore", targets: ["TrnscrbCore"]),
        .executable(name: "trnscrb", targets: ["TrnscrbApp"]),
        .executable(name: "trnscrb-server", targets: ["TrnscrbServer"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-nio.git", from: "2.80.0"),
        .package(url: "https://github.com/apple/swift-nio-http2.git", from: "1.28.0"),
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
                .unsafeFlags(["-L\(ct2LibDir)"]),
            ]
        ),
        .target(name: "TrnscrbONNX", path: "Sources/TrnscrbONNX"),
        .executableTarget(
            name: "TrnscrbApp",
            dependencies: ["TrnscrbCore", "TrnscrbCT2"],
            path: "Sources/TrnscrbApp"
        ),
        .executableTarget(
            name: "TrnscrbServer",
            dependencies: [
                "TrnscrbCore", "TrnscrbCT2", "TrnscrbONNX",
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
                .product(name: "NIOHTTP2", package: "swift-nio-http2"),
            ],
            path: "Sources/TrnscrbServer"
        ),
        .testTarget(
            name: "TrnscrbCoreTests",
            dependencies: ["TrnscrbCore"],
            path: "Tests/TrnscrbCoreTests",
            resources: [.copy("Fixtures")]
        ),
    ]
)