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

#if os(macOS)
let ct2Sources = ["ct2_shim_real.cpp"]
let ct2CxxSettings: [CXXSetting] = [
    .headerSearchPath("include"),
    .headerSearchPath("include/half_float"),
    .headerSearchPath("include/nlohmann"),
    .unsafeFlags(["-std=c++17"]),
]
let ct2LinkerSettings: [LinkerSetting] = [
    .linkedLibrary("ctranslate2-f05ccfd2"),
    .unsafeFlags(["-L\(ct2LibDir)"]),
]
#else
// Linux links the same CTranslate2 C++ shim when a runtime is staged
// (TRNSCRB_CT2_REAL=1 + TRNSCRB_CT2_LIB_DIR); otherwise it builds the stub so
// plain CI and the server-only image still compile without the wheel.
let ct2Real = trnscrbEnv["TRNSCRB_CT2_REAL"] == "1"
let ct2Sources = ct2Real ? ["ct2_shim_real.cpp"] : ["ct2_shim.c"]
let ct2CxxSettings: [CXXSetting] = ct2Real ? [
    .headerSearchPath("include"),
    .headerSearchPath("include/half_float"),
    .headerSearchPath("include/nlohmann"),
    .unsafeFlags(["-std=c++17"]),
] : []
let ct2LinkerSettings: [LinkerSetting] = ct2Real ? [
    .linkedLibrary("ctranslate2-f05ccfd2"),
    .unsafeFlags([
        "-L\(ct2LibDir)",
        "-Xlinker", "-rpath", "-Xlinker", "\(ct2LibDir)",
    ]),
] : []
#endif


// ObjC @try/@catch bridge — Swift cannot catch NSExceptions, and the system
// swallows them silently on non-main threads. The .m only compiles on
// Apple; Linux CI gets a plain-C stub of the same function-pointer API.
#if os(macOS)
let trnscrbObjCSource: [String] = ["objc_catcher.m"]
#else
let trnscrbObjCSource: [String] = ["objc_catcher_stub.c"]
#endif

// The macOS 27 SDK changed the event tap C API: CGEventTapCreate returns a
// CFMachPortRef instead of a CGEventTapRef, and the tap callback returns a
// CGEventRef instead of a CGEventTapCallout. PTTEventTap.swift selects the
// matching shape with `#if TRNSCRB_CGTAP_PORT`. The probe inspects the
// SDK's own CoreGraphics header (feature detection, not a version guess)
// so older SDKs — e.g. CI's macos-15 runner — keep the legacy path.
func cgtapUsesCFMachPort() -> Bool {
    #if !os(macOS)
    return false
    #endif
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
    task.arguments = ["--show-sdk-path"]
    let pipe = Pipe()
    task.standardOutput = pipe
    do { try task.run() } catch { return false }
    let sdk = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
        .trimmingCharacters(in: .whitespacesAndNewlines)
    guard let sdk, !sdk.isEmpty else { return false }
    let header = sdk + "/System/Library/Frameworks/CoreGraphics.framework/Headers/CGEvent.h"
    guard let text = try? String(contentsOfFile: header, encoding: .utf8) else { return false }
    let lines = text.components(separatedBy: .newlines)
    for (i, line) in lines.enumerated() where line.contains("CGEventTapCreate(CGEventTapLocation") {
        let lo = max(0, i - 1)
        let hi = min(i + 1, lines.count - 1)
        if lines[lo...hi].joined(separator: " ").contains("CFMachPortRef") { return true }
    }
    return false
}

let cgtapPortSettings: [SwiftSetting] =
    cgtapUsesCFMachPort() ? [.define("TRNSCRB_CGTAP_PORT")] : []

let package = Package(
    name: "trnscrb",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "TrnscrbCore", targets: ["TrnscrbCore"]),
        .executable(name: "trnscrb", targets: ["TrnscrbCli"]),
        .executable(name: "trnscrb-app", targets: ["TrnscrbApp"]),
        .executable(name: "trnscrb-server", targets: ["TrnscrbServer"]),
        .executable(name: "trnscrb-daemon", targets: ["TrnscrbDaemon"]),
        .executable(name: "trnscrb-browser-host", targets: ["TrnscrbBrowserHost"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-nio.git", from: "2.80.0"),
        .package(url: "https://github.com/apple/swift-nio-http2.git", from: "1.28.0"),
    ],
    targets: [
        .target(
            name: "TrnscrbCore",
            dependencies: ["TrnscrbCT2", "TrnscrbONNX"],
            path: "Sources/TrnscrbCore",
            swiftSettings: cgtapPortSettings
        ),
        // macOS links the real CTranslate2 runtime; Linux builds the C stub
        // (the server there has no local inference — it stores transcripts).
        .target(
            name: "TrnscrbCT2",
            dependencies: [],
            path: "Sources/TrnscrbCT2",
            sources: ct2Sources,
            publicHeadersPath: "public",
            cxxSettings: ct2CxxSettings,
            linkerSettings: ct2LinkerSettings
        ),
        .target(name: "TrnscrbONNX", path: "Sources/TrnscrbONNX"),
        // ObjC @try/@catch bridge — Swift cannot catch NSExceptions, and the
        // system swallows them silently on non-main threads.
        .target(
            name: "TrnscrbObjC",
            path: "Sources/TrnscrbObjC",
            sources: trnscrbObjCSource
        ),
        .executableTarget(
            name: "TrnscrbApp",
            dependencies: ["TrnscrbCore", "TrnscrbCT2", "TrnscrbObjC"],
            path: "Sources/TrnscrbApp"
        ),
        .executableTarget(
            name: "TrnscrbCli",
            dependencies: [
                "TrnscrbCore", "TrnscrbCT2", "TrnscrbONNX", "TrnscrbObjC",
            ],
            path: "Sources/TrnscrbCli"
        ),
        .executableTarget(
            name: "TrnscrbDaemon",
            dependencies: [
                "TrnscrbCore",
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
            ],
            path: "Sources/TrnscrbDaemon"
        ),
        // Chrome Native Messaging host: control-only bridge for the Meet
        // extension. Owns its own SessionEngine (mic + system audio), so it
        // works headless without the daemon.
        .executableTarget(
            name: "TrnscrbBrowserHost",
            dependencies: ["TrnscrbCore"],
            path: "Sources/TrnscrbBrowserHost"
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