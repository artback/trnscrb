import Foundation
import TrnscrbCore
import TrnscrbCT2

/// Stub main — real menu bar UI for macOS goes in Batch C.
/// Until then, report availability of the core library.

#if os(macOS)
import AppKit
let _ = NSApplication.shared  // keeps the AppKit link in for the real UI
#else
#endif

func runStub() -> Int32 {
    _ = trnscrb_ct2_last_error
    _ = TrnscrbLog.shared
    print("trnscrb (Swift) — the menu bar app only runs on macOS")
    print("Core library is available: TrnscrbCore")
    return 0
}

@main
struct TrnscrbApp {
    static func main() { exit(runStub()) }
}