import Foundation
#if os(macOS)
import AppKit
#endif
import TrnscrbCore
import TrnscrbCT2

#if os(macOS)
// The menu bar app entry point lands here in a later batch:
// NSStatusItem UI, PTT event tap, ScreenCaptureKit audio capture, AX paste,
// meeting detection. Until then the binary reports that it is a stub.
func runMenuBarApp() -> Int32 {
    print("trnscrb (Swift) — menu bar app not implemented yet")
    return 0
}

_ = NSApplication.shared  // keeps the AppKit link in for the real UI
exit(runMenuBarApp())
#else
_ = TrnscrbLog.shared
_ = trnscrb_ct2_last_error
print("trnscrb (Swift) — the menu bar app only runs on macOS")
print("Core library is available: TrnscrbCore")
exit(0)
#endif