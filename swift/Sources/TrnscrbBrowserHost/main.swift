import Foundation
import TrnscrbCore

// trnscrb-browser-host — Chrome Native Messaging host for Google Meet recording.
//
// Chrome spawns this process (see browser/host-manifest.json) and talks to it
// over stdin/stdout using frames of [4-byte little-endian length][UTF-8 JSON].
//
// The host is CONTROL-ONLY on the extension side: the browser never captures
// audio. This process owns a SessionEngine and does the capture locally —
// system audio (ScreenCaptureKit) on macOS, mic only elsewhere. The finished
// transcript lands in the normal Trnscrb store (~/meeting-notes/), tagged with
// `source: "browser"`.
//
// Chrome keeps one host instance alive across a toolbar session; the host
// process exits when Chrome closes the pipe (stdin EOF).
//
// Provenance: the control-only design mirrors the concept used by anarlog's
// browser-meeting-extension (fastrepl/anarlog, MIT community layer). The
// anarlog/Char extension sources are NOT copied here — this is a clean
// re-implementation of the same architecture.

// MARK: - Frame codec (Chrome native-messaging framing)

private func readExact(_ count: Int, from handle: FileHandle) -> Data? {
    guard count > 0 else { return Data() }
    var result = Data()
    while result.count < count {
        do {
            // Blocking: waits for at least one byte; empty/nil == EOF.
            guard let data = try handle.read(upToCount: count - result.count) else { return nil }
            if data.isEmpty { return nil }  // EOF: Chrome closed the pipe.
            result.append(data)
        } catch {
            return nil
        }
    }
    return result
}

private func readFrame(from handle: FileHandle) -> Data? {
    guard let lenData = readExact(4, from: handle) else { return nil }
    // `Data` does not guarantee 4-byte alignment, so use the unaligned
    // load — the aligned `load(as:)` traps on x86 Linux. Chrome's protocol
    // is little-endian; `UInt32(littleEndian:)` normalizes on any host.
    let length = lenData.withUnsafeBytes {
        Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self)))
    }
    guard length > 0, length <= 64 * 1024 else { return nil }
    return readExact(length, from: handle)
}

private enum HostEvent: String {
    case connected, started, ended, error, resumed
}

/// The host has no UI: status surfaces through the frame protocol (the
/// extension shows it), so system notifications are skipped. The default
/// `ShellNotifier` would spawn `osascript`, which from a Chrome-launched
/// process would trip the Automation permission prompt — and a TCC prompt
/// could block an engine queue for seconds.
private struct SilentNotifier: Notifier {
    func notify(title: String, body: String) {}
}

private func sendEvent(_ event: HostEvent, message: String? = nil,
                       to stdout: FileHandle) {
    var object: [String: Any] = ["event": event.rawValue]
    if let message { object["message"] = message }
    guard let data = try? JSONSerialization.data(withJSONObject: object) else { return }
    let frame = withUnsafeBytes(of: UInt32(data.count).littleEndian) { Data($0) } + data
    stdout.write(frame)
}

// MARK: - Host

@main
struct TrnscrbBrowserHost {
    static func main() throws {
        // argv[1] differs per browser engine:
        //   Chromium (Chrome/Edge/Brave/Opera): the extension origin,
        //     "chrome-extension://<id>".
        //   Firefox: the full path to the host manifest, plus (newer
        //     Firefoxes) the add-on id.
        // The browser enforces allowed_origins / allowed_extensions before
        // launching the host, so this check is defence-in-depth, not the
        // security boundary.
        if CommandLine.arguments.count >= 2 {
            let arg = CommandLine.arguments[1]
            if arg.hasPrefix("chrome-extension://") {
                // Chromium origin — fine.
            } else if CommandLine.arguments.count >= 3,
                      CommandLine.arguments[2].hasPrefix("trnscrb-meeting@") {
                // Firefox: manifest path + our add-on id.
            } else {
                FileHandle.standardError.write(
                    Data("trnscrb-browser-host: unexpected origin \(arg)\n".utf8))
            }
        }

        let paths = StoragePaths.standard
        try? FileManager.default.createDirectory(
            at: paths.configDir, withIntermediateDirectories: true)
        let engine = SessionEngine(paths: paths, notifier: SilentNotifier())

        let stdin = FileHandle.standardInput
        let stdout = FileHandle.standardOutput
        sendEvent(.connected, to: stdout)

        // When the user stops, we must NOT send "ended" until the
        // engine has finished transcribing — the extension keeps the port
        // open until "ended", and if Chrome reclaims the host before the
        // transcript is written the recording is lost. If the host is
        // killed mid-work, the audio is preserved and `processPending`
        // retries it on the next run.
        engine.onMeetingFinished = { finished, path, error in
            if !finished {
                sendEvent(.error,
                          message: "transcription failed; audio preserved (\(error ?? "unknown"))",
                          to: stdout)
            }
            sendEvent(.ended, to: stdout)
        }

        while let frame = readFrame(from: stdin) {
            guard let message = try? JSONSerialization.jsonObject(with: frame) as? [String: Any],
                  let type = message["type"] as? String else { continue }
            switch type {
            case "meeting_start":
                let started = engine.startMeeting(
                    name: "meet", source: "browser", systemAudio: true)
                if started {
                    sendEvent(.started, to: stdout)
                } else {
                    sendEvent(.error,
                              message: "recording is already active or unavailable",
                              to: stdout)
                }
            case "meeting_stop":
                // "ended" arrives after the engine finishes the transcript.
                engine.stopMeeting()
            case "meeting_pause", "meeting_resume":
                // The engine has no pause; acknowledge so the link stays quiet.
                sendEvent(.resumed, to: stdout)
            case "meeting_detach", "meeting_stop_and_detach":
                break
            default:
                continue
            }
        }
        // stdin closed: Chrome tore down the host. If a recording is still
        // in flight (or was just preserved after a failed transcription),
        // give the engine a chance to drain the pending audio before we
        // exit — `processPending` picks up anything `preserveAudio` saved.
        try? stdin.close()
        _ = processPending(backend: CT2Transcriber(), paths: paths)
        Thread.sleep(forTimeInterval: 0.2) // let the write flush
    }
}
