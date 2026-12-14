import Foundation
import NIOCore
import NIOPosix
import TrnscrbCore

/// Headless session daemon: owns the engine, serves it over a Unix socket.
///
/// Both shells (AppKit on macOS, GTK on Linux) connect here instead of running
/// their own recording loop, so behaviour cannot drift between platforms.
/// Protocol is newline-delimited JSON:
///
///   {"cmd":"status"} {"cmd":"start_meeting","name":"..."} {"cmd":"stop_meeting"}
///   {"cmd":"start_dictation","preset":"message","save":true}
///   {"cmd":"stop_dictation"} {"cmd":"spec"} {"cmd":"subscribe"} {"cmd":"ping"}
@main
struct TrnscrbDaemon {
    static func main() throws {
        let paths = StoragePaths.standard
        try? FileManager.default.createDirectory(
            at: paths.configDir, withIntermediateDirectories: true)

        // Publish the shared UI spec so the GTK shell renders the same values.
        UISpec.load(paths: paths).writeIfMissing(paths: paths)

        let engine = SessionEngine(paths: paths)
        #if os(Linux)
        // Linux delivery: the daemon is the shell here, so it injects the
        // finished dictation into the focused window (ydotool/wtype) instead
        // of just notifying.
        engine.onDictationResult = { text in
            if LinuxInjector.paste(text) {
                TrnscrbLog.shared.info("Daemon: dictation injected into the focused window")
            } else {
                TrnscrbLog.shared.warning(
                    "Daemon: text injection failed — install ydotool or wtype")
            }
        }
        // evdev push-to-talk: hold `linux_ptt_keycode` (an evdev code, KEY_K
        // is 36) on `linux_ptt_device` (default: first readable event device).
        if let raw = Settings.get("linux_ptt_keycode")?.string,
           let code = UInt32(raw.trimmingCharacters(in: .whitespaces)) {
            let configured = Settings.get("linux_ptt_device")?.string ?? ""
            let device: String? = configured.isEmpty
                ? LinuxPTTMonitor.defaultDevice()
                : Optional(configured)
            if let device {
                let ptt = LinuxPTTMonitor(devicePath: device, keyCode: code,
                                          onStart: { engine.startDictation() },
                                          onStop: { engine.stopDictation() })
                if ptt.start() {
                    TrnscrbLog.shared.info(
                        "Daemon: evdev PTT armed on \(device), keycode \(code)")
                }
            } else {
                TrnscrbLog.shared.warning(
                    "Daemon: no readable /dev/input/event* — evdev PTT off "
                    + "(add the user to the 'input' group)")
            }
        }
        #endif
        let socketPath = Self.socketPath(paths: paths)
        try? FileManager.default.removeItem(atPath: socketPath)

        let group = MultiThreadedEventLoopGroup(numberOfThreads: 1)
        let handler = DaemonHandler(engine: engine, socketPath: socketPath)

        let bootstrap = ServerBootstrap(group: group)
            .serverChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelInitializer { channel in
                channel.pipeline.addHandler(handler)
            }

        let channel = try bootstrap.bind(
            unixDomainSocketPath: socketPath).wait()
        TrnscrbLog.shared.info("trnscrb daemon listening on \(socketPath)")

        // Keep the process alive; the channel owns the loop.
        try channel.closeFuture.wait()
        try group.syncShutdownGracefully()
    }

    static func socketPath(paths: StoragePaths) -> String {
        if let runtime = ProcessInfo.processInfo.environment["XDG_RUNTIME_DIR"],
           !runtime.isEmpty {
            return "\(runtime)/trnscrb.sock"
        }
        return paths.configDir.appendingPathComponent("daemon.sock").path
    }
}

/// One handler per connection: line-delimited JSON in, JSON out.
final class DaemonHandler: ChannelInboundHandler, @unchecked Sendable {
    typealias InboundIn = ByteBuffer
    typealias OutboundOut = ByteBuffer

    private let engine: SessionEngine
    private let socketPath: String
    private var buffer = ByteBufferAllocator().buffer(capacity: 4096)
    private var subscribed = false

    init(engine: SessionEngine, socketPath: String) {
        self.engine = engine
        self.socketPath = socketPath
        engine.onStateChange = { [weak self] state in
            guard let self, self.subscribed else { return }
            self.send(["event": "state", "state": state.rawValue])
        }
    }

    func channelRead(context: ChannelHandlerContext, data: NIOAny) {
        var incoming = unwrapInboundIn(data)
        buffer.writeBuffer(&incoming)

        while let newline = buffer.readableBytesView.firstIndex(of: 0x0A) {
            let length = buffer.readableBytesView.distance(
                from: buffer.readableBytesView.startIndex, to: newline)
            guard let line = buffer.readString(length: length) else { break }
            buffer.moveReaderIndex(forwardBy: 1)  // drop the newline
            handle(line: line, context: context)
        }
    }

    private func handle(line: String, context: ChannelHandlerContext) {
        guard let data = line.data(using: .utf8),
              let message = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let cmd = message["cmd"] as? String else {
            send(["ok": false, "error": "invalid json"])
            return
        }

        switch cmd {
        case "ping":
            send(["ok": true, "result": ["pong": true]])

        case "status":
            send(["ok": true, "result": engine.status()])

        case "spec":
            send(["ok": true, "result": ["json": UISpec.load().json]])

        case "start_meeting":
            let name = message["name"] as? String
            send(["ok": engine.startMeeting(name: name)])

        case "stop_meeting":
            engine.stopMeeting()
            send(["ok": true])

        case "start_dictation":
            let preset = DictationPreset(rawValue: message["preset"] as? String ?? "message")
                ?? .message
            let save = message["save"] as? Bool ?? true
            send(["ok": engine.startDictation(preset: preset, saveNote: save)])

        case "stop_dictation":
            engine.stopDictation()
            send(["ok": true])

        case "subscribe":
            subscribed = true
            send(["ok": true, "result": ["subscribed": true]])

        case "shutdown":
            send(["ok": true])
            try? FileManager.default.removeItem(atPath: socketPath)
            context.close(promise: nil)
            exit(0)

        default:
            send(["ok": false, "error": "unknown command '\(cmd)'"])
        }
    }

    private func send(_ object: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: object) else { return }
        data.append(0x0A)
        guard let channel = _channel else { return }
        var out = channel.allocator.buffer(capacity: data.count)
        out.writeBytes(data)
        channel.writeAndFlush(NIOAny(out), promise: nil)
    }

    private var _channel: Channel?

    func channelActive(context: ChannelHandlerContext) {
        _channel = context.channel
        context.fireChannelActive()
    }
}
