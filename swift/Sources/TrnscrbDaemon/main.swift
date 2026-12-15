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
            // Fire-and-forget: injection runs off the engine queue with a
            // per-tool timeout, so a stuck compositor cannot wedge state.
            TrnscrbLog.shared.info("Daemon: dictation finished, injecting into the focused window")
            _ = LinuxInjector.paste(text)
        }
        // evdev push-to-talk: `linux_ptt_combo` ("ctrl+shift+k") — or the
        // legacy single-key `linux_ptt_keycode` (raw evdev code) — on
        // `linux_ptt_device` (default: first readable event device).
        let configured = Settings.get("linux_ptt_device")?.string ?? ""
        var combo: (key: UInt32, mods: UInt32)?
        let comboRaw = Settings.get("linux_ptt_combo")?.string
            ?? ""
        if !comboRaw.trimmingCharacters(in: .whitespaces).isEmpty {
            combo = LinuxPTTMonitor.parseCombo(comboRaw)
        } else if let raw = Settings.get("linux_ptt_keycode")?.string,
                  let code = UInt32(raw.trimmingCharacters(in: .whitespaces)) {
            combo = (code, 0)
        }
        if let combo {
            let device: String? = configured.isEmpty
                ? LinuxPTTMonitor.defaultDevice()
                : Optional(configured)
            if let device {
                let ptt = LinuxPTTMonitor(devicePath: device, keyCode: combo.key,
                                          modifiers: combo.mods,
                                          onStart: { engine.startDictation() },
                                          onStop: { engine.stopDictation() })
                if ptt.start() {
                    // The scan runs in a background thread; the actual
                    // reading fd is settled ~10-20 s later.
                    TrnscrbLog.shared.info(
                        "Daemon: evdev PTT armed on \(device), "
                        + "key \(combo.key) mods 0x\(String(combo.mods, radix: 16)) "
                        + "(scan in progress)")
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
        let subscribers = Subscribers()
        // Broadcast to every subscribed connection: the shell, the CLI and
        // the MCP server may hold connections at the same time, and a
        // per-connection handler cannot see the others' state.
        engine.onStateChange = { state in
            subscribers.forEachSubscribed { $0.sendState(state) }
        }

        let bootstrap = ServerBootstrap(group: group)
            .serverChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelInitializer { channel in
                // One fresh handler per connection: a NIO handler belongs to
                // exactly one pipeline, so a shared instance would be
                // re-parented to whichever client connected last, silently
                // deafening the earlier ones.
                channel.pipeline.addHandler(
                    DaemonHandler(engine: engine, socketPath: socketPath,
                                  subscribers: subscribers))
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

/// Lock-protected registry of connected client handlers. Registration runs on
/// the event loop; `forEachSubscribed` runs on the engine's queue, so both
/// sides take the lock. Writes to client channels are thread-safe in NIO.
final class Subscribers: @unchecked Sendable {
    private let lock = NSLock()
    private var handlers: [DaemonHandler] = []
    private var subscribed: Set<ObjectIdentifier> = []

    func add(_ handler: DaemonHandler) {
        lock.lock()
        handlers.append(handler)
        lock.unlock()
    }

    func remove(_ handler: DaemonHandler) {
        lock.lock()
        let id = ObjectIdentifier(handler)
        handlers.removeAll { $0 === handler }
        subscribed.remove(id)
        lock.unlock()
    }

    func markSubscribed(_ handler: DaemonHandler) {
        lock.lock()
        subscribed.insert(ObjectIdentifier(handler))
        lock.unlock()
    }

    func forEachSubscribed(_ body: (DaemonHandler) -> Void) {
        lock.lock()
        let snapshot = handlers.filter { subscribed.contains(ObjectIdentifier($0)) }
        lock.unlock()
        for handler in snapshot { body(handler) }
    }
}

/// One handler per connection: line-delimited JSON in, JSON out.
final class DaemonHandler: ChannelInboundHandler, @unchecked Sendable {
    typealias InboundIn = ByteBuffer
    typealias OutboundOut = ByteBuffer

    private let engine: SessionEngine
    private let socketPath: String
    private let subscribers: Subscribers
    private var buffer = ByteBufferAllocator().buffer(capacity: 4096)

    init(engine: SessionEngine, socketPath: String, subscribers: Subscribers) {
        self.engine = engine
        self.socketPath = socketPath
        self.subscribers = subscribers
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
            subscribers.markSubscribed(self)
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

    func sendState(_ state: SessionState) {
        send(["event": "state", "state": state.rawValue])
    }

    private var _channel: Channel?

    func channelActive(context: ChannelHandlerContext) {
        _channel = context.channel
        subscribers.add(self)
        context.fireChannelActive()
    }

    func channelInactive(context: ChannelHandlerContext) {
        subscribers.remove(self)
        context.fireChannelInactive()
    }
}
