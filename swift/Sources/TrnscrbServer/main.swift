// trnscrb-server: headless HTTP server with REST + MCP endpoints
// Runs on macOS + Linux. No AppKit required.

import Foundation
import NIOCore
import NIOPosix
import NIOHTTP1
import TrnscrbCore
import TrnscrbCT2
import TrnscrbONNX

// MARK: - Config

struct Config {
    var host: String = "127.0.0.1"
    var port: Int = 8765
    var token: String?
    var notesDir: URL?
}

func parseConfig(_ args: [String]) -> Config {
    var cfg = Config()
    var i = 0
    while i < args.count {
        switch args[i] {
        case "--host":
            i += 1; cfg.host = i < args.count ? args[i] : cfg.host
        case "--port":
            i += 1; cfg.port = i < args.count ? Int(args[i]) ?? cfg.port : cfg.port
        case "--token":
            i += 1; cfg.token = i < args.count ? args[i] : nil
        case "--notes":
            i += 1
            if i < args.count { cfg.notesDir = URL(fileURLWithPath: args[i]) }
        case "--help":
            print("Usage: trnscrb-server [--host ADDR] [--port N] [--token TOKEN] [--notes DIR]")
            exit(0)
        default: break
        }
        i += 1
    }
    // Containers carry the token in the environment (the Nomad job sets it);
    // an explicit --token still wins.
    if cfg.token == nil,
       let envToken = ProcessInfo.processInfo.environment["TRNSCRB_SERVER_TOKEN"],
       !envToken.isEmpty {
        cfg.token = envToken
    }
    return cfg
}

// MARK: - Helpers

func storagePaths(_ cfg: Config = Config()) -> TrnscrbCore.StoragePaths {
    if let notes = cfg.notesDir {
        return TrnscrbCore.StoragePaths(notesDir: notes,
                                        configDir: TrnscrbCore.StoragePaths.standard.configDir)
    }
    return TrnscrbCore.StoragePaths.standard
}

func aCtx(_ paths: TrnscrbCore.StoragePaths) -> TrnscrbCore.ActionItemsContext {
    TrnscrbCore.ActionItemsContext.standard(paths: paths)
}

// MARK: - Loopback Meet control (Safari + any browser)

/// Quiet notifier: the headless server must not spawn `osascript` /
/// `notify-send` (TCC prompts could block an engine queue, and the /meet
/// page surfaces state to the user anyway).
private struct QuietNotifier: TrnscrbCore.Notifier {
    func notify(title: String, body: String) {}
}

/// Owns the server-side meeting session for the loopback Meet-control page.
/// A browser (Safari has no native messaging, but this works for any browser)
/// POSTs start/stop over 127.0.0.1; the engine records *system audio* on this
/// machine and writes the transcript to the normal Trnscrb store — exactly
/// what the native-messaging host does, minus the browser-to-host channel.
/// One instance per server process, shared by every connection; the
/// `SessionEngine` is internally locked, so it is safe to drive from NIO
/// event-loop threads.
final class MeetingController: @unchecked Sendable {
    private let engine: TrnscrbCore.SessionEngine
    private let lock = NSLock()
    private var finished: (ok: Bool, path: URL?, error: String?)?

    init(paths: TrnscrbCore.StoragePaths) {
        let engine = TrnscrbCore.SessionEngine(paths: paths, notifier: QuietNotifier())
        // Capture self weakly: the controller is owned by the server process
        // (it lives as long as the server), and the engine's callback must
        // not keep a second strong path to it. The controller owns the engine.
        self.engine = engine
        engine.onMeetingFinished = { [weak self] done, url, err in
            self?.recordFinished(done, url, err)
        }
    }
    private func recordFinished(_ ok: Bool, _ path: URL?, _ error: String?) {
        lock.lock(); finished = (ok, path, error); lock.unlock()
    }

    func start(name: String?) -> Bool {
        lock.lock(); finished = nil; lock.unlock()
        return engine.startMeeting(name: name ?? "meet", source: "browser", systemAudio: true)
    }
    func stop() { engine.stopMeeting() }

    func status() -> [String: Any] {
        var out = engine.status()
        lock.lock(); let fin = finished; lock.unlock()
        if let fin {
            out["finished"] = ["ok": fin.ok, "path": fin.path?.path ?? "", "error": fin.error ?? ""]
        }
        return out
    }
}

// MARK: - JSON builder (no Codable required)

enum J {
    case obj([String: J])
    case arr([J])
    case str(String)
    case num(Int)
    case bool(Bool)
    case null

    static func dict(_ pairs: [String: J]) -> J { .obj(pairs) }
}

extension J {
    static func encode(_ j: J) -> String {
        switch j {
        case .obj(let m):
            let entries = m.map { key, value in
                "\"\(key)\": \(encode(value))"
            }
            return "{" + entries.joined(separator: ",") + "}"
        case .arr(let a):
            return "[" + a.map { encode($0) }.joined(separator: ",") + "]"
        case .str(let s): return "\"" + escape(s) + "\""
        case .num(let n): return "\(n)"
        case .bool(let b): return b ? "true" : "false"
        case .null: return "null"
        }
    }

    private static func escape(_ s: String) -> String {
        var out = ""
        for c in s {
            switch c {
            case "\\": out.append("\\\\")
            case "\"": out.append("\\\"")
            case "\n": out.append("\\n")
            case "\r": out.append("\\r")
            case "\t": out.append("\\t")
            default: out.append(c)
            }
        }
        return out
    }
}

// MARK: - NIO RequestHandler

final class RequestHandler: ChannelInboundHandler {
    typealias InboundIn = HTTPServerRequestPart
    typealias OutboundOut = HTTPServerResponsePart

    var head: HTTPRequestHead?
    var bodyBuf: ByteBuffer?
    let cfg: Config
    /// Shared across every connection so the /meet control page and the
    /// native host agree on one session. Owned by the server process.
    let meeting: MeetingController

    init(cfg: Config, meeting: MeetingController) {
        self.cfg = cfg
        self.meeting = meeting
    }

    func channelRead(context: ChannelHandlerContext, data: NIOAny) {
        let part = unwrapInboundIn(data)
        switch part {
        case .head(let h): head = h
        case .body(let b):
            var bb = bodyBuf ?? ByteBuffer()
            bb.writeBytes(b.readableBytesView)
            bodyBuf = bb
        case .end:
            guard let head = head else { return }
            handle(context, head)
        }
    }

    private func respJSON(_ ctx: ChannelHandlerContext,
                          _ status: HTTPResponseStatus,
                          _ j: J) {
        let json = J.encode(j)
        let cl = json.utf8.count
        var buf = ctx.channel.allocator.buffer(capacity: cl + 256)
        buf.writeString("HTTP/1.1 \(status.code) \(status.reasonPhrase)\r\n")
        buf.writeString("content-type: application/json\r\n")
        buf.writeString("access-control-allow-origin: *\r\n")
        buf.writeString("access-control-allow-methods: GET, POST, OPTIONS\r\n")
        buf.writeString("access-control-allow-headers: content-type, authorization\r\n")
        buf.writeString("content-length: \(cl)\r\n")
        buf.writeString("\r\n")
        buf.writeBytes(json.utf8)
        let part: HTTPServerResponsePart = .body(.byteBuffer(buf))
        ctx.write(NIOAny(part), promise: nil)
        ctx.flush()
    }

    /// Raw-body response (transcript text, matching the Python server).
    private func respText(_ ctx: ChannelHandlerContext,
                          _ status: HTTPResponseStatus,
                          _ text: String) {
        let bytes = text.utf8
        var buf = ctx.channel.allocator.buffer(capacity: bytes.count + 256)
        buf.writeString("HTTP/1.1 \(status.code) \(status.reasonPhrase)\r\n")
        buf.writeString("content-type: text/plain; charset=utf-8\r\n")
        buf.writeString("access-control-allow-origin: *\r\n")
        buf.writeString("content-length: \(bytes.count)\r\n")
        buf.writeString("\r\n")
        buf.writeBytes(bytes)
        ctx.write(NIOAny(HTTPServerResponsePart.body(.byteBuffer(buf))), promise: nil)
        ctx.flush()
    }

    /// Self-contained HTML page (the loopback Meet-control UI). Inlined so the
    /// server has no asset files to ship; served on 127.0.0.1 only.
    private func respHTML(_ ctx: ChannelHandlerContext,
                          _ status: HTTPResponseStatus,
                          _ html: String) {
        let bytes = html.utf8
        var buf = ctx.channel.allocator.buffer(capacity: bytes.count + 256)
        buf.writeString("HTTP/1.1 \(status.code) \(status.reasonPhrase)\r\n")
        buf.writeString("content-type: text/html; charset=utf-8\r\n")
        buf.writeString("access-control-allow-origin: *\r\n")
        buf.writeString("content-length: \(bytes.count)\r\n")
        buf.writeString("\r\n")
        buf.writeBytes(bytes)
        ctx.write(NIOAny(HTTPServerResponsePart.body(.byteBuffer(buf))), promise: nil)
        ctx.flush()
    }

    /// Build the /meet control page. Token is injected server-side so the
    /// page's own fetch() calls are authenticated without the user typing it.
    private func meetPage(token: String) -> String {
        let tok = token.isEmpty ? "" : token
        return """
        <!doctype html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Trnscrb — Meet control</title>
        <style>
          :root { color-scheme: dark; }
          body { font: 15px/1.5 -apple-system, system-ui, sans-serif;
                 max-width: 460px; margin: 40px auto; padding: 0 16px; color: #e6e6e6; }
          h1 { font-size: 20px; }
          .row { display: flex; gap: 12px; margin: 18px 0; }
          button { font: inherit; padding: 10px 16px; border-radius: 8px;
                   border: 1px solid #444; background: #222; color: #eee; cursor: pointer; }
          button:disabled { opacity: .5; cursor: not-allowed; }
          #rec { background: #3a1414; border-color: #a33; }
          #rec.on { background: #7a1f1f; }
          #stop { background: #14301a; border-color: #3a5; }
          #status { min-height: 24px; color: #aaa; }
          .hint { color: #888; font-size: 13px; margin-top: 24px; }
          .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                 background: #555; margin-right: 6px; vertical-align: middle; }
          .dot.on { background: #f44; box-shadow: 0 0 6px #f44; }
        </style>
        </head>
        <body>
          <h1>Trnscrb — Meet</h1>
          <p>Control a Google Meet recording on this Mac from any browser.
             Recording captures <b>system audio</b> locally; nothing joins the call.</p>
          <div class="row">
            <button id="rec"><span class="dot"></span> Record this meeting</button>
            <button id="stop" disabled>Stop</button>
          </div>
          <div id="status">Idle</div>
          <p class="hint">Loopback only (127.0.0.1). Same mechanism as the Chrome
             native-messaging extension. If the server isn't running, start it:
             <code>trnscrb serve</code>.</p>
        <script>
        (function () {
          const token = "\(tok)";
          const auth = { "Content-Type": "application/json" };
          if (token) auth["Authorization"] = "Bearer " + token;
          async function api(path, method, body) {
            const r = await fetch(path, {
              method: method || "GET",
              headers: auth,
              body: body ? JSON.stringify(body) : undefined,
            });
            return r.status === 200 ? r.json() : null;
          }
          const recBtn = document.getElementById("rec");
          const stopBtn = document.getElementById("stop");
          const status = document.getElementById("status");
          const dot = recBtn.querySelector(".dot");
          function render(state, extra) {
            const on = state === "recording" || state === "transcribing";
            dot.classList.toggle("on", on);
            recBtn.disabled = on;
            stopBtn.disabled = !on;
            recBtn.classList.toggle("on", on);
            status.textContent = (on ? "● Recording " : "Idle") + (extra || "") +
              (extra ? (state === "transcribing" ? " — transcribing…" : "") : "");
          }
          async function refresh() {
            const s = await api("/api/meeting", "GET");
            if (!s) { status.textContent = "Server not reachable — is `trnscrb serve` running?"; return; }
            render(s.state || "idle");
          }
          recBtn.onclick = async () => {
            const s = await api("/api/meeting/start", "POST", { name: "meet", source: "browser", systemAudio: true });
            render(s && s.ok ? "recording" : "error");
          };
          stopBtn.onclick = async () => { await api("/api/meeting/stop", "POST", {}); };
          setInterval(refresh, 1500);
          refresh();
        })();
        </script>
        </body>
        </html>
        """
    }

    // ── Routing ──────────────────────────────────────────────
    private func handle(_ ctx: ChannelHandlerContext, _ req: HTTPRequestHead) {
        let paths = storagePaths(cfg)
        let bodyData = bodyBuf.map { Data($0.readableBytesView) } ?? Data()

        // Auth
        if let token = cfg.token {
            guard let auth = req.headers.first(
                where: { $0.name.lowercased() == "authorization" }
            )?.value,
                  auth.hasPrefix("Bearer "),
                  auth.dropFirst(7) == token
            else {
                respJSON(ctx, .unauthorized, .dict(["error": .str("unauthorized")]))
                return
            }
        }

        // CORS
        if req.method == .OPTIONS {
            respJSON(ctx, .ok, .dict(["ok": .bool(true)]))
            return
        }

        let path = req.uri

        switch (req.method, path) {

        case (.GET, "/api/health"):
            // transcript_count is what `trnscrb remote status` prints; the
            // Python server exposed it and the Swift client reads it.
            respJSON(ctx, .ok, .dict([
                "service": .str("trnscrb-server"),
                "version": .str("1.0.0"),
                "notes_dir": .str(paths.notesDir.path),
                "transcript_count": .num(TrnscrbCore.Storage.listTranscripts(paths).count),
            ]))

        case (.GET, "/api/transcripts"):
            let items = TrnscrbCore.Storage.listTranscripts(paths)
            let arr = items.map { J.dict([
                "id": .str($0.id), "path": .str($0.path), "name": .str($0.name),
                "size": .num(Int($0.size)), "modified": .str($0.modified),
            ]) }
            respJSON(ctx, .ok, .dict(["transcripts": .arr(arr)]))

        case (.GET, let uri) where uri.hasPrefix("/api/transcript/"):
            let id = String(uri.dropFirst("/api/transcript/".count))
            guard let text = TrnscrbCore.Storage.readTranscript(id, paths: paths) else {
                respJSON(ctx, .notFound, .dict(["error": .str("not found")]))
                return
            }
            respText(ctx, .ok, text)

        case (.POST, "/api/transcript"):
            let obj = try? JSONDecoder().decode(
                [String: String].self, from: bodyData)
            if let obj {
                let name = obj["filename"] ?? obj["name"] ?? "untitled.txt"
                let content = obj["text"] ?? obj["content"] ?? ""
                let stem = name.hasSuffix(".txt") ? String(name.dropLast(4)) : name
                let url = paths.notesDir.appendingPathComponent("\(stem).txt")
                TrnscrbCore.Storage.saveTranscript(url, content, paths: paths)
                respJSON(ctx, .created, .dict([
                    "id": .str(url.lastPathComponent),
                    "path": .str(url.path),
                ]))
            } else {
                respJSON(ctx, .badRequest, .dict(["error": .str("invalid json")]))
            }

        case (.GET, "/api/action-items"):
            let actx = aCtx(paths)
            let items = TrnscrbCore.ActionItems.load(actx)
            let arr = items.map { J.dict([
                "id": .str($0.id), "text": .str($0.text), "owner": .str($0.owner),
                "status": .str($0.status), "created": .str($0.created),
                "last_seen": .str($0.last_seen), "meeting_id": .str($0.meeting_id),
                "meeting_title": .str($0.meeting_title),
                "note": .str($0.note),
                "jira": .arr($0.jira.map { .str($0) }),
                "github": .arr($0.github.map { .str($0) }),
                "done_date": .str($0.done_date),
                "done_reason": .str($0.done_reason),
            ]) }
            respJSON(ctx, .ok, .dict(["transcripts": .arr(arr)]))

        case (.POST, "/api/action-items"):
            let obj = try? JSONDecoder().decode(
                [String: String].self, from: bodyData)
            if let obj {
                let actx = aCtx(paths)
                let result = TrnscrbCore.ActionItems.add(
                    text: obj["text"] ?? "",
                    owner: obj["owner"] ?? "Me",
                    ctx: actx)
                let item: J
                if let result {
                    item = .dict([
                        "id": .str(result["id"] ?? ""),
                        "text": .str(result["text"] ?? ""),
                        "owner": .str(result["owner"] ?? ""),
                        "status": .str(result["status"] ?? ""),
                    ])
                } else {
                    item = .dict(["error": .str("failed")])
                }
                respJSON(ctx, .created, item)
            } else {
                respJSON(ctx, .badRequest, .dict(["error": .str("invalid json")]))
            }

        case (.GET, "/mcp"):
            respJSON(ctx, .ok, .dict([
                "jsonrpc": .str("2.0"),
                "result": .dict([
                    "capabilities": .dict([
                        "tools": .dict([
                            "list_transcripts": .str("List all meeting transcripts"),
                            "get_transcript": .str("Get a single transcript by ID"),
                            "search_transcripts": .str("Search transcripts by keyword"),
                            "list_action_items": .str("List tracked action items"),
                            "add_action_item": .str("Add a new action item"),
                        ]),
                        "prompts": .dict([
                            "enrich_transcript": .str("Enrich transcript with AI summary"),
                        ]),
                    ]),
                    "serverInfo": .dict([
                        "name": .str("trnscrb-server"),
                        "version": .str("1.0.0"),
                    ]),
                ]),
            ]))

        // Loopback Meet control (Safari + any browser). The page is served
        // through the same token gate as everything else; the page's own
        // fetches carry the injected Bearer token.
        case (.GET, "/meet"):
            respHTML(ctx, .ok, meetPage(token: cfg.token ?? ""))

        case (.GET, "/api/meeting"):
            let status = meeting.status()
            respJSON(ctx, .ok, .dict([
                "state": .str(status["state"] as? String ?? "idle"),
                "meeting": .str(status["meeting"] as? String ?? ""),
                "source": .str(status["source"] as? String ?? ""),
                "started_at": status["started_at"].map { .num(Int($0 as? Double ?? 0)) } ?? .null,
                "finished": (status["finished"] as? [String: Any]).map {
                    .dict([
                        "ok": .bool($0["ok"] as? Bool ?? false),
                        "path": .str($0["path"] as? String ?? ""),
                        "error": .str($0["error"] as? String ?? ""),
                    ])
                } ?? .null,
            ]))

        case (.POST, "/api/meeting/start"):
            let obj = try? JSONDecoder().decode([String: String].self, from: bodyData)
            let name = obj?["name"]
            let started = meeting.start(name: name)
            respJSON(ctx, started ? .created : .badRequest, .dict([
                "ok": .bool(started),
                "state": .str(started ? "recording" : "recording-already-active"),
            ]))

        case (.POST, "/api/meeting/stop"):
            meeting.stop()
            respJSON(ctx, .ok, .dict(["ok": .bool(true), "state": .str("stopping")]))

        default:
            respJSON(ctx, .notFound, .dict(["error": .str("not found")]))
        }
    }
}

// MARK: - Entry

@main
struct TrnscrbServerMain {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        let cfg = parseConfig(args)

        let group = MultiThreadedEventLoopGroup(numberOfThreads: 1)
        defer { try! group.syncShutdownGracefully() }

        // One controller (and thus one meeting session) per server process,
        // shared by every connection — the /meet page and any direct
        // /api/meeting callers must see the same session.
        let meeting = MeetingController(paths: storagePaths(cfg))

        let bootstrap = ServerBootstrap(group: group)
            .serverChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelInitializer { channel in
                channel.pipeline.addHandler(
                    ByteToMessageHandler(HTTPRequestDecoder()))
                    .flatMap { channel.pipeline.addHandler(HTTPResponseEncoder()) }
                    .flatMap { channel.pipeline.addHandler(RequestHandler(cfg: cfg, meeting: meeting)) }
            }

        do {
            let server = try bootstrap.bind(host: cfg.host, port: cfg.port).wait()
            let paths = storagePaths(cfg)
            print("trnscrb-server listening on \(cfg.host):\(cfg.port)")
            print("Notes directory: \(paths.notesDir.path)")
            try server.closeFuture.wait()
        } catch {
            print("Server error: \(error)")
            exit(1)
        }
    }
}