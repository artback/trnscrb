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

    init(cfg: Config) { self.cfg = cfg }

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

        let bootstrap = ServerBootstrap(group: group)
            .serverChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelOption(.socketOption(.so_reuseaddr), value: 1)
            .childChannelInitializer { channel in
                channel.pipeline.addHandler(
                    ByteToMessageHandler(HTTPRequestDecoder()))
                    .flatMap { channel.pipeline.addHandler(HTTPResponseEncoder()) }
                    .flatMap { channel.pipeline.addHandler(RequestHandler(cfg: cfg)) }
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