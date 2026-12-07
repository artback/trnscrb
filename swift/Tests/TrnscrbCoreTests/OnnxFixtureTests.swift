import Foundation
import TrnscrbCore
import XCTest

/// FFI tests for the ONNX Runtime bridge (TrnscrbONNX).
///
/// Two tiny deterministic models (swift/Scripts/fixtures/gen_onnx_fixtures.py)
/// exercise the bridge end-to-end: the tokenized `embed` path (sentence-
/// transformers-style int64 ids + int32 mask in, float32 vector out) and the
/// generic `run` path (named float32 input, multiple outputs with shapes).
/// Values compare with a tolerance — ORT's kernels may use a different
/// reduction order than the generator's explicit float32 accumulation.
/// When libonnxruntime is not discoverable (set TRNSCRB_ONNXRUNTIME_LIB to
/// the runtime's path, e.g. the pip wheel's .so), the tests skip cleanly.
final class OnnxFixtureTests: XCTestCase {
    private static let tolerance: Float = 1e-4

    private static func fixtureURL(_ named: String, _ ext: String) throws -> URL {
        guard
            let url = Bundle.module.url(
                forResource: named, withExtension: ext, subdirectory: "Fixtures")
        else {
            throw XCTSkip(
                "fixture \(named) missing — run swift/Scripts/fixtures/gen_onnx_fixtures.py")
        }
        return url
    }

    private static func loadSession(_ named: String) throws -> ONNXSession {
        let url = try fixtureURL(named, "onnx")
        do {
            return try ONNXSession(modelPath: url.path)
        } catch TranscriberError.unavailable(let msg) {
            // Runtime library missing = clean skip. A different unavailable
            // error in an environment that has the runtime is a real failure.
            if msg.contains("library not found") || msg.contains("OrtGetApiBase") {
                throw XCTSkip("onnxruntime unavailable: \(msg)")
            }
            throw LoadError(detail: msg)
        }
    }

    private struct LoadError: Error {
        let detail: String
    }

    private static func json(_ named: String) throws -> [String: Any] {
        let url = try fixtureURL(named, "json")
        guard let data = try? Data(contentsOf: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw XCTSkip("fixture \(named) unreadable")
        }
        return obj
    }

    private static func matrix(_ any: Any?, as type: Float.Type = Float.self) -> [Float] {
        guard let nested = any as? [[Double]] else {
            return []
        }
        return nested.flatMap { row in row.map { Float($0) } }
    }

    private static func ints(_ any: Any?) -> [Int] {
        guard let nested = any as? [[Int]] else {
            return []
        }
        return nested.flatMap { $0 }
    }

    private static func compare(_ got: [Float], _ expected: [Float], label: String) throws {
        XCTAssertEqual(got.count, expected.count, "count mismatch for \(label)")
        let n = min(got.count, expected.count)
        for i in 0..<n {
            XCTAssertEqual(
                got[i], expected[i], accuracy: Self.tolerance,
                "\(label)[\(i)]")
        }
    }

    /// The tokenized embedding contract: int64 input_ids + int32
    /// attention_mask in, a mask-weighted embedding vector out.
    func testEmbedPathMatchesFixture() throws {
        let session = try Self.loadSession("onnx_embed_model")
        XCTAssertEqual(session.outputDim, 4, "static output dim")

        let fix = try Self.json("onnx_embed")
        let ids = Self.ints(fix["inputIds"]).map { Int64($0) }
        let mask = Self.ints(fix["attentionMask"]).map { Int32($0) }
        let expected = Self.matrix(fix["expected"])
        XCTAssertEqual(mask.count, ids.count, "mask/ids length")

        let out = try session.embed(inputIds: ids, attentionMask: mask)
        try Self.compare(out, expected, label: "embed")
    }

    /// The generic run path: one named float32 input, two outputs returned
    /// with names and shapes.
    func testRunPathMatchesFixture() throws {
        let session = try Self.loadSession("onnx_run_model")

        let fix = try Self.json("onnx_run")
        let x = Self.matrix(fix["x"])
        let expectedY = Self.matrix(fix["expectedY"])
        let expectedZ = Self.matrix(fix["expectedZ"])

        let outputs = try session.run(inputs: [OnnxTensor(name: "x", data: .float32(x), shape: [2, 8])])
        XCTAssertEqual(outputs.count, 2, "graph output count")

        let byName = Dictionary(uniqueKeysWithValues: outputs.map { ($0.name, $0) })
        guard let y = byName["y"], let z = byName["z"] else {
            XCTFail("expected outputs named y and z, got \(outputs.map { $0.name })")
            return
        }
        XCTAssertEqual(y.shape, [2, 4], "y shape")
        XCTAssertEqual(z.shape, [2, 8], "z shape")
        guard case .float32(let yValues) = y.data, case .float32(let zValues) = z.data else {
            XCTFail("y and z must be float32")
            return
        }
        try Self.compare(yValues, expectedY, label: "y")
        try Self.compare(zValues, expectedZ, label: "z")
    }

    /// A load with a bad model path fails with a descriptive error, and
    /// last_error is non-nil afterwards (the Swift facade surfaces it).
    func testBadModelPathReportsError() throws {
        do {
            _ = try ONNXSession(modelPath: "/nonexistent/trnscrb-model.onnx")
            XCTFail("expected the load to throw")
            return
        } catch TranscriberError.unavailable(let msg) {
            // Runtime missing → "library not found"; present → ORT's error.
            XCTAssertFalse(msg.isEmpty)
        }
    }
}