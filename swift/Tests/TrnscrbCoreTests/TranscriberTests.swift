import Foundation
import TrnscrbCore
import XCTest

/// Pins the C↔Swift boundary of the FFI backends. Against the package's
/// stub C targets these tests assert the graceful "not built" path; when the
/// release builds swap in the real C implementations, the same error-mapping
/// and ownership rules apply.
final class TranscriberTests: XCTestCase {
    func testCT2StubLoadReportsNotBuilt() {
        let t = CT2Transcriber()
        do {
            try t.load(modelPath: "/nonexistent/whisper", device: "cpu")
            XCTFail("expected the stub load to throw")
        } catch TranscriberError.unavailable(let msg) {
            XCTAssertTrue(msg.contains("not built"), "unexpected message: \(msg)")
        } catch {
            XCTFail("unexpected error type: \(error)")
        }
    }

    func testCT2TranscribeWithoutLoad() {
        let t = CT2Transcriber()
        do {
            _ = try t.transcribe(
                wavPath: "/tmp/x.wav", sampleRate: 16000, beamSize: 1,
                language: nil, initialPrompt: nil)
            XCTFail("expected an error before load")
        } catch TranscriberError.unavailable(let msg) {
            XCTAssertEqual(msg, "model not loaded")
        } catch {
            XCTFail("unexpected error type: \(error)")
        }
    }

    func testONNXStubLoadReportsNotBuilt() {
        do {
            _ = try ONNXSession(modelPath: "/nonexistent/model.onnx")
            XCTFail("expected the stub load to throw")
        } catch TranscriberError.unavailable(let msg) {
            XCTAssertTrue(msg.contains("not built"), "unexpected message: \(msg)")
        } catch {
            XCTFail("unexpected error type: \(error)")
        }
    }

    func testNoopDiarizerUnavailable() {
        let d = NoopDiarizer()
        XCTAssertFalse(d.isAvailable)
        do {
            _ = try d.diarize(wavPath: "/tmp/x.wav")
            XCTFail("expected the noop diarizer to throw")
        } catch TranscriberError.unavailable(let msg) {
            XCTAssertTrue(msg.contains("not built"), "unexpected message: \(msg)")
        } catch {
            XCTFail("unexpected error type: \(error)")
        }
    }

    func testMockTranscriberFlow() throws {
        var m = MockTranscriber(
            segments: [
                ASRSegment(start: 0.0, end: 2.5, text: "hello"),
                ASRSegment(start: 2.5, end: 4.0, text: " world"),
            ],
            language: "en"
        )
        try m.load(modelPath: "mock-model", device: "cpu")
        XCTAssertEqual(m.loadedModel, "mock-model")
        XCTAssertEqual(m.device, "cpu")
        let r = try m.transcribe(
            wavPath: "/tmp/x.wav", sampleRate: 16000, beamSize: 1,
            language: nil, initialPrompt: nil)
        XCTAssertEqual(r.segments.count, 2)
        XCTAssertEqual(r.segments[0].text, "hello")
        XCTAssertEqual(r.language, "en")
        m.unload()
        XCTAssertNil(m.loadedModel)
    }

    func testMockTranscriberError() {
        let m = MockTranscriber(transcribeError: .transcribeFailed("boom"))
        do {
            _ = try m.transcribe(
                wavPath: "/tmp/x.wav", sampleRate: 16000, beamSize: 1,
                language: nil, initialPrompt: nil)
            XCTFail("expected the injected error")
        } catch TranscriberError.transcribeFailed(let msg) {
            XCTAssertEqual(msg, "boom")
        } catch {
            XCTFail("unexpected error type: \(error)")
        }
    }
}