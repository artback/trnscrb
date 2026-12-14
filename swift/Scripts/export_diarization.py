#!/usr/bin/env python3
"""Export the pyannote diarization models to ONNX for the Swift app.

The Swift diarizer runs segmentation + embedding through ONNXRuntime and
clusters in Swift. This produces the two graphs it needs:

  segmentation.onnx  waveform [1,1,160000] (10 s @16k) -> [1,589,7] powerset
  embedding.onnx     waveform [1,1,T]                  -> [1,256] speaker vector

Both come from the cached `pyannote/speaker-diarization-community-1` pipeline,
so no gated download is needed (HF_HUB_OFFLINE is set below).

Usage:
    python swift/Scripts/export_diarization.py [--out DIR] [--self-test]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PIPELINE = "pyannote/speaker-diarization-community-1"
SEGMENT_SECONDS = 10.0
SEGMENT_SAMPLES = int(16_000 * SEGMENT_SECONDS)
EMBED_SAMPLES = 48_000  # 3 s speaker-embedding window


def kaldi_fbank(waveform, sr=16000, n_mels=80, frame_ms=25, shift_ms=10,
                low=20.0, high=8000.0):
    """Kaldi-style log-mel fbank in traceable torch ops.

    torchaudio's compliance.kaldi.fbank asserts on tensor shapes, which the
    ONNX tracer cannot record, so this mirrors it: DC removal, pre-emphasis,
    Hamming window, power spectrum, triangular mel banks, mean-centred log.
    """
    import torch

    frame = int(sr * frame_ms / 1000)
    shift = int(sr * shift_ms / 1000)
    n_fft = 1 << (frame - 1).bit_length()

    signal = waveform * 32768.0
    frames = signal.unfold(1, frame, shift)
    frames = frames - frames.mean(-1, keepdim=True)
    pre = torch.cat(
        [frames[:, :, :1], frames[:, :, 1:] - 0.97 * frames[:, :, :-1]], dim=2)

    idx = torch.arange(frame, dtype=torch.float32)
    window = 0.54 - 0.46 * torch.cos(2 * torch.pi * idx / (frame - 1))
    windowed = pre * window
    # rfft is not exportable to ONNX, so do the DFT as two matmuls against
    # fixed cosine/sine bases (frame count is dynamic, the transform is not).
    if windowed.shape[-1] < n_fft:
        windowed = torch.nn.functional.pad(windowed, (0, n_fft - windowed.shape[-1]))
    n = torch.arange(n_fft, dtype=torch.float32)
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float32)
    angle = 2 * torch.pi * torch.outer(k, n) / n_fft
    real = windowed @ torch.cos(angle).T
    imag = windowed @ torch.sin(angle).T
    power = real ** 2 + imag ** 2

    freqs = torch.linspace(0, sr / 2, power.shape[-1])
    mel = lambda f: 1127.0 * torch.log1p(f / 700.0)
    points = torch.linspace(
        mel(torch.tensor(low)), mel(torch.tensor(high)), n_mels + 2)
    hz = 700.0 * (torch.exp(points / 1127.0) - 1)

    banks = torch.zeros(n_mels, freqs.shape[0])
    for m in range(n_mels):
        lo, centre, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - lo) / (centre - lo)
        down = (hi - freqs) / (hi - centre)
        banks[m] = torch.clamp(torch.minimum(up, down), min=0)

    features = torch.log(torch.clamp(power @ banks.T, min=1e-10))
    return features - features.mean(dim=1, keepdim=True)


def export(out_dir: Path) -> None:
    import torch
    from pyannote.audio import Pipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline.from_pretrained(PIPELINE)

    segmentation = pipeline._segmentation.model.eval()
    embedding = pipeline._embedding.model_.eval()

    class SegWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, waveforms):
            return self.model(waveforms)

    class EmbWrapper(torch.nn.Module):
        """waveform (batch, 1, samples) -> speaker embedding (batch, 256)."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, waveforms):
            features = kaldi_fbank(waveforms.squeeze(1))
            out = self.model.resnet(features)
            # WeSpeaker returns (logits, embedding) — take the embedding.
            return out[1] if isinstance(out, tuple) else out

    seg_path = out_dir / "segmentation.onnx"
    emb_path = out_dir / "embedding.onnx"

    with torch.no_grad():
        torch.onnx.export(
            SegWrapper(segmentation),
            torch.zeros(1, 1, SEGMENT_SAMPLES),
            str(seg_path),
            input_names=["waveforms"],
            output_names=["powerset"],
            dynamic_axes={"waveforms": {0: "batch"}, "powerset": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        # Fixed 3 s window: framing is a static-shape unfold, which the
        # tracer cannot record for a dynamic sample axis. Callers crop/pad.
        torch.onnx.export(
            EmbWrapper(embedding),
            torch.zeros(1, 1, EMBED_SAMPLES),
            str(emb_path),
            input_names=["waveforms"],
            output_names=["embedding"],
            dynamic_axes={"waveforms": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    print(f"  wrote {seg_path} ({seg_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  wrote {emb_path} ({emb_path.stat().st_size / 1e6:.1f} MB)")


def self_test(out_dir: Path, wav: Path | None) -> None:
    """Compare ONNX output against the torch models on a real waveform."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(PIPELINE)
    segmentation = pipeline._segmentation.model.eval()
    embedding = pipeline._embedding.model_.eval()

    if wav is None:
        audio = torch.randn(1, 1, SEGMENT_SAMPLES) * 0.01
    else:
        import torchaudio

        waveform, sr = torchaudio.load(str(wav))
        if sr != 16_000:
            waveform = torchaudio.functional.resample(waveform, sr, 16_000)
        waveform = waveform.mean(dim=0, keepdim=True).unsqueeze(0)
        audio = waveform[:, :, :SEGMENT_SAMPLES]
        if audio.shape[-1] < SEGMENT_SAMPLES:
            pad = SEGMENT_SAMPLES - audio.shape[-1]
            audio = torch.nn.functional.pad(audio, (0, pad))

    with torch.no_grad():
        seg_ref = segmentation(audio).numpy()
        emb_ref = embedding(audio[:, :, :48_000]).numpy()

    seg = ort.InferenceSession(str(out_dir / "segmentation.onnx"),
                               providers=["CPUExecutionProvider"])
    emb = ort.InferenceSession(str(out_dir / "embedding.onnx"),
                               providers=["CPUExecutionProvider"])

    seg_out = seg.run(None, {"waveforms": audio.numpy()})[0]
    emb_in = audio.numpy()[:, :, :48_000]
    emb_out = emb.run(None, {"waveforms": emb_in})[0]

    seg_err = float(np.abs(seg_out - seg_ref).max())
    emb_err = float(np.abs(emb_out - emb_ref).max())
    print(f"  segmentation: {seg_out.shape}, max |diff| = {seg_err:.2e}")
    print(f"  embedding:    {emb_out.shape}, max |diff| = {emb_err:.2e}")
    if seg_err > 1e-3 or emb_err > 1e-3:
        raise SystemExit("ONNX output diverges from torch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path,
        default=Path.home() / ".config" / "trnscrb" / "models" / "diarization")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--wav", type=Path, default=None)
    args = parser.parse_args()

    print(f"Exporting {PIPELINE} -> {args.out}")
    export(args.out)
    if args.self_test:
        print("Verifying against torch")
        self_test(args.out, args.wav)
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
