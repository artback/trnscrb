#!/usr/bin/env python3
"""Golden fixtures for the Swift ``Echo`` port.

Runs the real Python ``trnscrb.echo`` over a curated corpus and writes
JSON fixtures the Swift test suite compares against.

Run:
    python3 swift/Scripts/fixtures/gen_echo_fixtures.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import trnscrb.echo as mod

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    text = text.replace(": Infinity", ':"Infinity"')
    text = text.replace(": -Infinity", ':"-Infinity"')
    text = text.replace(": NaN", ':"NaN"')
    path.write_text(text + "\n")
    print(f"  {path.name} ({len(text)} bytes)")


# ── _rms ───────────────────────────────────────────────────────────────────


def rms_case(x) -> dict:
    return {
        "input": {"x": x},
        "expected": mod._rms(np.array(x, dtype=float)),
    }


def gen_rms_fixtures() -> None:
    cases = [
        rms_case([0.0] * 10),
        rms_case([]),
        rms_case([1.0]),
        rms_case([1.0, 2.0, 3.0]),
        rms_case([0.001, 0.002, 0.003, 0.004, 0.005]),
    ]
    dump("echo_rms.json", cases)


# ── EchoScorer ─────────────────────────────────────────────────────────────


def scorer_case(
    sample_rate: int = 16_000,
    alpha: float = 0.35,
    frames: list[tuple[list[float], list[float]]] | None = None,
) -> dict:
    s = mod.EchoScorer(sample_rate=sample_rate, alpha=alpha)
    scores: list[float] = []
    for mic, system in frames or []:
        m = np.array(mic, dtype=np.float32)
        sy = np.array(system, dtype=np.float32)
        result = s.update(mic=m, system=sy)
        scores.append(float(result))
    return {
        "input": {
            "sampleRate": sample_rate,
            "alpha": alpha,
            "frames": [{"mic": f[0], "system": f[1]} for f in (frames or [])],
        },
        "expected": {"scores": scores, "finalScore": s.score},
    }


def gen_scorer_fixtures() -> None:
    cases: list[dict] = []

    # --- empty update (no frames) ---
    cases.append(scorer_case(frames=[]))

    # --- blocks too short (below decimation factor) ---
    # factor = 16000/8000 = 2, so blocks < 2 are ignored
    cases.append(
        scorer_case(
            frames=[([0.0], [0.0]), ([0.5], [0.5]), ([-1.0], [1.0])],
        )
    )

    # --- warmup: need cap = WINDOW + MAX_LAG = 12000 frames after decimation ---
    # With factor=2, need 12000 * 2 = 24000 samples per stream.
    # Let's use short blocks and count up.
    n_frames = 6400  # each frame 2 samples at capture rate → 1 sample at target
    warmup_mic = [0.0] * (n_frames * 2)
    warmup_sys = [0.0] * (n_frames * 2)
    cases.append(
        scorer_case(
            frames=[
                (warmup_mic, warmup_sys),
            ]
        )
    )

    # --- clean audio: mic ≠ system, no echo → score near 0 ---
    short_mic = [0.1 * (i % 5) - 0.2 for i in range(32)]
    short_sys = [0.05 * ((i + 3) % 7) - 0.15 for i in range(32)]
    cases.append(
        scorer_case(
            frames=[
                (short_mic, short_sys),
                (short_mic, short_sys),
                (short_mic, short_sys),
            ]
        )
    )

    # --- echo present: system audio recorded in mic with delay ---
    # Create a system signal, and a mic signal that copies it with a 50-sample lag
    system_sig = [0.5 * (0.9**i) * np.sin(2 * np.pi * 0.01 * i) for i in range(256)]
    mic_echo = [0.0] * 64 + system_sig  # delay of 64 samples
    echo_mic = mic_echo + [0.0] * (256 - len(mic_echo) + 64)
    echo_sys = system_sig + [0.0] * (len(echo_mic) - len(system_sig))
    cases.append(
        scorer_case(
            frames=[
                (echo_mic[:256], echo_sys[:256]),
                (echo_mic[256:512], echo_sys[256:512]),
                (echo_mic[512:768], echo_sys[512:768]),
            ]
        )
    )

    # --- silent: both streams quiet → score decays to 0 ---
    cases.append(
        scorer_case(
            frames=[
                ([0.0001] * 32, [0.0001] * 32),
                ([0.0001] * 32, [0.0001] * 32),
                ([0.0001] * 32, [0.0001] * 32),
            ]
        )
    )

    dump("echo_scorer.json", cases)


# ── confident ───────────────────────────────────────────────────────────────


def confident_case(history, threshold=0.5, hysteresis=0.10) -> dict:
    return {
        "input": {
            "history": history,
            "threshold": threshold,
            "hysteresis": hysteresis,
        },
        "expected": mod.confident(history, threshold=threshold, hysteresis=hysteresis),
    }


def gen_confident_fixtures() -> None:
    cases = [
        # empty history → armed=False
        confident_case([]),
        # all below threshold
        confident_case([0.1, 0.2, 0.3]),
        # above threshold → armed
        confident_case([0.6, 0.7, 0.8]),
        # above then below → armed persists (hysteresis)
        confident_case([0.6, 0.55, 0.52]),
        # above then below floor → disarmed
        confident_case([0.6, 0.3, 0.4]),
        # hysteresis band: just above threshold, dip slightly, then above
        confident_case([0.51, 0.42, 0.51]),
        # hysteresis band: just above threshold, dip to floor → disarmed
        confident_case([0.51, 0.40, 0.51]),
        # exact boundary: score == threshold
        confident_case([0.5], threshold=0.5),
        # exact boundary: score == threshold - hysteresis
        confident_case([0.4], threshold=0.5),
        # custom threshold and hysteresis
        confident_case([0.8, 0.6, 0.7], threshold=0.75, hysteresis=0.05),
        # custom: above threshold, below floor, then above → disarmed
        confident_case([0.9, 0.5, 0.9], threshold=0.75, hysteresis=0.05),
        # Unicode stress: many floats
        confident_case([0.6] * 100 + [0.4] * 100 + [0.6] * 100),
        # Mixed: many small values then one large
        confident_case([0.05] * 9 + [0.9, 0.05]),
    ]
    dump("echo_confident.json", cases)


def main() -> None:
    os.environ["HOME"] = str(Path(__file__).resolve().parents[3])
    os.environ["TRNSCRB_LOG_DIR"] = str(Path("/tmp/trnscrb-test-log"))

    gen_rms_fixtures()
    gen_scorer_fixtures()
    gen_confident_fixtures()

    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
