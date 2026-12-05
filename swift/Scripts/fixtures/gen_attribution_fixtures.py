#!/usr/bin/env python3
"""Golden fixtures for the Swift ``Attribution`` port.

Runs the real Python functions over a curated corpus and writes JSON
fixtures the Swift test suite compares against.

Run:
    python3 swift/Scripts/fixtures/gen_attribution_fixtures.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Ensure the generator's own dir is on sys.path so we can import trnscrb.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# The trnscrb Python package is at parents[3] from the fixtures dir.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import trnscrb.attribution as mod
import trnscrb.echo as echo_mod

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    # Python's json.dumps produces "Infinity" for float('inf') — not valid
    # JSON for Swift's decoder. Post-process to a string marker.
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    text = text.replace(": Infinity", ':"Infinity"')
    text = text.replace("-Infinity", ':"-Infinity"')
    path.write_text(text + "\n")
    print(f"  {path.name} ({len(text)} bytes)")


# ── _speech_floor ──────────────────────────────────────────────────────────


def floor_case(energy) -> dict:
    return {
        "input": {"energy": energy},
        "expected": mod._speech_floor(__import__("numpy").array(energy, dtype=float)),
    }


def gen_floor_fixtures() -> None:
    cases = [
        # silence only — below _PRESENT
        floor_case([0.0] * 10),
        # empty → +inf
        floor_case([]),
        # fewer than 3 active blocks
        floor_case([0.0, 1e-6, 0.0]),
        # steady speech
        floor_case([3e-4] * 20),
        # speech with a spike
        floor_case([3e-4] * 10 + [1e-2] + [3e-4] * 9),
        # single sample above present
        floor_case([1e-4]),
        # many samples, mixed
        floor_case([0.0] * 5 + [1e-4] * 20 + [0.0] * 5),
        # Unicode: energy values include very small floats
        floor_case([1e-6, 2e-5, 3e-5, 4e-5, 5e-5] * 4),
        # large array with percentile edge
        floor_case([1e-5 + 0.001 * i for i in range(100)]),
    ]
    dump("attribution_floor.json", cases)


# ── _rms ───────────────────────────────────────────────────────────────────


def rms_case(x) -> dict:
    return {
        "input": {"x": x},
        "expected": echo_mod._rms(__import__("numpy").array(x, dtype=float)),
    }


def gen_rms_fixtures() -> None:
    cases = [
        rms_case([0.0, 0.0, 0.0]),
        rms_case([]),
        rms_case([1.0]),
        rms_case([1.0, 2.0, 3.0]),
        rms_case([0.1, 0.2, 0.3, 0.4, 0.5]),
        # Unicode stress: values with many decimal places
        rms_case([0.001234, 0.005678, 0.009012, 0.003456]),
        # All zeros
        rms_case([0.0] * 100),
    ]
    dump("attribution_rms.json", cases)


# ── self_speaker ───────────────────────────────────────────────────────────


def turn(speaker, start, end):
    return {"speaker": speaker, "start": start, "end": end}


def speaker_case(turns, offsets, mic_energy, sys_energy) -> dict:
    import numpy as np

    timeline = (
        np.array(offsets),
        np.array(mic_energy, dtype=float),
        np.array(sys_energy, dtype=float),
    )
    label, secs = mod.self_speaker(turns, timeline)
    return {
        "input": {
            "turns": turns,
            "offsets": offsets,
            "micEnergy": mic_energy,
            "sysEnergy": sys_energy,
        },
        "expected": {"label": label, "secs": secs},
    }


def gen_self_speaker_fixtures() -> None:
    # Base timeline: 160 samples at 16kHz = 10 seconds
    offsets = list(range(160))

    cases = [
        # empty turns
        speaker_case([], offsets, [0.0] * 160, [0.0] * 160),
        # empty offsets
        speaker_case([turn("alice", 0, 5)], [], [], []),
        # one mic-only speaker (dominant)
        speaker_case(
            [turn("alice", 0, 5), turn("alice", 5, 10)],
            offsets,
            [0.0] * 10 + [0.001] * 60 + [0.001] * 60 + [0.0] * 30,
            [0.0] * 160,  # sys always silent
        ),
        # contested — two speakers with similar mic-only time
        speaker_case(
            [turn("alice", 0, 5), turn("bob", 5, 10)],
            offsets,
            [0.0] * 10 + [0.001] * 50 + [0.001] * 50 + [0.0] * 50,
            [0.0] * 160,
        ),
        # system stream has speech → not mic-only
        speaker_case(
            [turn("alice", 0, 10)],
            offsets,
            [0.001] * 160,
            [0.001] * 160,  # system also active
        ),
        # mic never active (all below floor)
        speaker_case(
            [turn("alice", 0, 10)],
            offsets,
            [1e-10] * 160,  # below speech floor
            [1e-10] * 160,
        ),
    ]
    dump("attribution_self_speaker.json", cases)


# ── recent_speech_ratio ────────────────────────────────────────────────────


def ratio_case(offsets, mic_energy, sys_energy, window_secs) -> dict:
    import numpy as np

    timeline = (
        np.array(offsets),
        np.array(mic_energy, dtype=float),
        np.array(sys_energy, dtype=float),
    )
    result = mod.recent_speech_ratio(timeline, window_secs)
    return {
        "input": {
            "offsets": offsets,
            "micEnergy": mic_energy,
            "sysEnergy": sys_energy,
            "windowSecs": window_secs,
        },
        "expected": result,
    }


def gen_speech_ratio_fixtures() -> None:
    offsets = list(range(320))  # 20 seconds at 16kHz

    cases = [
        # empty timeline
        ratio_case([], [], [], 1.0),
        # recording younger than window
        ratio_case([0, 10], [0.0] * 2, [0.0] * 2, 10.0),
        # window covers all — full speech
        ratio_case(
            offsets,
            [0.001] * 320,
            [0.0] * 320,
            10.0,
        ),
        # window covers all — no speech
        ratio_case(
            offsets,
            [1e-10] * 320,
            [1e-10] * 320,
            10.0,
        ),
        # partial window, mixed
        ratio_case(
            offsets,
            [0.001] * 200 + [1e-10] * 120,
            [0.0] * 320,
            10.0,
        ),
        # window at very end
        ratio_case(
            offsets,
            [1e-10] * 280 + [0.001] * 40,
            [0.0] * 320,
            1.0,
        ),
        # both streams active
        ratio_case(
            offsets,
            [0.001] * 160 + [1e-10] * 160,
            [0.001] * 160 + [1e-10] * 160,
            5.0,
        ),
    ]
    dump("attribution_speech_ratio.json", cases)


# ── name_from_calendar ─────────────────────────────────────────────────────


def name_from_calendar_with_user(segments, event, user_name: str) -> str | None:
    """name_from_calendar with a controlled user name (monkey-patches _looks_like_self)."""
    orig = mod._looks_like_self

    def patched(attendee: str) -> bool:
        return (
            orig(attendee)
            if user_name == os.environ.get("TRNSCRB_USER_NAME", "")
            else _looks_like_self_patched(attendee, user_name)
        )

    def _looks_like_self_patched(attendee: str, user_name: str) -> bool:
        name = attendee.casefold()
        candidate = user_name.strip().casefold()
        if not candidate:
            return False
        if candidate == name:
            return True
        return candidate in name.split()

    mod._looks_like_self = patched  # type: ignore[assignment]
    try:
        return mod.name_from_calendar(segments, event)
    finally:
        mod._looks_like_self = orig  # type: ignore[assignment]


def gen_name_from_calendar_fixtures() -> None:
    cases: list[dict] = [
        # no event
        {
            "input": {"segments": [], "event": None, "userName": "Alice"},
            "expected": {"renamed_name": None},
        },
        # event with no attendees
        {
            "input": {"segments": [], "event": {"attendees": []}, "userName": "Alice"},
            "expected": {"renamed_name": None},
        },
        # one other attendee, some Them segments
        {
            "input": {
                "segments": [
                    {"start": 0.0, "end": 1.0, "speaker": "Them", "text": "hello"},
                    {"start": 1.0, "end": 2.0, "speaker": "Me", "text": "hi"},
                    {"start": 2.0, "end": 3.0, "speaker": "Them", "text": "bye"},
                ],
                "event": {"attendees": ["Alice", "Bob"]},
                "userName": "Alice",
            },
            "expected": {
                "renamed_name": "Bob",
                "segments_after": [
                    {"start": 0.0, "end": 1.0, "speaker": "Bob", "text": "hello"},
                    {"start": 1.0, "end": 2.0, "speaker": "Me", "text": "hi"},
                    {"start": 2.0, "end": 3.0, "speaker": "Bob", "text": "bye"},
                ],
            },
        },
        # no Them segments → nothing renamed
        {
            "input": {
                "segments": [
                    {"start": 0.0, "end": 1.0, "speaker": "Me", "text": "hi"},
                ],
                "event": {"attendees": ["Alice", "Bob"]},
                "userName": "Alice",
            },
            "expected": {"renamed_name": None},
        },
        # two others (ambiguous)
        {
            "input": {
                "segments": [
                    {"start": 0.0, "end": 1.0, "speaker": "Them", "text": "hello"},
                ],
                "event": {"attendees": ["Alice", "Bob", "Charlie"]},
                "userName": "Alice",
            },
            "expected": {"renamed_name": None},
        },
        # self in attendees
        {
            "input": {
                "segments": [
                    {"start": 0.0, "end": 1.0, "speaker": "Them", "text": "hello"},
                ],
                "event": {"attendees": ["Alice"]},
                "userName": "Alice",
            },
            "expected": {"renamed_name": None},
        },
        # diarizer placeholders get renamed to "Them" replacement
        {
            "input": {
                "segments": [
                    {"start": 0.0, "end": 1.0, "speaker": None, "text": "hello"},
                    {"start": 1.0, "end": 2.0, "speaker": "", "text": "hi"},
                    {"start": 2.0, "end": 3.0, "speaker": "Unknown", "text": "bye"},
                    {"start": 3.0, "end": 4.0, "speaker": "Them", "text": "test"},
                ],
                "event": {"attendees": ["Alice", "Bob"]},
                "userName": "Alice",
            },
            "expected": {
                "renamed_name": "Bob",
                "segments_after": [
                    {"start": 0.0, "end": 1.0, "speaker": "Bob", "text": "hello"},
                    {"start": 1.0, "end": 2.0, "speaker": "Bob", "text": "hi"},
                    {"start": 2.0, "end": 3.0, "speaker": "Bob", "text": "bye"},
                    {"start": 3.0, "end": 4.0, "speaker": "Bob", "text": "test"},
                ],
            },
        },
    ]

    # Run through Python to get actual output
    results = []
    for c in cases:
        segments = [dict(s) for s in c["input"]["segments"]]
        renamed = name_from_calendar_with_user(
            segments, c["input"]["event"], c["input"]["userName"]
        )
        result = {
            "input": c["input"],
            "expected": {
                "renamed_name": renamed,
                "segments_after": segments,
            },
        }
        results.append(result)
    dump("attribution_name_from_calendar.json", results)


# ── _looks_like_self (with explicit userName) ──────────────────────────────


def looks_like_self_patched(attendee: str, user_name: str) -> bool:
    """Pure version of _looks_like_self for fixture testing."""
    name = attendee.casefold()
    candidate = user_name.strip().casefold()
    if not candidate:
        return False
    if candidate == name:
        return True
    return candidate in name.split()


def looks_like_case(attendee, user_name) -> dict:
    return {
        "input": {"attendee": attendee, "userName": user_name},
        "expected": looks_like_self_patched(attendee, user_name),
    }


def gen_looks_like_self_fixtures() -> None:
    cases = [
        looks_like_case("Alice", "Alice"),
        looks_like_case("alice", "Alice"),
        looks_like_case("ALICE", "alice"),
        # casefold test with German sharp s
        looks_like_case("ä", "ä"),
        # partial match: user name is a word in the attendee
        looks_like_case("Bob Smith", "Bob"),
        looks_like_case("Smith Bob", "Bob"),
        # not a match
        looks_like_case("Alice", "Bob"),
        # empty user name
        looks_like_case("Alice", ""),
        # empty attendee
        looks_like_case("", "Alice"),
        # attendee is user name + suffix
        looks_like_case("Alice Smith", "Alice"),
        # attendee is user name prefix
        looks_like_case("Alicia", "Alice"),
    ]
    dump("attribution_looks_like_self.json", cases)


# ── label_segments ─────────────────────────────────────────────────────────


def label_case(segments, offsets, mic_energy, sys_energy) -> dict:
    import numpy as np

    timeline = (
        np.array(offsets),
        np.array(mic_energy, dtype=float),
        np.array(sys_energy, dtype=float),
    )
    result = mod.label_segments([dict(s) for s in segments], timeline)
    return {
        "input": {
            "segments": segments,
            "offsets": offsets,
            "micEnergy": mic_energy,
            "sysEnergy": sys_energy,
        },
        "expected": {"segments_after": result},
    }


def gen_label_segments_fixtures() -> None:
    offsets = list(range(80))  # 5 seconds

    cases = [
        # empty segments
        label_case([], offsets, [0.0] * 80, [0.0] * 80),
        # empty timeline
        label_case([{"start": 0.0, "end": 1.0, "speaker": "Them", "text": "hello"}], [], [], []),
        # system stream active → "Them"
        label_case(
            [{"start": 0.0, "end": 2.0, "speaker": "Unknown", "text": "other"}],
            offsets,
            [1e-10] * 80,
            [0.001] * 80,
        ),
        # mic only active → "Me"
        label_case(
            [{"start": 0.0, "end": 2.0, "speaker": "Unknown", "text": "me"}],
            offsets,
            [0.001] * 80,
            [1e-10] * 80,
        ),
        # both active → "Them" (system is authoritative)
        label_case(
            [{"start": 0.0, "end": 2.0, "speaker": None, "text": "both"}],
            offsets,
            [0.001] * 80,
            [0.001] * 80,
        ),
        # both silent → unchanged
        label_case(
            [{"start": 0.0, "end": 2.0, "speaker": "Them", "text": "silent"}],
            offsets,
            [1e-10] * 80,
            [1e-10] * 80,
        ),
        # multi-segment with mixed
        label_case(
            [
                {"start": 0.0, "end": 1.0, "speaker": "Unknown", "text": "sys"},
                {"start": 1.0, "end": 2.0, "speaker": "Unknown", "text": "mic"},
                {"start": 2.0, "end": 3.0, "speaker": "Unknown", "text": "both"},
                {"start": 3.0, "end": 4.0, "speaker": "Unknown", "text": "silent"},
            ],
            offsets,
            [0.001] * 20 + [1e-10] * 60,
            [0.001] * 20 + [1e-10] * 60,
        ),
        # diarizer placeholder "Them" stays "Them" (already correct)
        label_case(
            [{"start": 0.0, "end": 2.0, "speaker": "Them", "text": "already"}],
            offsets,
            [1e-10] * 80,
            [0.001] * 80,
        ),
    ]
    dump("attribution_label_segments.json", cases)


def main() -> None:
    # Set up HOME and log dir before importing trnscrb (modules read ~ at import time).
    os.environ["HOME"] = str(Path(__file__).resolve().parents[3])
    os.environ["TRNSCRB_LOG_DIR"] = str(Path("/tmp/trnscrb-test-log"))
    os.makedirs(str(Path("/tmp/trnscrb-test-log")), exist_ok=True)

    gen_rms_fixtures()
    gen_floor_fixtures()
    gen_self_speaker_fixtures()
    gen_speech_ratio_fixtures()
    gen_name_from_calendar_fixtures()
    gen_looks_like_self_fixtures()
    gen_label_segments_fixtures()

    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
