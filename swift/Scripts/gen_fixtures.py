#!/usr/bin/env python3
"""Generate golden fixtures for the Swift port.

Runs the real Python implementation over a curated corpus and writes JSON
fixtures the Swift test suite compares against, byte for byte. The Swift
port is correct for a function when every fixture case passes.

Regenerate (only when the Python implementation changes):
    python3 swift/Scripts/gen_fixtures.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ["TRNSCRB_LOG_DIR"] = tempfile.mkdtemp(prefix="trnscrb-fixtures-")
sys.path.insert(0, str(REPO))

from trnscrb import analytics, storage  # noqa: E402
from trnscrb.settings import _DEFAULTS, _deep_merge  # noqa: E402
from trnscrb.storage import (  # noqa: E402
    _fmt_time,
    clean_filler_words,
    collapse_repeats,
    format_transcript,
    readable_text,
)

OUT = Path(__file__).resolve().parents[1] / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


def iso_local(dt: datetime) -> str:
    return dt.isoformat()


def dt(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


def main() -> None:
    # ------------------------------------------------------------------ text
    texts = [
        "",
        "single word",
        "um you you you know",
        "the the the",
        "the the the the the",
        "I think I think",
        "I think I think I think",
        "I think I think I think I think",
        "you you you.",
        "you you you, you",
        "very very good",
        "very very very good",
        "I I I I I",
        "it's it's it's",
        "don't don't don't",
        "don't don't",
        "you know you know what",
        "like like like like",
        "mhm mhm mhm",
        "uhm um um",
        "Erm... you know?",
        "STRASSE strasse Strasse",
        "straße straße STRASSE",
        "äh, das ist gut",
        "Das ist, das ist ein Test",
        "café café café",
        "café café",
        "I, I, I, mean it",
        "um, uh, hello",
        ",,, ;;; ???",
        "a  b\tc   d",
        "He's here. He's here. He's here!",
        "so so so much fun",
        "there there, I told you",
        "well well well",
        "this this that that",
        "one two one two one two",
        "one two one two",
        "I'm I'm I'm done",
        "we're we're going",
        "the the.",
        "that's that's that's all",
        "a long sentence with um, uh, and euh scattered through it, the the words continue",
        "x-y-x-y",
        "Übungsübungen",
        "… … …",
        "word,word,word",
        # casefold-sensitive: identical words in different cases must collapse
        "Straße STRASSE straße",
        "straße, Straße.",
        "µ μ µ",
        "ϐ ϐ",
        "ﬁ ﬁ ﬁ",
        "Ω Ω",
    ]
    dump(
        "text_cleanup.json",
        [
            {
                "input": t,
                "expected": {
                    "clean_filler": clean_filler_words(t),
                    "collapse": collapse_repeats(t),
                    "readable": readable_text(t),
                },
            }
            for t in texts
        ],
    )

    # ------------------------------------------------------------------ times
    times = [0.0, 5.0, 59.999, 60.0, 3599, 3600, 6000.4, 100 * 60 + 5]
    dump(
        "times.json",
        [
            {
                "seconds": s,
                "mmss": _fmt_time(s),
                "duration": analytics._fmt_duration(s),
            }
            for s in times
        ],
    )

    # --------------------------------------------------------------- meeting
    segs_simple = [
        {"start": 0.0, "end": 5.0, "speaker": "Me", "text": "Hello there"},
        {"start": 5.5, "end": 12.0, "speaker": "Me", "text": "How are you doing?"},
        {"start": 13.0, "end": 20.0, "speaker": "Jane", "text": "I'm fine thanks"},
    ]
    segs_multi = [
        {"start": 0.0, "end": 4.0, "speaker": "Me", "text": "um let's start"},
        {"start": 4.5, "end": 10.0, "speaker": "Jane", "text": "the the agenda"},
        {"start": 10.5, "end": 18.0, "speaker": "Me", "text": "I think I think we ship"},
        {"start": 20.0, "end": 26.0, "speaker": "John", "text": "sounds good to me"},
        {"start": 26.5, "end": 30.0, "speaker": "Jane", "text": "I agree"},
    ]
    segs_no_speaker = [
        {"start": 0.0, "end": 5.0, "text": "no speaker here"},
        {"start": 5.0, "end": 10.0, "speaker": "", "text": "empty speaker"},
        {"start": 10.0, "end": 15.0, "speaker": "Alice", "text": "named"},
    ]
    segs_unknown_only = [
        {"start": 0.0, "end": 5.0, "text": "unknown"},
        {"start": 5.0, "end": 9.0, "speaker": "Unknown", "text": "still"},
    ]
    segs_long = [
        {"start": 0.0, "end": 2000.0, "speaker": "Me", "text": "long talk"},
        {"start": 2001.0, "end": 4100.0, "speaker": "Jane", "text": "even longer"},
    ]
    segs_empty_speaker_gap = [
        {"start": 0.0, "end": 5.0, "speaker": "Me", "text": "one"},
        {"start": 100.0, "end": 105.0, "speaker": "Me", "text": "two after a long pause"},
    ]
    segs_bad_timings = [
        {"start": 5.0, "end": 5.0, "speaker": "Me", "text": "zero length"},
        {"start": 10.0, "end": 8.0, "speaker": "Me", "text": "inverted"},
        {"start": 20.0, "end": 25.0, "speaker": "Me", "text": "real"},
    ]

    health_full = analytics.capture_health(segs_multi, 30.0, system_audio=True)
    health_mic_only = analytics.capture_health(segs_simple, 20.0, system_audio=False)
    health_silent = analytics.capture_health([], 3600.0, system_audio=True)
    health_echo = analytics.capture_health(segs_simple, 20.0, system_audio=True, echo=True)

    cases = [
        # (segments, started_at, meeting, bookmarks, health, ai_summary, kind)
        ([], dt("2026-08-05T10:02:56"), "Empty meeting", None, None, None, "meeting"),
        (segs_simple, dt("2026-08-05T10:02:56"), "Team sync", None, None, None, "meeting"),
        (
            segs_multi,
            dt("2026-08-05T10:02:56"),
            "Planning",
            None,
            health_full,
            "## Summary\n\nWe ship.",
            "meeting",
        ),
        (
            segs_multi,
            dt("2026-08-05T10:02:56"),
            "Planning",
            [
                {"at": 6.0, "label": "agenda"},
                {"at": 21.0, "label": ""},
            ],
            None,
            None,
            "meeting",
        ),
        # bookmark after the last segment
        (
            segs_simple,
            dt("2026-08-05T10:02:56"),
            "Tail mark",
            [
                {"at": 999.0, "label": "end"},
            ],
            None,
            None,
            "meeting",
        ),
        (
            segs_no_speaker,
            dt("2026-08-05T10:02:56"),
            "Missing speakers",
            None,
            None,
            None,
            "meeting",
        ),
        (
            segs_unknown_only,
            dt("2026-08-05T10:02:56"),
            "Unknown only",
            None,
            health_mic_only,
            None,
            "meeting",
        ),
        (segs_long, dt("2026-08-05T10:02:56"), "Long meeting", None, None, None, "meeting"),
        (segs_empty_speaker_gap, dt("2026-08-05T10:02:56"), "Gap", None, None, None, "meeting"),
        (segs_bad_timings, dt("2026-08-05T10:02:56"), "Bad timings", None, None, None, "meeting"),
        (segs_multi, dt("2026-08-05T10:02:56"), "Mic only", None, health_mic_only, None, "meeting"),
        ([], dt("2026-08-05T10:02:56"), "Silent", None, health_silent, None, "meeting"),
        (segs_simple, dt("2026-08-05T10:02:56"), "Echo", None, health_echo, None, "meeting"),
        # dictation kinds
        (
            [{"start": 0.0, "end": 8.0, "speaker": None, "text": "um remember to buy milk"}],
            dt("2026-08-05T18:30:00"),
            "msg",
            None,
            None,
            None,
            "message",
        ),
        (
            [
                {"start": 0.0, "end": 4.0, "text": "first"},
                {"start": 4.2, "end": 9.0, "text": "second"},
            ],
            dt("2026-08-05T18:30:00"),
            "brain",
            None,
            None,
            None,
            "brain-dump",
        ),
        (
            [{"start": 0.0, "end": 4.0, "text": "x"}, {"start": 4.5, "end": 5.0, "text": "   "}],
            dt("2026-08-05T18:30:00"),
            "brain",
            None,
            None,
            None,
            "brain-dump",
        ),
        ([], dt("2026-08-05T18:30:00"), "empty dictation", None, None, None, "message"),
        (
            [{"start": 0.0, "end": 4.0, "text": "note"}],
            dt("2026-08-05T18:30:00"),
            "quick",
            None,
            None,
            None,
            "quick-note",
        ),
    ]
    dump(
        "format_transcript.json",
        [
            {
                "input": {
                    "segments": segs,
                    "started_at": iso_local(started),
                    "meeting": meeting,
                    "bookmarks": bookmarks,
                    "health": health,
                    "ai_summary": summary,
                    "kind": kind,
                },
                "expected": format_transcript(
                    segs, started, meeting, bookmarks, health, summary, kind
                ),
            }
            for segs, started, meeting, bookmarks, health, summary, kind in cases
        ],
    )

    # --------------------------------------------------------------- analytics
    dump(
        "talk_time.json",
        [
            {"segments": segs, "expected": analytics.talk_time(segs)}
            for segs in [
                segs_simple,
                segs_multi,
                segs_no_speaker,
                segs_unknown_only,
                segs_long,
                segs_bad_timings,
                [],
            ]
        ],
    )
    dump(
        "talk_time_format.json",
        [
            {
                "stats": analytics.talk_time(segs),
                "expected": analytics.format_talk_time(analytics.talk_time(segs)),
            }
            for segs in [segs_simple, segs_multi, segs_no_speaker, segs_unknown_only, segs_long]
        ],
    )
    dump(
        "capture_health.json",
        [
            {
                "input": {"segments": segs, "recorded": rec, "system_audio": sa, "echo": echo},
                "expected": analytics.capture_health(segs, rec, sa, echo),
            }
            for segs, rec, sa, echo in [
                (segs_simple, 20.0, True, False),
                (segs_simple, 20.0, False, False),
                (segs_simple, 0.0, True, False),
                ([], 3600.0, True, False),
                (segs_simple, 20.0, True, True),
            ]
        ],
    )
    dump(
        "capture_health_format.json",
        [
            {
                "health": h,
                "expected": analytics.format_capture_health(h),
            }
            for h in [
                health_full,
                health_mic_only,
                health_silent,
                health_echo,
                analytics.capture_health([], 0.0, True),
            ]
        ],
    )

    # ------------------------------------------------------------------ storage
    dump(
        "sanitize_name.json",
        [
            {"input": n, "expected": re.sub(r"[^A-Za-z0-9_-]", "-", n)[:50]}
            for n in [
                "Team sync",
                "Google Meet — Q4 planning & review",
                "a" * 80,
                "Übungs-Abend #42",
                "  spaces   ",
                "slash/path:colon",
                "",
            ]
        ],
    )
    dump(
        "transcript_path.json",
        [
            {
                "input": {"name": n, "started_at": iso_local(dt(i))},
                "expected": storage.get_transcript_path(n, dt(i)).name,
            }
            for n, i in [
                ("Team sync", "2026-08-05T10:02:56"),
                ("Google Meet — Q4 & review", "2026-08-05T10:02:56"),
                ("a" * 80, "2026-08-05T10:02:56"),
                ("plain", "1999-01-01T00:00:00"),
            ]
        ],
    )
    # meeting_from_filename needs real files for the mtime fallback; the
    # parse cases only need the stem. Write a throwaway file for each.
    tmpdir = Path(tempfile.mkdtemp(prefix="trnscrb-mfn-"))
    mfn_cases = []
    stems = [
        "2026-08-05_10-02-56_Google-Meet",
        "2026-07-20_09-52_standup-recovered",
        "2026-07-20_09-52-33_standup-recovered",
        "2026-12-04_09-00_my meeting & friends",
        "2026-07-20_09-52_x-recovered-recovered",
        "plain-name",
    ]
    for stem in stems:
        f = tmpdir / f"{stem}.wav"
        f.write_bytes(b"RIFF")
        name, when = storage.meeting_from_filename(f)
        matched = bool(storage._AUDIO_STEM_RE.match(stem))
        mfn_cases.append(
            {
                "input": stem,
                "matched": matched,
                "expected_name": name,
                "expected_started_at": when.isoformat() if matched else None,
            }
        )
    dump("meeting_from_filename.json", mfn_cases)

    # ---------------------------------------------------------------- settings
    overrides = {
        "auto_record": False,
        "retention_audio_days": 0,
        "enrich": {"provider": "anthropic", "profiles": {"anthropic": {"api_key": "sk-test"}}},
        "obsidian_vault": "/Users/x/Vault",
        "future_key": "survives-merge",
    }
    dump(
        "settings_merge.json",
        [
            {
                "input": overrides,
                "expected": _deep_merge(_DEFAULTS, overrides),
            },
            {"input": {}, "expected": _deep_merge(_DEFAULTS, {})},
        ],
    )

    # defaults-only sanity: every scalar default the Swift side hard-codes
    dump(
        "settings_defaults.json",
        {
            "defaults": _DEFAULTS,
            "scalar_keys": sorted(k for k, v in _DEFAULTS.items() if not isinstance(v, dict)),
        },
    )

    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
