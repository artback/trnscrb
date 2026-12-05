#!/usr/bin/env python3
"""Golden fixtures for the Swift Health port.

Runs the real Python health functions over a curated corpus and writes JSON
fixtures the Swift test suite compares against.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

# Before importing trnscrb: point HOME at a fresh tempdir.
TMPDIR = tempfile.mkdtemp()
os.environ["HOME"] = TMPDIR
os.environ["TRNSCRB_LOG_DIR"] = TMPDIR

# Add repo root to sys.path so trnscrb is importable.
WORKTREE = Path(__file__).resolve().parents[3]  # swift/Scripts/fixtures → swift → worktree root
sys.path.insert(0, str(WORKTREE))

from trnscrb.health import (  # noqa: E402
    APP_START,
    DIARIZATION,
    LABELS,
    RUN_NOUNS,
    TRANSCRIPTION,
    VOICE_ENROLMENT,
    clear,
    describe,
    get,
    load,
    note_healthy_uptime,
    note_start,
    record_failure,
    record_ok,
    should_notify,
    unhealthy,
)

OUT = WORKTREE / "swift" / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


def now() -> datetime:
    return datetime(2025, 6, 15, 14, 30, 0)


def fake_iso(d: datetime) -> str:
    return d.isoformat(timespec="seconds")


def main() -> None:
    # Freeze the wall clock for the whole run: record_* and describe()
    # embed the record timestamp, and wall-clock fixtures would drift on
    # every regeneration (CI fixture-drift job).
    with mock.patch("trnscrb.health.datetime") as mock_dt:
        mock_dt.now = mock.Mock(return_value=now())
        mock_dt.fromisoformat = datetime.fromisoformat
        _main()


def _main() -> None:
    # ------------------------------------------------------- empty store round-trip
    # Fresh store should be empty
    _reset()
    empty = load()
    dump("health_empty_store.json", empty)

    # ------------------------------------------------------- record_ok round-trip
    _reset()
    entry = record_ok(DIARIZATION, "ok", "meeting_1")
    dump("health_record_ok.json", {"entry": entry})

    # Load and verify
    stored = get(DIARIZATION)
    dump("health_record_ok_stored.json", stored)

    # ------------------------------------------------------- record_failure
    _reset()
    entry = record_failure(DIARIZATION, Exception("model not found"), "meeting_1")
    dump("health_record_failure.json", {"entry": entry})

    # ------------------------------------------------------- describe strings
    _reset()
    # never run
    d_never = describe(DIARIZATION)

    # successful
    record_ok(DIARIZATION, "ok", "meeting_1")
    d_ok = describe(DIARIZATION)

    # failure
    record_failure(DIARIZATION, Exception("pipeline crash"), "meeting_2")
    d_fail = describe(DIARIZATION)

    # multiple failures
    record_ok(DIARIZATION, "ok", "meeting_3")
    record_failure(DIARIZATION, Exception("failed again"), "meeting_4")
    record_failure(DIARIZATION, Exception("still failing"), "meeting_5")
    d_multi = describe(DIARIZATION)

    dump(
        "health_describe.json",
        {
            "never_run": d_never,
            "after_ok": d_ok,
            "after_failure": d_fail,
            "multi_failure": d_multi,
        },
    )

    # ------------------------------------------------------- should_notify matrix
    notify_cases = [
        {"failures": 0},
        {"failures": 1},
        {"failures": 2},
        {"failures": 3},
        {"failures": 4},
        {"failures": 5},
        {"failures": 6},
        {"failures": 9},
        {"failures": 10},
        {"failures": 15},
        {"failures": 100},
    ]
    notify_results = []
    for case in notify_cases:
        notify_results.append(
            {
                "input": case,
                "should_notify": should_notify(case),
            }
        )
    dump("health_should_notify.json", notify_results)

    # ------------------------------------------------------- note_start
    _reset()
    with mock.patch("trnscrb.health.datetime") as mock_dt:
        mock_dt.now = mock.Mock(return_value=now())
        mock_dt.fromisoformat = datetime.fromisoformat
        starts = note_start()
        store = load()
    dump("health_note_start.json", {"starts_count": starts, "store": store})

    # note_start within window (second start close to first)
    with mock.patch("trnscrb.health.datetime") as mock_dt:
        mock_dt.now = mock.Mock(return_value=now() + timedelta(seconds=60))
        mock_dt.fromisoformat = datetime.fromisoformat
        starts2 = note_start()
        store2 = load()
    dump("health_note_start_close.json", {"starts_count": starts2, "store": store2})

    # ------------------------------------------------------- note_healthy_uptime
    _reset()
    with mock.patch("trnscrb.health.datetime") as mock_dt:
        mock_dt.now = mock.Mock(return_value=now())
        mock_dt.fromisoformat = datetime.fromisoformat
        note_healthy_uptime()
        store = load()
    dump("health_note_healthy_uptime.json", {"store": store, "app_start": get(APP_START)})

    # ------------------------------------------------------- clear
    _reset()
    record_ok(DIARIZATION, "ok", "meeting_1")
    clear(DIARIZATION)
    dumped = load()
    dump("health_clear_component.json", dumped)

    # clear all
    record_ok(TRANSCRIPTION, "ok", "meeting_1")
    clear()
    dumped_all = load()
    dump("health_clear_all.json", dumped_all)

    # ------------------------------------------------------- unhealthy
    _reset()
    record_ok(DIARIZATION, "ok", "meeting_1")
    record_failure(VOICE_ENROLMENT, Exception("enrol failed"), "meeting_2")
    record_failure(DIARIZATION, Exception("transcription failed"), "meeting_3")
    un = unhealthy()
    dump("health_unhealthy.json", [{"component": c, "entry": e} for c, e in un])

    # ------------------------------------------------------- label and noun lookup
    dump("health_labels.json", LABELS)
    dump("health_run_nouns.json", RUN_NOUNS)

    print(f"health fixtures written to {OUT}")


def _reset() -> None:
    """Reset the health store to empty."""
    clear()


if __name__ == "__main__":
    main()
