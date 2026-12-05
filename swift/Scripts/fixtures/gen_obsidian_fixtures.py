#!/usr/bin/env python3
"""Golden fixtures for the Swift Obsidian + ActionItems port.

Runs CPython trnscrb modules over a curated corpus and writes JSON fixtures
the Swift test suite compares against.

Run:
    python3 swift/Scripts/fixtures/gen_obsidian_fixtures.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# Point home at a tempdir BEFORE importing trnscrb modules
TMPHOME = tempfile.mkdtemp()
os.environ["HOME"] = TMPHOME
os.environ["TRNSCRB_LOG_DIR"] = TMPHOME

# Config dir for settings and glossary
CONFIG_DIR = Path(TMPHOME) / ".config" / "trnscrb"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

# Write a glossary.json so topics_in works
(CONFIG_DIR / "glossary.json").write_text(
    json.dumps(
        {
            "terms": [
                {"term": "Hivenet", "aliases": []},
                {"term": "Kubernetes", "aliases": []},
                {"term": "GPU-operator", "aliases": []},
                {"term": "FluxCD", "aliases": []},
                {"term": "LLM", "aliases": []},
            ]
        }
    ),
    encoding="utf-8",
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from trnscrb import action_items, obsidian  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


# ── Fixtures: note_name sanitization ─────────────────────────────────────


def test_note_name():
    cases = [
        ("Alpha Team standup", "2026-01-15"),
        ("Team/Review & Billing", "2026-03-01"),
        ('Meeting: "special" chars', "2026-06-10"),
        ("<>weird<> name[]", "2026-09-20"),
        ("|pipe|test", "2026-11-05"),
        ("^caret#hash", "2026-12-01"),
        ("", "2026-01-01"),
        ("   ", "2026-01-01"),
    ]
    results = []
    for name, date_str in cases:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        results.append(
            {
                "input": {"meeting_name": name, "started_at": date_str},
                "expected": {"note_name": obsidian.note_name(name, dt)},
            }
        )
    dump("obsidian_note_name.json", results)


# ── Fixtures: build_note ─────────────────────────────────────────────────


def build_transcript_texts():
    return [
        "",
        "[Alice] Hello everyone\n\n[Bob] Hi Alice",
        "[SPEAKER_1] Hello\n[Me] I agree\n[Alice] Let's talk about Hivenet",
        "[Dave] The kubernetes cluster is down\n[Emma] Let's look at the gpu-operator",
        "Just a normal transcript line",
        "[SPEAKER_99] boundary\n[Participant 42] boundary",
        "[José] Café résumé ß über",
    ]


def test_build_note():
    results = []
    for text in build_transcript_texts():
        note = obsidian.build_note(
            "Standup",
            datetime(2026, 1, 15, 10, 0),
            text,
            duration="30m",
        )
        results.append(
            {
                "input": {
                    "meeting_name": "Standup",
                    "started_at": "2026-01-15T10:00",
                    "text": text,
                    "duration": "30m",
                },
                "expected": {"note": note},
            }
        )
    dump("obsidian_build_note.json", results)


# ── Fixtures: build_dictation_note ───────────────────────────────────────


def test_build_dictation_note():
    cases = [
        ("transcription", "Hello world transcript"),
        ("notes", "Quick notes about Hivenet"),
        ("dictation", ""),
    ]
    results = []
    for preset, text in cases:
        note = obsidian.build_dictation_note(preset, datetime(2026, 1, 15, 10, 0), text)
        results.append(
            {
                "input": {"preset": preset, "started_at": "2026-01-15T10:00", "text": text},
                "expected": {"note": note},
            }
        )
    dump("obsidian_build_dictation_note.json", results)


# ── Fixtures: series_name ───────────────────────────────────────────────


def test_series_name():
    cases = [
        "Daily standup",
        "Daily standup — 2026-01-15",
        "1:1 weekly review — week 5",
        "Billing review (#42)",
        "Sprint retro (3)",
        "All-hands – 2026-06-01",
    ]
    results = [
        {"input": {"meeting_name": c}, "expected": {"series": obsidian.series_name(c)}}
        for c in cases
    ]
    dump("obsidian_series_name.json", results)


# ── Fixtures: speakers_in ───────────────────────────────────────────────


def test_speakers_in():
    results = []
    for text in build_transcript_texts():
        speakers = obsidian.speakers_in(text)
        results.append(
            {
                "input": {"text": text},
                "expected": {"speakers": speakers},
            }
        )
    dump("obsidian_speakers_in.json", results)


# ── Fixtures: topics_in ─────────────────────────────────────────────────


def test_topics_in():
    results = []
    for text in build_transcript_texts():
        topics = obsidian.topics_in(text)
        results.append(
            {
                "input": {"text": text},
                "expected": {"topics": topics},
            }
        )
    dump("obsidian_topics_in.json", results)


# ── Fixtures: _item_id (SHA1) ───────────────────────────────────────────


def test_item_id():
    test_str = "test"
    py_hash = hashlib.sha1(test_str.encode("utf-8")).hexdigest()[:10]

    cases = [
        test_str,
        "Submit PR #123 by Friday",
        "Update GPU-operator config",
        "",
        "Mixed Case Text!",
    ]
    results = []
    for text in cases:
        results.append(
            {
                "input": {"text": text},
                "expected": {"item_id": action_items._item_id(text)},
            }
        )
    results.append(
        {
            "input": {"text": test_str},
            "expected": {"sha1_full": py_hash, "item_id": action_items._item_id(test_str)},
        }
    )
    dump("action_items_item_id.json", results)


# ── Fixtures: parse_action_items ────────────────────────────────────────


def test_parse_action_items():
    enrichment1 = "\n".join(
        [
            "ACTION ITEMS:",
            "- Submit the billing dashboard PR (owner: Me)",
            "- Update the GPU-operator config for new nodes (owner: Alice)",
            "- Review the Kubernetes migration plan (owner: Me)",
            "- Check FluxCD deployment status (owner: Me)",
            "- Sync with JIRA ticket COMP-3888 (owner: Me)",
            "- Follow up on https://github.com/hivenet/hive-compute-infra/pull/123 (owner: Me)",
            "",
        ]
    )

    enrichment2 = "\n".join(
        [
            "ACTION ITEMS:",
            "- Prepare the standup slides (owner: Me)",
            "- Review the onboarding flow (owner: Bob)",
            "- Update user_name setting (owner: me)",
            "- Nothing assigned yet (owner: Unknown)",
            "- TBD item (owner: tbd)",
            "",
        ]
    )

    enrichment3 = "\n".join(
        [
            "ACTION ITEMS:",
            "- valid item here",
            "-  (empty owner)",
            "no bullet point here",
            "",
        ]
    )

    enrichment4 = "\n".join(
        [
            "ACTION ITEMS:",
            "- Fix COMP-3888 and COMP-4001 by EOD (owner: Me)",
            "- Check https://github.com/hivenet/hive-compute-infra/pull/999 (owner: Me)",
            "",
        ]
    )

    cases = [
        (enrichment1, "Me"),
        (enrichment2, "Me"),
        (enrichment3, "Me"),
        (enrichment4, "Me"),
    ]
    results = []
    for enrichment, user_name in cases:
        items = action_items.parse_action_items(enrichment)
        results.append(
            {
                "input": {"enrichment": enrichment, "user_name": user_name},
                "expected": {"items": items, "count": len(items)},
            }
        )
    dump("action_items_parse.json", results)


# ── Fixtures: parse_resolved_indices ────────────────────────────────────


def test_parse_resolved_indices():
    enrichment1 = "\n".join(
        [
            "ACTION ITEMS:",
            "- Do something (owner: Me)",
            "",
            "RESOLVED:",
            "1, 3, 5",
        ]
    )
    enrichment2 = "\n".join(
        [
            "RESOLVED:",
            "Nothing here",
            "",
            "ACTION ITEMS:",
            "- Another item",
        ]
    )
    results = [
        {
            "input": {"enrichment": enrichment1},
            "expected": {"indices": action_items.parse_resolved_indices(enrichment1)},
        },
        {
            "input": {"enrichment": enrichment2},
            "expected": {"indices": action_items.parse_resolved_indices(enrichment2)},
        },
    ]
    dump("action_items_resolved.json", results)


# ── Fixtures: record_meeting ────────────────────────────────────────────


def test_record_meeting():
    """Test record_meeting with a temp store."""
    store_path = CONFIG_DIR / "action_items.json"

    # Monkeypatch _STORE and _today for determinism
    import trnscrb.action_items as ai_mod

    ai_mod._STORE = store_path
    ai_mod._today = lambda: "2026-12-05"

    # Write user_name to settings file (read automatically via HOME override)
    (CONFIG_DIR / "settings.json").write_text(json.dumps({"user_name": "Me"}), encoding="utf-8")

    enrichment = "\n".join(
        [
            "ACTION ITEMS:",
            "- Submit PR #456 by Friday (owner: Me)",
            "- Review https://github.com/hivenet/hive-compute-infra/pull/789 (owner: Alice)",
            "- Check COMP-3888 status (owner: Me)",
        ]
    )

    items = action_items.record_meeting(
        enrichment=enrichment,
        open_snapshot=[],
        meeting_id="m-001",
        meeting_title="Daily standup",
        note_name="2026-01-15 Standup",
        when="2026-12-05",
    )

    result = {
        "input": {
            "enrichment": enrichment,
            "meeting_id": "m-001",
            "meeting_title": "Daily standup",
            "when": "2026-12-05",
        },
        "expected": {
            "summary": items,
            "store": json.loads(store_path.read_text()),
        },
    }
    dump("action_items_record_meeting.json", result)


# ── Fixtures: add + resolve + link ──────────────────────────────────────


def test_manual_ops():
    """Test add, resolve, link operations."""
    store_path = CONFIG_DIR / "action_items.json"
    (CONFIG_DIR / "settings.json").write_text(json.dumps({"user_name": "Me"}), encoding="utf-8")

    import trnscrb.action_items as ai_mod

    ai_mod._STORE = store_path
    ai_mod._today = lambda: "2026-12-05"

    results = []

    added = action_items.add("Update docs", owner="Me")
    results.append(
        {
            "input": {"text": "Update docs", "owner": "Me"},
            "expected": {"added": added, "store": json.loads(store_path.read_text())},
        }
    )

    dup = action_items.add("Update docs")
    results.append(
        {
            "input": {"text": "Update docs"},
            "expected": {"added": dup},
        }
    )

    items = ai_mod.load()
    item_id = items[0]["id"]
    linked = action_items.link(
        item_id, jira="COMP-3888", github="https://github.com/hivenet/test/pull/10"
    )
    results.append(
        {
            "input": {
                "item_id": item_id,
                "jira": "COMP-3888",
                "github": "https://github.com/hivenet/test/pull/10",
            },
            "expected": {"linked": linked, "store": json.loads(store_path.read_text())},
        }
    )

    resolved = action_items.resolve(item_id, reason="done in meeting")
    results.append(
        {
            "input": {"item_id": item_id, "reason": "done in meeting"},
            "expected": {"resolved": resolved, "store": json.loads(store_path.read_text())},
        }
    )

    dump("action_items_manual_ops.json", results)


# ── Fixtures: _today ──────────────────────────────────────────────────


def test_today():
    action_items._today = lambda: "2026-12-05"
    dump("action_items_today.json", {"expected": {"today": action_items._today()}})


# ── Main ────────────────────────────────────────────────────────────────


def main() -> None:
    print("Generating Obsidian fixtures...")
    test_note_name()
    test_build_note()
    test_build_dictation_note()
    test_series_name()
    test_speakers_in()
    test_topics_in()

    print("Generating ActionItems fixtures...")
    test_item_id()
    test_parse_action_items()
    test_parse_resolved_indices()
    test_record_meeting()
    test_manual_ops()
    test_today()

    print(f"\nfixtures written to {OUT}")


if __name__ == "__main__":
    main()
