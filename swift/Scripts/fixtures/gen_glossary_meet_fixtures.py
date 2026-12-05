#!/usr/bin/env python3
"""Golden fixtures for the Swift glossary module.

Runs real trnscrb glossary/meet functions over a curated corpus and writes
JSON fixtures the Swift test suite compares against.

Run:
    python3 swift/Scripts/fixtures/gen_glossary_meet_fixtures.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Point HOME at a temp dir BEFORE importing trnscrb modules.
_tmpdir = tempfile.mkdtemp(prefix="trnscrb-test-")
os.environ["HOME"] = _tmpdir
os.environ["TRNSCRB_LOG_DIR"] = tempfile.mkdtemp(prefix="trnscrb-log-")

# Also create the expected storage directory structure
os.makedirs(os.path.join(_tmpdir, "meeting-notes"), exist_ok=True)

_repo_root = Path(__file__).resolve().parents[3]  # trnscrb-swift-glossary
sys.path.insert(0, str(_repo_root))
from trnscrb import glossary as glossary_mod  # noqa: E402
from trnscrb import meet as meet_mod  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "swift" / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


# ─── GLOSSARY FIXTURES ────────────────────────────────────────────────────


def test_glossary_roundtrip() -> dict:
    """Save/load byte equality including Unicode terms."""
    terms = [
        {"term": "Hivenet", "aliases": ["high vnet", "hive net"]},
        {"term": "Kubernetes", "aliases": ["kubernets", "kubernetes"]},
        {"term": "Docker", "aliases": []},
        {"term": "Müller", "aliases": ["mueller"]},
        {"term": "日本語", "aliases": ["nihongo"]},
    ]
    glossary_mod.save(terms)
    loaded = glossary_mod.load()
    return {"input": terms, "loaded": loaded}


def test_correct_alias() -> dict:
    """Alias rewriting: 'high vnet' -> 'Hivenet'."""
    entries = [
        {"term": "Hivenet", "aliases": ["high vnet", "hive net"]},
        {"term": "Kubernetes", "aliases": ["kubernets"]},
    ]
    text = "I think high vnet is the right choice"
    result = glossary_mod.correct(text, entries=entries)
    return {"text": text, "entries": entries, "result": result}


def test_correct_casing() -> dict:
    """Canonical casing normalisation."""
    entries = [
        {"term": "Hivenet", "aliases": []},
        {"term": "Kubernetes", "aliases": []},
    ]
    text = "hivenet and kubernetes are great"
    result = glossary_mod.correct(text, entries=entries)
    return {"text": text, "entries": entries, "result": result}


def test_correct_fuzzy() -> dict:
    """Fuzzy correction of near-miss tokens."""
    entries = [
        {"term": "Kubernetes", "aliases": []},
        {"term": "Hivenet", "aliases": []},
    ]
    text = "I love kubernets and hivenet"
    # With fuzzy on
    with_fuzzy = {"fuzzy_on": glossary_mod.correct(text, entries=entries)}
    # With fuzzy off (save, disable, correct, restore)
    old = glossary_mod.settings.get("glossary_fuzzy")
    if old is None:
        glossary_mod.settings.put("glossary_fuzzy", True)
    glossary_mod.settings.put("glossary_fuzzy", False)
    with_fuzzy["fuzzy_off"] = glossary_mod.correct(text, entries=entries)
    glossary_mod.settings.put("glossary_fuzzy", True)
    return with_fuzzy


def test_correct_empty() -> dict:
    """Edge cases: empty text, no entries."""
    return {
        "empty_text": glossary_mod.correct(""),
        "no_entries": glossary_mod.correct("hello world", entries=[]),
    }


def test_whisper_hotwords() -> dict:
    """whisper_hotwords format."""
    terms = [
        {"term": "Hivenet", "aliases": []},
        {"term": "Kubernetes", "aliases": []},
        {"term": "Docker", "aliases": []},
    ]
    glossary_mod.save(terms)
    hw = glossary_mod.whisper_hotwords()
    return {"hotwords": hw}


def test_whisper_hotwords_empty() -> dict:
    """Empty glossary returns None."""
    glossary_mod.save([])
    hw = glossary_mod.whisper_hotwords()
    return {"hotwords": hw}


def test_add_terms_merge() -> dict:
    """Merge: existing term gains aliases."""
    current = [
        {"term": "Hivenet", "aliases": ["high vnet"]},
    ]
    glossary_mod.save(current)
    updated = glossary_mod.add_terms(
        [
            {"term": "Hivenet", "aliases": ["hive net", "highvnet"]},
            {"term": "Policloud", "aliases": ["poly cloud"]},
        ]
    )
    return {"updated": updated}


def test_add_terms_plain_strings() -> dict:
    """Plain string entries."""
    glossary_mod.save([])
    updated = glossary_mod.add_terms(["TermOne", "TermTwo"])
    return {"updated": updated}


def test_train_term() -> dict:
    """train_term with heard form."""
    glossary_mod.save([])
    updated = glossary_mod.train_term("Kubernetes", heard="kubernets")
    return {"updated": updated}


def test_remove_term() -> dict:
    """remove_term returns bool."""
    glossary_mod.save([{"term": "Hivenet", "aliases": []}])
    removed = glossary_mod.remove_term("Hivenet")
    still_there = glossary_mod.remove_term("Nonexistent")
    return {"removed": removed, "still_there": still_there}


def test_suggest_from_transcripts() -> dict:
    """suggest_from_transcripts on a fixed corpus."""
    glossary_mod.save([])
    # Create some dummy transcript files with capitalised words
    notes_dir = os.path.join(_tmpdir, "meeting-notes")
    import time

    base_time = time.time()
    for i, content in enumerate(
        [
            "the policloud platform is amazing",
            "we discussed kubernets upgrades",
            "hivenet stood up the new cluster",
            "the POLICloud dashboard shows latency",
            "can someone check the Kubernetes config",
        ]
    ):
        path = os.path.join(notes_dir, f"2026-01-{i + 1:02d}_10-00-00_test-{i}.txt")
        Path(path).write_text(content)
        # Ensure modification times are in order
        os.utime(path, (base_time + i, base_time + i))

    # Use a small sample to keep fixture manageable
    suggestions = glossary_mod.suggest_from_transcripts(sample=5, limit=10)
    return {"suggestions": suggestions}


def test_normalize_entry_unicode() -> dict:
    """Normalize handles Unicode aliases properly."""
    entries = [
        {"term": "Hüber", "aliases": ["hueber", "huber"]},
    ]
    norm = glossary_mod._normalize_entry(entries[0])
    return {"normalized": norm}


def test_correct_mixed_pipeline() -> dict:
    """Full pipeline: alias rewrite + casing normal + fuzzy."""
    terms = [
        {"term": "Hivenet", "aliases": ["high vnet", "hive net"]},
        {"term": "Kubernetes", "aliases": ["kubernets"]},
    ]
    text = "the high vnet cluster needs kubernets management"
    result = glossary_mod.correct(text, entries=terms)
    return {"text": text, "entries": terms, "result": result}


# ─── MEET FIXTURES ────────────────────────────────────────────────────────

_MEET_EXPORT = """Google Meet Transcript

Meeting: Polycloud Redesign Review
Date: 2026-08-10
Attendees: Anna Schmidt, Jonathan Artback, Maria Chen

Anna Schmidt: good morning everyone thanks for joining
  today we're discussing the poly cloud architecture
  let me walk through the main points
Jonathan Artback: thanks Anna I've been looking at the
  Kubernetes deployments and they seem to be working well
  the policloud integration is the main blocker right now
Maria Chen: yes I agree the policloud issue needs to be
  resolved before we can proceed with the migration plan
Anna Schmidt: so the action items are: fix the policloud
  networking and update the documentation by Friday
Jonathan Artback: I can take care of the networking
  configuration for the policloud service
  Let me check with the team about the timeline
Maria Chen: I'll handle the documentation updates
"""

_MEET_EXPORT_SHORT_TURNS = """Jonathan Artback: let's start
Anna Schmidt: ok sure
Jonathan Artback: the cluster is running fine
  we just need to update the config
  for the next deployment
Maria Chen: got it I'll review it today
"""

_MEET_EXPORT_HEADER_MIX = """Meeting Title: Project Alpha Kickoff
date: 2026-01-15
attendees: Anna Schmidt

Jonathan Artback: welcome everyone
Anna Schmidt: let's go through the agenda
"""


def test_meet_parse() -> dict:
    """Parse a realistic Meet export."""
    notes_dir = os.path.join(_tmpdir, "meeting-notes")
    meet_file = os.path.join(notes_dir, "poly-cloud-review.txt")
    Path(meet_file).write_text(_MEET_EXPORT)

    turns = meet_mod.parse(Path(meet_file))
    return {
        "raw": _MEET_EXPORT,
        "turns": turns,
        "count": len(turns),
    }


def test_meet_parse_short_turns() -> dict:
    """Parse with short turns (should filter 3-word ones)."""
    notes_dir = os.path.join(_tmpdir, "meeting-notes")
    meet_file = os.path.join(notes_dir, "short-turns.txt")
    Path(meet_file).write_text(_MEET_EXPORT_SHORT_TURNS)

    turns = meet_mod.parse(Path(meet_file))
    return {
        "raw": _MEET_EXPORT_SHORT_TURNS,
        "turns": turns,
        "count": len(turns),
    }


def test_meet_parse_header() -> dict:
    """Header lines with known keys are skipped."""
    notes_dir = os.path.join(_tmpdir, "meeting-notes")
    meet_file = os.path.join(notes_dir, "header-test.txt")
    Path(meet_file).write_text(_MEET_EXPORT_HEADER_MIX)

    turns = meet_mod.parse(Path(meet_file))
    return {
        "raw": _MEET_EXPORT_HEADER_MIX,
        "turns": turns,
        "count": len(turns),
    }


def test_parse_transcript() -> dict:
    """Parse our own saved transcript format."""
    from trnscrb.storage import _SEPARATOR

    separator = _SEPARATOR
    transcript = (
        "Meeting: Test Meeting\n"
        "Date:    2026-08-10 14:00\n"
        "Duration: 00:30\n"
        "\n" + separator + "\n"
        "\n"
        "[Anna]\n"
        "  00:00  Good morning everyone\n"
        "  00:05  Let's start the meeting\n"
        "[Jonathan]\n"
        "  00:10  I have a few points to share\n"
    )
    blocks = meet_mod.parse_transcript(transcript)
    return {
        "raw": transcript,
        "blocks": blocks,
        "count": len(blocks),
    }


def test_map_speakers() -> dict:
    """map_speakers: clear winner scenario."""
    ours = [
        {
            "speaker": "Unknown",
            "text": "the policloud cluster is running on kubernetes and we need to update "
            "the configuration for the next deployment",
        },
        {"speaker": "Unknown2", "text": "I'll handle the documentation updates for the team"},
    ]
    theirs = [
        {"speaker": "Jonathan Artback", "text": "the policloud cluster is running on kubernetes"},
        {
            "speaker": "Jonathan Artback",
            "text": "we need to update the configuration for the next deployment",
        },
        {"speaker": "Anna Schmidt", "text": "I'll handle the documentation updates"},
    ]
    mapping = meet_mod.map_speakers(ours, theirs)
    return {
        "raw_ours": ours,
        "raw_theirs": theirs,
        "mapping": mapping,
    }


def test_map_speakers_below_threshold() -> dict:
    """map_speakers: contested / below threshold."""
    ours = [
        {
            "speaker": "Unknown",
            "text": "the meeting is about the project timeline and budget planning",
        },
    ]
    theirs = [
        {"speaker": "Jonathan Artback", "text": "we discussed the timeline"},
        {"speaker": "Anna Schmidt", "text": "and the budget"},
        {"speaker": "Maria Chen", "text": "the timeline is tight"},
    ]
    mapping = meet_mod.map_speakers(ours, theirs)
    return {
        "raw_ours": ours,
        "raw_theirs": theirs,
        "mapping": mapping,
    }


def test_apply_names() -> dict:
    """apply_names rewrites [Label] and indented speaker lines."""
    text = """Meeting: Test
[Unknown]
  00:00  Hello everyone
[Unknown2]
  00:05  Hi there
  Unknown  Let me explain the plan
Unknown  I have a question
"""
    mapping = {"Unknown": "Jonathan", "Unknown2": "Anna"}
    result = meet_mod.apply_names(text, mapping)
    return {
        "input": text,
        "mapping": mapping,
        "result": result,
    }


def test_glossary_candidates_one_for_one() -> dict:
    """glossary_candidates: one-for-one mishearing."""
    ours = [{"speaker": "Unknown", "text": "poly cloud is the wrong term"}]
    theirs = [{"speaker": "Jonathan", "text": "policloud is the correct term"}]
    candidates = meet_mod.glossary_candidates(ours, theirs)
    return {
        "raw_ours": ours,
        "raw_theirs": theirs,
        "candidates": [[h, a] for h, a in candidates],
    }


def test_glossary_candidates_many_for_one() -> dict:
    """glossary_candidates: many-for-one case."""
    ours = [{"speaker": "Unknown", "text": "policloud architecture review"}]
    theirs = [{"speaker": "Jonathan", "text": "poly cloud architecture review"}]
    candidates = meet_mod.glossary_candidates(ours, theirs)
    return {
        "raw_ours": ours,
        "raw_theirs": theirs,
        "candidates": [[h, a] for h, a in candidates],
    }


def test_glossary_candidates_no_match() -> dict:
    """glossary_candidates: no valid candidates."""
    ours = [{"speaker": "Unknown", "text": "the meeting is great"}]
    theirs = [{"speaker": "Jonathan", "text": "the meeting is wonderful"}]
    candidates = meet_mod.glossary_candidates(ours, theirs)
    return {
        "raw_ours": ours,
        "raw_theirs": theirs,
        "candidates": [[h, a] for h, a in candidates],
    }


def test_glossary_candidates_many_for_one_twice() -> dict:
    """glossary_candidates: many-for-one appearing twice (count >= 2)."""
    ours = [
        {"speaker": "Unknown", "text": "policloud is the platform"},
        {"speaker": "Unknown", "text": "check the policloud dashboard"},
    ]
    theirs = [
        {"speaker": "Jonathan", "text": "poly cloud is the platform"},
        {"speaker": "Jonathan", "text": "check the poly cloud dashboard"},
    ]
    candidates = meet_mod.glossary_candidates(ours, theirs)
    return {
        "raw_ours": ours,
        "raw_theirs": theirs,
        "candidates": [[h, a] for h, a in candidates],
    }


def main() -> None:
    # ── Glossary fixtures ──
    print("Generating glossary fixtures...")
    dump("glossary_roundtrip.json", test_glossary_roundtrip())
    dump("glossary_correct_alias.json", test_correct_alias())
    dump("glossary_correct_casing.json", test_correct_casing())
    dump("glossary_correct_fuzzy.json", test_correct_fuzzy())
    dump("glossary_correct_empty.json", test_correct_empty())
    dump("glossary_hotwords.json", test_whisper_hotwords())
    dump("glossary_hotwords_empty.json", test_whisper_hotwords_empty())
    dump("glossary_add_terms.json", test_add_terms_merge())
    dump("glossary_add_terms_plain.json", test_add_terms_plain_strings())
    dump("glossary_train.json", test_train_term())
    dump("glossary_remove.json", test_remove_term())
    dump("glossary_suggest.json", test_suggest_from_transcripts())
    dump("glossary_normalize.json", test_normalize_entry_unicode())
    dump("glossary_correct_mixed.json", test_correct_mixed_pipeline())

    # ── Meet fixtures ──
    print("Generating meet fixtures...")
    dump("meet_parse.json", test_meet_parse())
    dump("meet_parse_short_turns.json", test_meet_parse_short_turns())
    dump("meet_parse_header.json", test_meet_parse_header())
    dump("meet_parse_transcript.json", test_parse_transcript())
    dump("meet_map_speakers.json", test_map_speakers())
    dump("meet_map_speakers_below_threshold.json", test_map_speakers_below_threshold())
    dump("meet_apply_names.json", test_apply_names())
    dump("meet_candidates_one_for_one.json", test_glossary_candidates_one_for_one())
    dump("meet_candidates_many_for_one.json", test_glossary_candidates_many_for_one())
    dump("meet_candidates_no_match.json", test_glossary_candidates_no_match())
    dump("meet_candidates_many_for_one_twice.json", test_glossary_candidates_many_for_one_twice())

    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
