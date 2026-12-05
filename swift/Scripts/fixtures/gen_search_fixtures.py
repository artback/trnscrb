#!/usr/bin/env python3
"""Golden fixtures for the Swift Search module port.

Runs CPython's ``trnscrb.search`` and ``trnscrb.semantic_search`` over a
curated corpus of synthetic transcript files and writes JSON fixtures the
Swift test suite compares against.

Run (only when the algorithms under test change):
    python3 swift/Scripts/fixtures/gen_search_fixtures.py
"""

from __future__ import annotations

import json
import os
import sys

# Point HOME at a temp dir so modules don't touch the real filesystem.
import tempfile
from pathlib import Path

TMP = tempfile.mkdtemp()
os.environ["HOME"] = TMP
os.environ["TRNSCRB_LOG_DIR"] = TMP

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"
sys.path.insert(0, str(Path(__file__).resolve().parents[2].parents[0]))

from trnscrb import search, semantic_search  # noqa: E402


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


# ── Synthetic transcript corpus ──────────────────────────────────────────────


def _make_body(title: str, date_str: str, speaker: str, passages: list[str]) -> str:
    """Build a transcript file body like the Python formatter produces."""
    lines = [f"Meeting: {title}", f"Date:    {date_str}", "Duration: 00:30", "", "=" * 60, ""]
    lines.append(f"[{speaker}]")
    ts_h, ts_m = 0, 0
    for passage in passages:
        lines.append(f"  {ts_m:02d}:{ts_h:02d}  {passage}")
        ts_m += 2
        if ts_m >= 60:
            ts_m = 0
            ts_h += 1
    return "\n".join(lines) + "\n"


def create_corpus(base: Path) -> list[Path]:
    """Write transcript files and return their paths."""
    files: list[Path] = []

    # 1. Meeting about billing and onboarding (multi-match)
    body1 = _make_body(
        "Sprint Planning",
        "2024-03-15",
        "Alice",
        [
            "Welcome everyone to the sprint planning meeting",
            "First item is billing — we need to fix the credit",
            "The onboarding flow was mentioned as a blocker",
            "Let's discuss the billing integration with the new provider",
            "Onboarding needs a review from the design team",
            "The cloud POC is still in progress",
            "Can someone look at the kubernetes upgrades?",
        ],
    )
    f1 = base / "2024-03-15_14-30-00_sprint_planning.txt"
    f1.write_text(body1)
    files.append(f1)

    # 2. Meeting with two speakers, billing discussion
    body2 = _make_body(
        "Design Review",
        "2024-04-01",
        "Bob",
        [
            "Let me walk through the new onboarding wireframes",
            "The billing section needs the new color scheme",
        ],
    )
    body2 += "\n[Sarah]\n  00:04:00  The billing looks good, but the onboarding flow has a bug"
    body2 += "\n  00:06:00  Alice said onboarding needs a review"
    body2 += "\n  00:08:00  Let's schedule a follow-up"
    f2 = base / "2024-04-01_10-00-00_design_review.txt"
    f2.write_text(body2)
    files.append(f2)

    # 3. Undated meeting (no Date header, just filename date)
    body3 = _make_body(
        "Quick Sync",
        "2024-05-20",
        "Charlie",
        [
            "Just a quick sync about the billing system",
            "The credit system needs updating",
            "Onboarding metrics look good this week",
        ],
    )
    f3 = base / "2024-05-20_16-00-00_quick_sync.txt"
    f3.write_text(body3)
    files.append(f3)

    # 4. Meeting with billing and cloud topics
    body4 = _make_body(
        "Architecture Review",
        "2024-06-10",
        "Alice",
        [
            "Let's review the cloud architecture proposal",
            "The billing microservice needs scaling",
            "Onboarding should use the same auth flow",
            "Kubernetes upgrades are blocking the billing deployment",
            "The POC team needs more GPUs",
        ],
    )
    f4 = base / "2024-06-10_09-00-00_arch_review.txt"
    f4.write_text(body4)
    files.append(f4)

    # 5. A transcript with ß and é (Unicode edge case)
    body5 = _make_body(
        "International Call",
        "2024-07-01",
        "Müller",
        [
            "We need to handle ß and é in the billing system",
            "The onboarding flow should support multilingual users",
            "Please café the notes",
        ],
    )
    f5 = base / "2024-07-01_11-00-00_intl_call.txt"
    f5.write_text(body5)
    files.append(f5)

    # 6. Summary file (should be skipped by transcript_files)
    summary = base / "weekly-2024-03-15_summary.txt"
    summary.write_text("Weekly summary — ignore")
    files.append(summary)

    # 7. Another summary (should be skipped)
    summary2 = base / "notes_2024-03-15_annual.txt"
    summary2.write_text("Annual summary — ignore")
    files.append(summary2)

    return files


# ── Keyword rank tests ───────────────────────────────────────────────────────


def test_keyword_rank() -> list[dict]:
    """keyword_rank on multi-word queries with provenance + clusters."""
    results: list[dict] = []

    from trnscrb import storage

    old_notes = storage.NOTES_DIR
    # Fresh temp dir per test: a persistent dir would leak files between tests
    # (test_speaker.txt would inflate files_searched) and between runs.
    notes_dir = Path(tempfile.mkdtemp(prefix="trnscrb-search-"))
    notes_dir.mkdir(exist_ok=True)
    storage.NOTES_DIR = notes_dir

    try:
        corpus = create_corpus(notes_dir)
        # Only include real transcript files (no summaries)
        real_files = [
            f for f in corpus if not f.name.startswith("weekly-") and not f.stem.endswith("_annual")
        ]

        cases = [
            {"query": "billing", "files": "all"},
            {"query": "billing integration", "files": "all"},
            {"query": "onboarding", "files": "all"},
            {"query": "cloud", "files": "all"},
            {"query": "kubernetes", "files": "all"},
            {"query": "", "files": "all"},  # empty → []
            {"query": "zzznonexistent", "files": "all"},  # no match
        ]

        for case in cases:
            q = case["query"]
            kw_hits = search.keyword_rank(q, real_files, context=1)
            results.append(
                {
                    "input": {"query": q, "file_count": len(real_files), "context": 1},
                    "results": [
                        {
                            "name": h.name,
                            "text": h.text,
                            "line_start": h.line_start,
                            "line_end": h.line_end,
                            "timestamp": h.timestamp,
                            "when": h.when,
                        }
                        for h in kw_hits
                    ],
                }
            )
    finally:
        storage.NOTES_DIR = old_notes

    return results


# ── RRF and fuse tests ───────────────────────────────────────────────────────


def test_rrf_fuse() -> list[dict]:
    """RRF fusion with overlapping and disjoint line ranges."""
    results: list[dict] = []

    from trnscrb import storage

    old_notes = storage.NOTES_DIR
    # Fresh temp dir per test: a persistent dir would leak files between tests
    # (test_speaker.txt would inflate files_searched) and between runs.
    notes_dir = Path(tempfile.mkdtemp(prefix="trnscrb-search-"))
    notes_dir.mkdir(exist_ok=True)
    storage.NOTES_DIR = notes_dir

    try:
        corpus = create_corpus(notes_dir)
        real_files = [
            f for f in corpus if not f.name.startswith("weekly-") and not f.stem.endswith("_annual")
        ]

        # Overlapping: keyword and vector hit the same region
        kw_hits = search.keyword_rank("billing", real_files, context=1)
        vec_hits = [
            search.Hit(
                name=kw_hits[0].name if kw_hits else "2024-03-15_14-30-00_sprint_planning.txt",
                text="the billing section needs the new color scheme",
                line_start=13,
                line_end=15,
                source="vector",
                timestamp="00:02:00",
            )
        ]
        fused = search.fuse(kw_hits, vec_hits)
        results.append(
            {
                "input": {"type": "overlapping", "query": "billing"},
                "results": [
                    {
                        "name": h.name,
                        "line_start": h.line_start,
                        "line_end": h.line_end,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "timestamp": h.timestamp,
                    }
                    for h in fused
                ],
            }
        )

        # Disjoint: keyword and vector hit different regions
        kw_hits2 = search.keyword_rank("cloud", real_files, context=1)
        vec_hits2 = [
            search.Hit(
                name="2024-04-01_10-00-00_design_review.txt",
                text="some other semantic passage about cloud computing",
                line_start=5,
                line_end=8,
                source="vector",
                timestamp="00:01:00",
            )
        ]
        fused2 = search.fuse(kw_hits2, vec_hits2)
        results.append(
            {
                "input": {"type": "disjoint", "query": "cloud"},
                "results": [
                    {
                        "name": h.name,
                        "line_start": h.line_start,
                        "line_end": h.line_end,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "timestamp": h.timestamp,
                    }
                    for h in fused2
                ],
            }
        )

        # Pure keyword (no vector hits)
        kw_only = search.keyword_rank("onboarding", real_files, context=1)
        fused3 = search.fuse(kw_only, [])
        results.append(
            {
                "input": {"type": "keyword_only", "query": "onboarding"},
                "results": [
                    {
                        "name": h.name,
                        "line_start": h.line_start,
                        "line_end": h.line_end,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "timestamp": h.timestamp,
                    }
                    for h in fused3
                ],
            }
        )
    finally:
        storage.NOTES_DIR = old_notes

    return results


# ── Hybrid scoping tests ─────────────────────────────────────────────────────


def test_hybrid_scoping() -> list[dict]:
    """Hybrid scoping: since/until against header dates, speaker chip."""
    results: list[dict] = []

    # Fresh temp dir per test: a persistent dir would leak files between tests
    # (test_speaker.txt would inflate files_searched) and between runs.
    notes_dir = Path(tempfile.mkdtemp(prefix="trnscrb-search-"))
    notes_dir.mkdir(exist_ok=True)

    # Monkeypatch storage.NOTES_DIR and search module's internal notes_dir reference
    from trnscrb import storage

    old_notes = storage.NOTES_DIR
    storage.NOTES_DIR = notes_dir

    # Also update the search module's module-level variable reference
    import trnscrb.search as search_mod

    search_mod.storage.NOTES_DIR = notes_dir

    try:
        create_corpus(notes_dir)

        # Case 1: no filter — all transcripts
        r1 = search.hybrid("billing")
        results.append(
            {
                "input": {"query": "billing", "since": "", "until": "", "speaker": "", "path": ""},
                "results": [
                    {
                        "name": h.name,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "line_start": h.line_start,
                        "timestamp": h.timestamp,
                    }
                    for h in r1.results
                ],
                "vector_available": r1.vector_available,
                "vector_used": r1.vector_used,
                "files_searched": r1.files_searched,
            }
        )

        # Case 2: since 2024-04-01 — excludes Mar meeting
        r2 = search.hybrid("billing", since="2024-04-01")
        results.append(
            {
                "input": {
                    "query": "billing",
                    "since": "2024-04-01",
                    "until": "",
                    "speaker": "",
                    "path": "",
                },
                "results": [
                    {
                        "name": h.name,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "line_start": h.line_start,
                        "timestamp": h.timestamp,
                    }
                    for h in r2.results
                ],
                "vector_available": r2.vector_available,
                "vector_used": r2.vector_used,
                "files_searched": r2.files_searched,
            }
        )

        # Case 3: until 2024-03-31 — excludes Apr+ meetings
        r3 = search.hybrid("billing", until="2024-03-31")
        results.append(
            {
                "input": {
                    "query": "billing",
                    "since": "",
                    "until": "2024-03-31",
                    "speaker": "",
                    "path": "",
                },
                "results": [
                    {
                        "name": h.name,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "line_start": h.line_start,
                        "timestamp": h.timestamp,
                    }
                    for h in r3.results
                ],
                "vector_available": r3.vector_available,
                "vector_used": r3.vector_used,
                "files_searched": r3.files_searched,
            }
        )

        # Case 4: since + until range
        r4 = search.hybrid("billing", since="2024-04-01", until="2024-06-30")
        results.append(
            {
                "input": {
                    "query": "billing",
                    "since": "2024-04-01",
                    "until": "2024-06-30",
                    "speaker": "",
                    "path": "",
                },
                "results": [
                    {
                        "name": h.name,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "line_start": h.line_start,
                        "timestamp": h.timestamp,
                    }
                    for h in r4.results
                ],
                "vector_available": r4.vector_available,
                "vector_used": r4.vector_used,
                "files_searched": r4.files_searched,
            }
        )

        # Case 5: speaker filter — Alice
        r5 = search.hybrid("billing", speaker="Alice")
        results.append(
            {
                "input": {
                    "query": "billing",
                    "since": "",
                    "until": "",
                    "speaker": "Alice",
                    "path": "",
                },
                "results": [
                    {
                        "name": h.name,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "line_start": h.line_start,
                        "timestamp": h.timestamp,
                    }
                    for h in r5.results
                ],
                "vector_available": r5.vector_available,
                "vector_used": r5.vector_used,
                "files_searched": r5.files_searched,
            }
        )

        # Case 6: no vector available (noop index)
        # The Python app uses NoopVectorIndex when available() is False
        search_mod._no_vector = True
        r6 = search.hybrid("billing")
        results.append(
            {
                "input": {"query": "billing", "use_noop_index": True},
                "results": [
                    {
                        "name": h.name,
                        "source": h.source,
                        "score": round(h.score, 6),
                        "line_start": h.line_start,
                        "timestamp": h.timestamp,
                    }
                    for h in r6.results
                ],
                "vector_available": r6.vector_available,
                "vector_used": r6.vector_used,
                "files_searched": r6.files_searched,
            }
        )
        search_mod._no_vector = False

    finally:
        storage.NOTES_DIR = old_notes

    return results


# ── Chunks tests ─────────────────────────────────────────────────────────────


def test_chunks() -> list[dict]:
    """_chunks and _chunks_with_lines on body with varying paragraph sizes."""
    results: list[dict] = []

    # Body with mixed timestamp lines and non-timestamp lines
    body = "Meeting: Test\nDate:    2024-03-15\n\n"
    body += "=" * 60 + "\n\n"
    body += "[Alice]\n"
    # 80 words worth of timestamped lines
    words_for_chunk = (
        "This is a test transcript with enough words to fill a single chunk of "
        "approximately eighty words"
        " for the passage-based search index that we are building for the semantic search system"
    )
    parts = words_for_chunk.split()
    for i, chunk_words in enumerate([parts[j : j + 20] for j in range(0, len(parts), 20)]):
        body += f"  00:{i:02d}:00  " + " ".join(chunk_words) + "\n"
    # Unicode
    body += "  00:04:00  Müller handled the ß and é edge case\n"

    kw_chunks = search._chunks_with_lines(body)
    results.append(
        {
            "input": {"body_length": len(body), "unicode": True},
            "chunks": [
                {"timestamp": c[0], "first": c[1], "last": c[2], "text": c[3]} for c in kw_chunks
            ],
        }
    )

    pure_chunks = semantic_search._chunks(body)
    results.append(
        {
            "input": {"body_length": len(body), "unicode": True},
            "chunks": [{"timestamp": c[0], "text": c[1]} for c in pure_chunks],
        }
    )

    # Edge: empty body
    results.append(
        {
            "input": {"body_length": 0},
            "chunks": list(search._chunks_with_lines("")),
            "pure_chunks": list(semantic_search._chunks("")),
        }
    )

    return results


# ── Date parsing tests ───────────────────────────────────────────────────────


def test_date_parsing() -> list[dict]:
    """Date parsing and fallbacks."""
    results: list[dict] = []

    # Valid dates
    for val in ["2024-03-15", "1999-12-31", "2000-01-01"]:
        d = search._parse_date(val)
        results.append({"input": {"value": val}, "expected": str(d) if d else None})

    # Invalid dates
    for val in ["not-a-date", "2024-13-01", "2024-04-32", "2024/03/15", ""]:
        d = search._parse_date(val)
        results.append({"input": {"value": val}, "expected": str(d) if d else None})

    # _file_date_from: header takes priority over stem
    body_with_header = ["Date: 2024-05-20", "other header line", "Meeting: Test"]
    d1 = search._file_date_from(body_with_header, "2024-03-15_fake")
    results.append(
        {
            "input": {"lines": body_with_header, "stem": "2024-03-15_fake"},
            "expected": d1,
        }
    )

    # _file_date_from: stem fallback when no header date
    body_no_date_header = ["Meeting: Test", "Duration: 00:30"]
    d2 = search._file_date_from(body_no_date_header, "2024-07-01_meeting")
    results.append(
        {
            "input": {"lines": body_no_date_header, "stem": "2024-07-01_meeting"},
            "expected": d2,
        }
    )

    # _file_date_from: no date at all
    d3 = search._file_date_from(["Meeting: Test"], "no_date_here")
    results.append(
        {
            "input": {"lines": ["Meeting: Test"], "stem": "no_date_here"},
            "expected": d3,
        }
    )

    return results


# ── Speaker detection tests ──────────────────────────────────────────────────


def test_speaker_detection() -> list[dict]:
    """_line_speakers and _speaks."""
    results: list[dict] = []

    lines = [
        "[Alice]",
        "  00:00:00  Hello everyone",
        "  00:02:00  Let's start",
        "[Bob]",
        "  00:04:00  I agree",
        "  00:06:00  Let's move on",
        "[Alice]",
        "  00:08:00  Thanks Bob",
        "Some non-timestamped line",
    ]

    speakers = search._line_speakers(lines)
    results.append(
        {
            "input": {"line_count": len(lines)},
            "speakers": speakers,
        }
    )

    # Monkeypatch storage.NOTES_DIR for _speaks
    from trnscrb import storage

    old_notes = storage.NOTES_DIR
    # Fresh temp dir per test: a persistent dir would leak files between tests
    # (test_speaker.txt would inflate files_searched) and between runs.
    notes_dir = Path(tempfile.mkdtemp(prefix="trnscrb-search-"))
    notes_dir.mkdir(exist_ok=True)
    storage.NOTES_DIR = notes_dir

    try:
        # Create a test file for _speaks
        test_file = notes_dir / "test_speaker.txt"
        test_file.write_text("\n".join(lines) + "\n")

        # _speaks: hit region contains Bob
        hit = search.Hit(
            name="test_speaker.txt",
            line_start=6,
            line_end=7,
            text="  00:04:00  I agree",
        )
        r = search._speaks(hit, "bob")
        results.append(
            {
                "input": {
                    "hit_line_start": hit.line_start,
                    "hit_line_end": hit.line_end,
                    "want": "bob",
                },
                "expected": r,
            }
        )

        # _speaks: hit region does not contain Bob
        hit2 = search.Hit(
            name="test_speaker.txt",
            line_start=9,
            line_end=10,
            text="  00:08:00  Thanks Bob",
        )
        r2 = search._speaks(hit2, "bob")
        results.append(
            {
                "input": {
                    "hit_line_start": hit2.line_start,
                    "hit_line_end": hit2.line_end,
                    "want": "bob",
                },
                "expected": r2,
            }
        )

        # _speaks: no line location
        hit3 = search.Hit(name="test.txt", line_start=0, line_end=0, text="")
        r3 = search._speaks(hit3, "bob")
        results.append(
            {
                "input": {"hit_line_start": 0, "want": "bob"},
                "expected": r3,
            }
        )
    finally:
        storage.NOTES_DIR = old_notes

    return results


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    tests = [
        ("search_keyword_rank", test_keyword_rank),
        ("search_rrf_fuse", test_rrf_fuse),
        ("search_hybrid_scoping", test_hybrid_scoping),
        ("search_chunks", test_chunks),
        ("search_date_parsing", test_date_parsing),
        ("search_speaker_detection", test_speaker_detection),
    ]

    for name, fn in tests:
        print(f"Generating {name}...")
        payload = fn()
        dump(f"{name}.json", payload)

    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
