#!/usr/bin/env python3
"""Golden fixtures for the Swift ``Titles`` port.

Runs the real Python ``trnscrb/titles.py`` over a curated corpus and writes
JSON fixtures the Swift test suite compares against.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Add repo root to sys.path so `trnscrb` imports.
# Script lives at swift/Scripts/fixtures/ — repo root is 3 parents up.
_root = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(_root))

# ------------------------------------------------------------------ helpers

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


# ------------------------------------------------------------------ setup

TMP = tempfile.TemporaryDirectory()
os.environ["HOME"] = TMP.name
os.environ["TRNSCRB_LOG_DIR"] = TMP.name

from trnscrb import titles  # noqa: E402

# ================================================================== is_generic


def _is_generic_cases():
    cases = []

    # Full generic-name list (case-insensitive). sorted(): the source is a
    # set — iteration order is hash-randomized per process, and the fixture
    # order must be deterministic across machines and CI.
    for name in sorted(titles._GENERIC_NAMES):
        cases.append({"input": name, "expected": True})
        cases.append({"input": name.upper(), "expected": True})
        cases.append({"input": name.capitalize(), "expected": True})

    # Near-misses — should be False
    near_misses = [
        "Google Meet 2",
        "meeting-0905",  # matches meeting-<digits> → True
        "Meeting-1549",  # matches (casefold) → True
        "GoogleMeet",  # no space → False
        "Zoom Meeting",  # has extra word → False
        "Microsoft Teams Meeting",  # longer phrase → False
        "Google  Meet",  # double space → still generic after strip
        "  teams  ",  # whitespace
        "",
        "meeting",
        "meeting-0",  # single digit
        "meeting-123456",  # many digits
    ]
    for name in near_misses:
        cases.append({"input": name, "expected": titles.is_generic(name)})

    # None input
    cases.append({"input": None, "expected": True})

    return cases


# ================================================================== from_enrichment


def _from_enrichment_cases():
    cases = []

    # TITLE present, normal
    cases.append(
        {
            "input": "TITLE: Q3 Planning Session\nSome other text",
            "expected": titles.from_enrichment("TITLE: Q3 Planning Session\nSome other text"),
        }
    )
    cases.append(
        {
            "input": "TITLE:  Weekly Sync  ",
            "expected": titles.from_enrichment("TITLE:  Weekly Sync  "),
        }
    )

    # TITLE on first line, no trailing text
    cases.append(
        {
            "input": "TITLE: Team Standup",
            "expected": titles.from_enrichment("TITLE: Team Standup"),
        }
    )

    # Empty TITLE: line, value on next line
    cases.append(
        {
            "input": "TITLE:\nCatch-up on billing pipeline",
            "expected": titles.from_enrichment("TITLE:\nCatch-up on billing pipeline"),
        }
    )
    # Empty TITLE:, empty next line → None
    cases.append(
        {
            "input": "TITLE:\n\nOther stuff",
            "expected": titles.from_enrichment("TITLE:\n\nOther stuff"),
        }
    )

    # No TITLE line
    cases.append(
        {
            "input": "Just some notes without a title",
            "expected": titles.from_enrichment("Just some notes without a title"),
        }
    )
    # Empty enrichment
    cases.append(
        {
            "input": "",
            "expected": titles.from_enrichment(""),
        }
    )
    # None enrichment
    cases.append(
        {
            "input": None,
            "expected": titles.from_enrichment(None),
        }
    )

    # TITLE with markdown
    cases.append(
        {
            "input": "# TITLE: Project Alpha Review",
            "expected": titles.from_enrichment("# TITLE: Project Alpha Review"),
        }
    )

    # TITLE with quotes
    cases.append(
        {
            "input": 'TITLE: "Kubernetes Migration"',
            "expected": titles.from_enrichment('TITLE: "Kubernetes Migration"'),
        }
    )
    # TITLE with trailing period
    cases.append(
        {
            "input": "TITLE: Q3 Planning Session.",
            "expected": titles.from_enrichment("TITLE: Q3 Planning Session."),
        }
    )

    return cases


# ================================================================== local


def _local_cases():
    cases = []

    # Normal keywords, count >= 2
    cases.append(
        {
            "input": [
                {"text": "let's discuss the billing pipeline"},
                {"text": "the billing is delayed again"},
                {"text": "we need a billing solution"},
                {"text": "anything else?"},
            ],
            "expected": titles.local(
                [
                    {"text": "let's discuss the billing pipeline"},
                    {"text": "the billing is delayed again"},
                    {"text": "we need a billing solution"},
                    {"text": "anything else?"},
                ]
            ),
        }
    )

    # Tie-break test: "billing" and "pipeline" both appear 3 times,
    # "billing" was seen first. most_common should order billing first.
    cases.append(
        {
            "input": [
                {"text": "billing pipeline billing pipeline"},
                {"text": "pipeline billing pipeline billing"},
            ],
            "expected": titles.local(
                [
                    {"text": "billing pipeline billing pipeline"},
                    {"text": "pipeline billing pipeline billing"},
                ]
            ),
        }
    )

    # Tie between "kubernetes" and "operator" (both 2), with "the" being
    # stopword-adjacent
    cases.append(
        {
            "input": [
                {"text": "the kubernetes operator upgrade"},
                {"text": "the operator needs a kubernetes patch"},
            ],
            "expected": titles.local(
                [
                    {"text": "the kubernetes operator upgrade"},
                    {"text": "the operator needs a kubernetes patch"},
                ]
            ),
        }
    )

    # Too little signal — words all appear once
    cases.append(
        {
            "input": [
                {"text": "a quick discussion on billing"},
                {"text": "and also pipeline stuff"},
                {"text": "plus kubernetes deployment"},
            ],
            "expected": titles.local(
                [
                    {"text": "a quick discussion on billing"},
                    {"text": "and also pipeline stuff"},
                    {"text": "plus kubernetes deployment"},
                ]
            ),
        }
    )

    # Empty segments list
    cases.append(
        {
            "input": [],
            "expected": titles.local([]),
        }
    )

    # All stopwords — no signal
    cases.append(
        {
            "input": [
                {"text": "the is a quick and easy way"},
                {"text": "we are going to get it done"},
            ],
            "expected": titles.local(
                [
                    {"text": "the is a quick and easy way"},
                    {"text": "we are going to get it done"},
                ]
            ),
        }
    )

    # Unicode keyword: German ß → "größe" (casefold → "größe" in Python,
    # which is different from "groesse" — verify the Python behavior)
    cases.append(
        {
            "input": [
                {"text": "die Größe des Projekts ist wichtig"},
                {"text": "wir brauchen mehr Größe für die Planung"},
            ],
            "expected": titles.local(
                [
                    {"text": "die Größe des projekts ist wichtig"},
                    {"text": "wir brauchen mehr Größe für die Planung"},
                ]
            ),
        }
    )

    # All text is filler/noise — numbers and punctuation only
    cases.append(
        {
            "input": [
                {"text": "123 456 789"},
                {"text": "!!! ??? ..."},
            ],
            "expected": titles.local(
                [
                    {"text": "123 456 789"},
                    {"text": "!!! ??? ..."},
                ]
            ),
        }
    )

    # Exactly 3 qualifying keywords (top[:3] picks all)
    cases.append(
        {
            "input": [
                {"text": "billing pipeline kubernetes"},
                {"text": "billing pipeline kubernetes"},
                {"text": "billing pipeline kubernetes"},
            ],
            "expected": titles.local(
                [
                    {"text": "billing pipeline kubernetes"},
                    {"text": "billing pipeline kubernetes"},
                    {"text": "billing pipeline kubernetes"},
                ]
            ),
        }
    )

    # 4 qualifying keywords but only top 3 picked
    cases.append(
        {
            "input": [
                {"text": "billing pipeline kubernetes operator"},
                {"text": "billing pipeline kubernetes operator"},
                {"text": "billing pipeline kubernetes operator"},
            ],
            "expected": titles.local(
                [
                    {"text": "billing pipeline kubernetes operator"},
                    {"text": "billing pipeline kubernetes operator"},
                    {"text": "billing pipeline kubernetes operator"},
                ]
            ),
        }
    )

    # Words with apostrophe: "it's" → "it" (2 chars, doesn't match {2,})
    # "discussion" → matches
    cases.append(
        {
            "input": [
                {"text": "it's about the discussion of the pipeline"},
                {"text": "the discussion needs a pipeline update"},
            ],
            "expected": titles.local(
                [
                    {"text": "it's about the discussion of the pipeline"},
                    {"text": "the discussion needs a pipeline update"},
                ]
            ),
        }
    )

    # All segments are None-like
    cases.append(
        {
            "input": [{"text": " "}, {"text": ""}],
            "expected": titles.local([{"text": " "}, {"text": ""}]),
        }
    )

    return cases


# ================================================================== _clean


def _clean_cases():
    cases = []

    # Short title, no trailing period
    cases.append(
        {
            "input": "Q3 Planning",
            "expected": titles._clean("Q3 Planning"),
        }
    )

    # Trailing period
    cases.append(
        {
            "input": "Team meeting.",
            "expected": titles._clean("Team meeting."),
        }
    )

    # Multiple trailing periods
    cases.append(
        {
            "input": "Team meeting...",
            "expected": titles._clean("Team meeting..."),
        }
    )

    # Leading/trailing whitespace
    cases.append(
        {
            "input": "  Weekly Sync  ",
            "expected": titles._clean("  Weekly Sync  "),
        }
    )

    # Double spaces → collapsed
    cases.append(
        {
            "input": "Team   Sync",
            "expected": titles._clean("Team   Sync"),
        }
    )

    # Truncated to 60 chars
    cases.append(
        {
            "input": "A" * 100,
            "expected": titles._clean("A" * 100),
        }
    )

    # Truncated to 60 chars with trailing period
    cases.append(
        {
            "input": "A" * 65 + ".",
            "expected": titles._clean("A" * 65 + "."),
        }
    )

    # Quoted title
    cases.append(
        {
            "input": '"Kubernetes Migration"',
            "expected": titles._clean('"Kubernetes Migration"'),
        }
    )

    # Title with apostrophe
    cases.append(
        {
            "input": "It's a Test",
            "expected": titles._clean("It's a Test"),
        }
    )

    # Empty string
    cases.append(
        {
            "input": "",
            "expected": titles._clean(""),
        }
    )

    # All whitespace
    cases.append(
        {
            "input": "   ",
            "expected": titles._clean("   "),
        }
    )

    # Just a period
    cases.append(
        {
            "input": ".",
            "expected": titles._clean("."),
        }
    )

    # Unicode title
    cases.append(
        {
            "input": "Café ☕ Planning",
            "expected": titles._clean("Café ☕ Planning"),
        }
    )

    # Long title with internal punctuation
    cases.append(
        {
            "input": "Q3 — Planning & Pipeline Migration Update.",
            "expected": titles._clean("Q3 — Planning & Pipeline Migration Update."),
        }
    )

    return cases


# ================================================================== main


def main() -> None:
    print("Generating Titles fixtures...")

    dump("titles_is_generic.json", _is_generic_cases())
    dump("titles_from_enrichment.json", _from_enrichment_cases())
    dump("titles_local.json", _local_cases())
    dump("titles_clean.json", _clean_cases())

    print(f"fixtures written to {OUT}")
    TMP.cleanup()


if __name__ == "__main__":
    main()
