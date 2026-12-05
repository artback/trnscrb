#!/usr/bin/env python3
"""Golden fixtures for the Swift ``Difflib`` port.

Runs CPython's ``difflib`` (``SequenceMatcher`` + ``get_close_matches``) over
a curated corpus and writes JSON fixtures the Swift test suite compares
against. This pins the exact algorithm, including the autojunk popular-element
heuristic and the ``heapq.nlargest`` tie-breaks.

Run (only when the algorithm under test changes, which it will not):
    python3 swift/Scripts/fixtures/difflib.py
"""

from __future__ import annotations

import difflib
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


def pair_case(a, b, autojunk: bool = True) -> dict:
    s = difflib.SequenceMatcher(None, a, b, autojunk=autojunk)
    return {
        "input": {"a": a, "b": b, "autojunk": autojunk},
        "expected": {
            "ratio": s.ratio(),
            "quick_ratio": s.quick_ratio(),
            "real_quick_ratio": s.real_quick_ratio(),
            "matching_blocks": [list(m) for m in s.get_matching_blocks()],
            "opcodes": [
                {"tag": tag, "i1": i1, "i2": i2, "j1": j1, "j2": j2}
                for tag, i1, i2, j1, j2 in s.get_opcodes()
            ],
        },
    }


def close_case(word, possibilities, n: int, cutoff: float) -> dict:
    return {
        "input": {"word": word, "possibilities": possibilities, "n": n, "cutoff": cutoff},
        "expected": difflib.get_close_matches(word, possibilities, n=n, cutoff=cutoff),
    }


def main() -> None:
    # ------------------------------------------------------------- word pairs
    sentences = [
        "we ship on friday after the review",
        "the agenda is billing then scheduling then done",
        "I think we should look at the onboarding flow again",
        "poly cloud was mentioned in the hivenet standup",
        "kubernetes upgrades are blocked by the gpu operator",
    ]
    words_of = lambda s: s.split()  # noqa: E731

    pairs: list[dict] = []
    # identical
    w = words_of(sentences[0])
    pairs.append(pair_case(w, list(w)))
    # one word off
    w2 = list(w)
    w2[2] = "monday"
    pairs.append(pair_case(w, w2))
    # the compound-product case: one-for-many and many-for-one
    pairs.append(pair_case(["policloud"], ["poly", "cloud"]))
    pairs.append(pair_case(["poly", "cloud"], ["policloud"]))
    pairs.append(pair_case(["policloud"], ["poli", "cloud"]))
    pairs.append(pair_case(["policloud"], ["policloud", "x"]))
    # empty / single
    pairs.append(pair_case([], []))
    pairs.append(pair_case([], ["a"]))
    pairs.append(pair_case(["a"], []))
    pairs.append(pair_case(["a"], ["a"]))
    pairs.append(pair_case(["a"], ["b"]))
    # disjoint
    pairs.append(pair_case(words_of(sentences[0]), words_of(sentences[4])))
    # autojunk stress: len(b) >= 200 and one element over count/100+1
    pairs.append(pair_case(["the"] * 250, ["the"] * 249))
    pairs.append(pair_case(["the"] * 250, ["the"] * 249, autojunk=False))
    base = (words_of(sentences[1]) * 40)[:300]
    mut = list(base)
    mut[100] = "zapped"
    mut[200] = "zapped"
    pairs.append(pair_case(base, mut))
    pairs.append(pair_case(base, mut, autojunk=False))
    # deterministic random pairs (fixed seed: portable across platforms)
    rng = random.Random(42)
    vocab = [
        "the",
        "and",
        "then",
        "meeting",
        "billing",
        "onboarding",
        "kubernetes",
        "hivenet",
        "standup",
        "review",
        "ship",
        "blocker",
        "operator",
        "gpu",
        "vault",
        "flux",
        "migration",
        "customer",
        "invoice",
        "quota",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "juliet",
    ]
    for _ in range(12):
        la = rng.randint(10, 260)
        lb = rng.randint(10, 260)
        a = [rng.choice(vocab) for _ in range(la)]
        b = list(a[:lb]) if lb <= len(a) else a + [rng.choice(vocab) for _ in range(lb - len(a))]
        for _ in range(rng.randint(0, 8)):  # local edits
            if b:
                i = rng.randrange(len(b))
                if rng.random() < 0.6:
                    b[i] = rng.choice(vocab)
                else:
                    del b[i]
        pairs.append(pair_case(a, b))
        pairs.append(pair_case(a, b, autojunk=False))
    dump("difflib_pairs.json", pairs)

    # ------------------------------------------------------ character-level
    char_cases = [
        close_case(
            "policloud",
            ["policloud", "poly cloud", "policlouds", "poli cloud", "cloud", "polyclo"],
            n=3,
            cutoff=0.6,
        ),
        # exact tie on ratio: nlargest must pick by element comparison
        close_case("cat", ["act", "bat", "cat", "tac"], n=1, cutoff=0.6),
        close_case("cat", ["act", "bat", "cat", "tac"], n=4, cutoff=0.6),
        close_case("kubernetes", ["kubernets", "kubernetes", "kubernet", "kube"], n=1, cutoff=0.6),
        close_case("meeting", ["meeting", "meetings", "meet", "meeting."], n=3, cutoff=0.9),
        close_case("meeting", ["meeting", "meetings", "meet"], n=3, cutoff=1.0),
        close_case("trnscrb", ["trnscrb", "transcrib", "trnscrbx", "unrelated"], n=2, cutoff=0.0),
        close_case("straße", ["strasse", "straße", "Strasse", "strasse."], n=3, cutoff=0.6),
        close_case("café ☕", ["café", "café ☕", "cafe ☕", "coffee ☕"], n=3, cutoff=0.6),
        close_case("", ["a", ""], n=2, cutoff=0.0),
        close_case("aaaa", ["a", "aa", "aaa", "aaaa", "aaaaa"], n=3, cutoff=0.6),
    ]
    dump("difflib_close_char.json", char_cases)

    # ------------------------------------------------------- word-sequence
    word_cases = [
        close_case(
            ["the", "quick", "brown", "fox"],
            [
                ["the", "quick", "brown", "fox"],
                ["the", "quick", "brun", "fox"],
                ["the", "quick", "fox"],
                ["a", "very", "different", "sentence"],
            ],
            n=2,
            cutoff=0.7,
        ),
        close_case(
            ["ship", "on", "friday"],
            [["ship", "on", "friday"], ["ship", "on", "monday"], ["ship", "friday"]],
            n=3,
            cutoff=0.6,
        ),
        close_case(["x"], [["x"], ["y"], ["xx"], ["x"]], n=3, cutoff=0.5),
    ]
    dump("difflib_close_words.json", word_cases)

    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
