#!/usr/bin/env python3
"""Golden fixtures for the Swift ``Voiceprints`` port.

Runs CPython's ``trnscrb/voiceprints`` over a curated corpus and writes JSON
fixtures that the Swift test suite compares against.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# Point HOME to a temp dir before importing trnscrb modules.
tmpdir = tempfile.mkdtemp()
os.environ["HOME"] = tmpdir
os.environ["TRNSCRB_LOG_DIR"] = tmpdir

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from trnscrb import voiceprints  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"

# ---- Helpers ----------------------------------------------------------

_dumped: list[str] = []


def dump(name: str, payload) -> None:
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _dumped.append(path.name)
    print(f"  {path.name} ({path.stat().st_size} bytes)")


# ---- Helpers ----------------------------------------------------------


_now_ref: datetime | None = None


def _set_now(dt: datetime) -> None:
    global _now_ref
    _now_ref = dt

    # Create a replacement class that shadows voiceprints.datetime
    class _MockDT:
        @staticmethod
        def now():
            return _now_ref if _now_ref else datetime.now()

    voiceprints.datetime = _MockDT  # type: ignore[assignment]


def _set_thresholds(threshold: float = 0.75, margin: float = 0.10) -> None:
    """Override the settings getter so thresholds are deterministic."""
    voiceprints.settings.get = lambda key: {
        "voice_match_threshold": threshold,
        "voice_match_margin": margin,
    }.get(key)


# ---- Fixtures ---------------------------------------------------------


def main() -> None:
    # 1. Empty store load
    _set_now(datetime(2024, 1, 15, 10, 30, 0))
    _set_thresholds()
    store = voiceprints.load()
    dump("vp_load_empty.json", store)

    # 2. Save and re-load (round-trip)
    voiceprints._save(store)
    loaded = voiceprints.load()
    dump("vp_load_save_roundtrip.json", loaded)

    # 3. Store with multiple voices, floats, metadata, long German name
    _set_now(datetime(2024, 6, 20, 14, 0, 0))
    _set_thresholds(0.75, 0.10)
    # Manually construct a store with several voices
    store2: dict = json.loads(json.dumps(store))  # deep copy
    store2["model"] = "pyannote/speaker-diarization-3.1"
    store2["space"] = "embedding"
    store2["voices"] = {
        "voice-1": {
            "vector": [0.1, 0.2, 0.3, 0.4],
            "name": "Alice",
            "observations": 5,
            "speech_secs": 240.5,
            "seen": [
                {
                    "meeting": "2024-05-01 planning",
                    "label": "Alice",
                    "secs": 45.0,
                    "at": "2024-05-01T10:00:00",
                },
                {
                    "meeting": "2024-06-01 sprint review",
                    "label": "Alice",
                    "secs": 80.0,
                    "at": "2024-06-01T14:00:00",
                },
            ],
            "updated_at": "2024-06-01T14:00:00",
        },
        "voice-2": {
            "vector": [-0.1, 0.3, -0.2, 0.5],
            "name": "",
            "observations": 1,
            "speech_secs": 200.0,
            "seen": [],
            "updated_at": "",
        },
        "voice-3": {
            "vector": [0.01, 0.02, 0.03, 0.04],
            "name": "Dr. Müller-Straße",
            "observations": 3,
            "speech_secs": 150.7,
            "seen": [
                {
                    "meeting": "2024-03-15 kickoff",
                    "label": "SPEAKER_02",
                    "secs": 50.0,
                    "at": "2024-03-15T09:00:00",
                },
                {
                    "meeting": "2024-05-01 planning",
                    "label": "SPEAKER_02",
                    "secs": 60.0,
                    "at": "2024-05-01T10:00:00",
                },
            ],
            "updated_at": "2024-05-01T10:00:00",
        },
    }
    store2["next_id"] = 4
    dump("vp_store_multi_voice.json", store2)

    # 4. Match — above threshold
    _set_now(datetime(2024, 7, 1, 12, 0, 0))
    _set_thresholds(0.75, 0.10)
    vec_a = [0.1, 0.2, 0.3, 0.4]
    best_id_a, best_score_a = voiceprints.match(vec_a, store2)
    dump(
        "vp_match_above_threshold.json",
        {"vector": vec_a, "name": best_id_a, "score": best_score_a},
    )

    # 5. Match — below threshold
    vec_far = [0.9, -0.8, 0.7, -0.6]
    best_id_far, best_score_far = voiceprints.match(vec_far, store2)
    dump(
        "vp_match_below_threshold.json",
        {"vector": vec_far, "name": best_id_far, "score": best_score_far},
    )

    # 6. Match — empty store
    best_id_empty, best_score_empty = voiceprints.match([0.1, 0.2, 0.3, 0.4], {})
    dump("vp_match_empty_store.json", {"name": best_id_empty, "score": best_score_empty})

    # 7. Match — unknown voice (no data param)
    _set_now(datetime(2024, 7, 1, 12, 0, 0))
    best_id_unknown, best_score_unknown = voiceprints.match([0.5, 0.5, 0.5, 0.5])
    dump("vp_match_unknown_voice.json", {"name": best_id_unknown, "score": best_score_unknown})

    # 8. Match — ambiguous (two close candidates)
    ambiguous_store: dict = json.loads(json.dumps(store))
    ambiguous_store["voices"] = {
        "voice-1": {
            "vector": [0.5, 0.0, 0.0, 0.0],
            "name": "X",
            "observations": 1,
            "speech_secs": 200.0,
            "seen": [],
            "updated_at": "2024-01-01T00:00:00",
        },
        "voice-2": {
            "vector": [0.51, 0.01, 0.0, 0.0],
            "name": "Y",
            "observations": 1,
            "speech_secs": 200.0,
            "seen": [],
            "updated_at": "2024-01-01T00:00:00",
        },
    }
    ambiguous_store["next_id"] = 3
    best_id_amb, best_score_amb = voiceprints.match([0.5, 0.0, 0.0, 0.0], ambiguous_store)
    dump("vp_match_ambiguous.json", {"name": best_id_amb, "score": best_score_amb})

    # 9. Observe — new voice (founding)
    _set_now(datetime(2024, 1, 15, 10, 30, 0))
    _set_thresholds(0.75, 0.10)
    new_store = json.loads(json.dumps(store))
    voiceprints._save(new_store)
    result_id = voiceprints.observe(
        [0.3, 0.3, 0.3, 0.3],
        model="pyannote",
        speech_secs=200.0,
        meeting="2024-01-15 standup",
        label="SPEAKER_01",
        space="embedding",
    )
    store_after_observe = voiceprints.load()
    dump(
        "vp_observe_new_voice.json",
        {
            "result_id": result_id,
            "store": store_after_observe,
        },
    )

    # 10. Observe — below MIN_ENROLL_SECS (should reject)
    result_low = voiceprints.observe(
        [0.3, 0.3, 0.3, 0.3],
        model="pyannote",
        speech_secs=30.0,
        meeting="2024-01-15 standup",
        label="SPEAKER_01",
        space="embedding",
    )
    dump("vp_observe_below_enroll.json", {"result": result_low})

    # 11. Observe — below founding_secs but above enroll (should reject founding)
    _set_now(datetime(2024, 1, 15, 10, 30, 0))
    new_store2 = json.loads(json.dumps(store))
    voiceprints._save(new_store2)
    result_mid = voiceprints.observe(
        [0.3, 0.3, 0.3, 0.3],
        model="pyannote",
        speech_secs=100.0,  # between 60 and 180
        meeting="2024-01-15 standup",
        label="SPEAKER_01",
        space="embedding",
    )
    store_after_mid = voiceprints.load()
    dump(
        "vp_observe_below_founding.json",
        {
            "result": result_mid,
            "store": store_after_mid,
        },
    )

    # 12. Observe — zero vector
    result_zero = voiceprints.observe(
        [0.0, 0.0, 0.0, 0.0],
        model="pyannote",
        speech_secs=200.0,
        meeting="test",
        label="SPEAKER_01",
        space="embedding",
    )
    dump("vp_observe_zero_vector.json", {"result": result_zero})

    # 13. Observe — NaN vector
    result_nan = voiceprints.observe(
        [float("nan"), 0.3, 0.3, 0.3],
        model="pyannote",
        speech_secs=200.0,
        meeting="test",
        label="SPEAKER_01",
        space="embedding",
    )
    dump("vp_observe_nan_vector.json", {"result": result_nan})

    # 14. Observe — existing voice match (centroid update)
    _set_now(datetime(2024, 2, 1, 10, 0, 0))
    voiceprints._save(store2)  # store with Alice (model=pyannote/speaker-diarization-3.1)
    result_match = voiceprints.observe(
        [0.11, 0.21, 0.31, 0.41],  # close to Alice
        model="pyannote/speaker-diarization-3.1",
        speech_secs=100.0,
        meeting="2024-02-01 follow-up",
        label="SPEAKER_01",
        space="embedding",
    )
    store_after_match = voiceprints.load()
    dump(
        "vp_observe_existing_match.json",
        {
            "result_id": result_match,
            "store": store_after_match,
        },
    )

    # 15. _survivor — named wins
    surv_test: dict = {
        "voices": {
            "voice-1": {"name": "Alice", "observations": 2},
            "voice-2": {"name": "", "observations": 5},
        }
    }
    surv = voiceprints._survivor(surv_test, "voice-1", "voice-2")
    dump("vp_survivor_named_wins.json", {"a": "voice-1", "b": "voice-2", "survivor": surv})

    # 16. _survivor — more observations wins
    surv_test2: dict = {
        "voices": {
            "voice-1": {"name": "", "observations": 3},
            "voice-2": {"name": "", "observations": 7},
        }
    }
    surv2 = voiceprints._survivor(surv_test2, "voice-1", "voice-2")
    dump("vp_survivor_observations_wins.json", {"a": "voice-1", "b": "voice-2", "survivor": surv2})

    # 17. _survivor — tie-break shortest id
    surv_test3: dict = {
        "voices": {
            "voice-1": {"name": "", "observations": 3},
            "voice-2": {"name": "", "observations": 3},
        }
    }
    surv3 = voiceprints._survivor(surv_test3, "voice-1", "voice-2")
    dump("vp_survivor_tie_shortest.json", {"a": "voice-1", "b": "voice-2", "survivor": surv3})

    # 18. _survivor — tie-break lexicographic (voice-10 < voice-2)
    surv_test4: dict = {
        "voices": {
            "voice-10": {"name": "", "observations": 3},
            "voice-2": {"name": "", "observations": 3},
        }
    }
    surv4 = voiceprints._survivor(surv_test4, "voice-10", "voice-2")
    dump("vp_survivor_tie_lex.json", {"a": "voice-10", "b": "voice-2", "survivor": surv4})

    # 19. merge — successful (same name or unnamed)
    merge_test: dict = json.loads(json.dumps(store2))
    merged = voiceprints.merge(merge_test, keep="voice-1", absorb="voice-2")
    dump(
        "vp_merge_success.json",
        {
            "result": merged,
            "store": merge_test,
        },
    )

    # 20. merge — different names (refused)
    merge_test2: dict = json.loads(json.dumps(store2))
    merged2 = voiceprints.merge(merge_test2, keep="voice-1", absorb="voice-3")
    dump("vp_merge_different_names.json", {"result": merged2, "store": merge_test2})

    # 21. merge — keep=absorb (no-op)
    merge_test3: dict = json.loads(json.dumps(store2))
    merged3 = voiceprints.merge(merge_test3, keep="voice-1", absorb="voice-1")
    dump("vp_merge_same_id.json", {"result": merged3})

    # 22. dedupe — single pair
    dedupe_store: dict = {
        "voices": {
            "voice-1": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "X",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
            "voice-2": {
                "vector": [0.505, 0.01, 0.0, 0.0],
                "name": "Y",
                "observations": 2,
                "speech_secs": 150.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
        },
        "next_id": 3,
    }
    result_dedupe = voiceprints.dedupe(dedupe_store, similarity=0.90, move_samples=False)
    dump(
        "vp_dedupe_single_pair.json",
        {
            "result": result_dedupe,
            "store": dedupe_store,
        },
    )

    # 23. dedupe — no duplicates
    no_dup_store: dict = {
        "voices": {
            "voice-1": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "X",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
            "voice-2": {
                "vector": [0.0, 0.5, 0.0, 0.0],
                "name": "Y",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
        },
        "next_id": 3,
    }
    result_no_dup = voiceprints.dedupe(no_dup_store, similarity=0.90, move_samples=False)
    dump("vp_dedupe_no_duplicates.json", {"result": result_no_dup, "store": no_dup_store})

    # 24. merge_duplicates dry run
    merge_dup_store: dict = {
        "voices": {
            "voice-1": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "X",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
            "voice-2": {
                "vector": [0.505, 0.01, 0.0, 0.0],
                "name": "Y",
                "observations": 2,
                "speech_secs": 150.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
        },
        "next_id": 3,
    }
    voiceprints._save(merge_dup_store)
    result_dry = voiceprints.merge_duplicates(similarity=0.90, dry_run=True)
    dump(
        "vp_merge_duplicates_dry_run.json",
        {
            "result": result_dry,
        },
    )

    # 25. summary — with voices
    voiceprints._save(store2)
    summary = voiceprints.summary()
    dump("vp_summary_multi_voice.json", summary)

    # 26. summary — empty
    empty_s = json.loads(json.dumps(store))
    voiceprints._save(empty_s)
    summary_empty = voiceprints.summary()
    dump("vp_summary_empty.json", summary_empty)

    # 27. name_voice
    voiceprints._save(store2)
    named = voiceprints.name_voice("voice-2", "Bob")
    store_named = voiceprints.load()
    dump(
        "vp_name_voice.json",
        {
            "result": named,
            "store": store_named,
        },
    )

    # 28. find_by_name
    found = voiceprints.find_by_name("Dr. Müller-Straße")
    dump("vp_find_by_name.json", {"name": "Dr. Müller-Straße", "found": found})

    # 29. find_by_name — not found
    not_found = voiceprints.find_by_name("Nobody")
    dump("vp_find_by_name_not_found.json", {"name": "Nobody", "found": not_found})

    # 30. forget
    voiceprints._save(store2)
    forgotten = voiceprints.forget("voice-2")
    store_forget = voiceprints.load()
    dump("vp_forget.json", {"result": forgotten, "store": store_forget})

    # 31. prune — dry run with old voice
    _set_now(datetime(2024, 8, 1, 12, 0, 0))
    prune_store: dict = {
        "voices": {
            "voice-1": {
                "vector": [0.1, 0.2, 0.3, 0.4],
                "name": "",
                "observations": 1,
                "speech_secs": 100.0,
                "seen": [],
                "updated_at": "2024-5-01T10:00:00",
            },
            "voice-2": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "Named",
                "observations": 1,
                "speech_secs": 100.0,
                "seen": [],
                "updated_at": "2024-5-01T10:00:00",
            },
        },
        "next_id": 3,
    }
    voiceprints._save(prune_store)
    result_prune_dry = voiceprints.prune(max_age_days=30, dry_run=True)
    dump("vp_prune_dry_run.json", {"result": result_prune_dry})

    # 32. prune — actual (dry_run=false with old voice)
    _set_now(datetime(2024, 8, 1, 12, 0, 0))
    result_prune = voiceprints.prune(max_age_days=30, dry_run=False)
    store_after_prune = voiceprints.load()
    dump(
        "vp_prune_actual.json",
        {
            "result": result_prune,
            "store": store_after_prune,
        },
    )

    # 33. speech_by_speaker
    turns = [
        {"speaker": "Alice", "start": 0, "end": 30.0},
        {"speaker": "Bob", "start": 30, "end": 60.0},
        {"speaker": "Alice", "start": 60, "end": 100.0},
        {"speaker": None, "start": 100, "end": 110.0},
    ]
    speech = voiceprints.speech_by_speaker(turns)
    dump("vp_speech_by_speaker.json", speech)

    # 34. enrolment_health — some learned
    health_ok = voiceprints.enrolment_health(learned=["voice-1"], turns=turns)
    dump("vp_enrolment_health_ok.json", {"ok": health_ok[0], "detail": health_ok[1]})

    # 35. enrolment_health — nobody spoke long enough
    turns_short = [
        {"speaker": "Alice", "start": 0, "end": 30.0},
        {"speaker": "Bob", "start": 30, "end": 45.0},
    ]
    health_no_enroll = voiceprints.enrolment_health(learned=[], turns=turns_short)
    dump(
        "vp_enrolment_health_no_enroll.json",
        {"ok": health_no_enroll[0], "detail": health_no_enroll[1]},
    )

    # 36. enrolment_health — spoke but none enrolled
    turns_long = [
        {"speaker": "Alice", "start": 0, "end": 300.0},
    ]
    health_spoke_not_enrolled = voiceprints.enrolment_health(learned=[], turns=turns_long)
    dump(
        "vp_enrolment_health_spoke_not_enrolled.json",
        {"ok": health_spoke_not_enrolled[0], "detail": health_spoke_not_enrolled[1]},
    )

    # 37. _migrate — v1 store with prints
    v1_store = {
        "version": 1,
        "model": "old-model",
        "prints": {
            "Alice": {
                "vector": [0.1, 0.2, 0.3],
                "enrollments": 5,
                "speech_secs": 300.0,
                "updated_at": "2024-01-01",
            },
            "Bob": {
                "vector": [0.4, 0.5, 0.6],
                "enrollments": 3,
                "speech_secs": 150.0,
                "updated_at": "2024-02-01",
            },
        },
    }
    migrated = voiceprints._migrate(v1_store)
    dump("vp_migrate_v1.json", migrated)

    # 38. _migrate — v1 store with empty prints
    v1_empty = {"version": 1, "model": "old", "prints": {}}
    migrated_empty = voiceprints._migrate(v1_empty)
    dump("vp_migrate_v1_empty.json", migrated_empty)

    # 39. _migrate — v1 store with missing keys
    v1_partial = {
        "version": 1,
        "model": "x",
        "prints": {
            "Alice": {"vector": [0.1, 0.2]},
            "Bob": {"vector": []},
        },
    }
    migrated_partial = voiceprints._migrate(v1_partial)
    dump("vp_migrate_v1_partial.json", migrated_partial)

    # 40. match — with duplicate similarity (two copies of same voice)
    dup_store: dict = {
        "voices": {
            "voice-1": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "X",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
            "voice-2": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "X",
                "observations": 2,
                "speech_secs": 150.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
        },
        "next_id": 3,
    }
    dup_match = voiceprints.match([0.5, 0.0, 0.0, 0.0], dup_store)
    dump("vp_match_duplicate_voices.json", {"name": dup_match[0], "score": dup_match[1]})

    # 41. match — founding age gate (margin fails but would match if not ambiguous)
    _set_now(datetime(2024, 1, 15, 10, 30, 0))
    _set_thresholds(0.75, 0.10)
    margin_store: dict = {
        "voices": {
            "voice-1": {
                "vector": [0.5, 0.0, 0.0, 0.0],
                "name": "A",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
            "voice-2": {
                "vector": [0.45, 0.05, 0.0, 0.0],
                "name": "B",
                "observations": 3,
                "speech_secs": 200.0,
                "seen": [],
                "updated_at": "2024-01-01T00:00:00",
            },
        },
        "next_id": 3,
    }
    margin_match = voiceprints.match([0.5, 0.0, 0.0, 0.0], margin_store)
    dump("vp_match_margin_fail.json", {"name": margin_match[0], "score": margin_match[1]})

    print(f"\nWrote {len(_dumped)} fixture files to {OUT}")


if __name__ == "__main__":
    main()
