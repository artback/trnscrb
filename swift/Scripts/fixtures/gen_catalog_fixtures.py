#!/usr/bin/env python3
"""Golden fixtures for the Swift Catalog port.

Runs the real Python catalog functions over a curated corpus and writes JSON
fixtures the Swift test suite compares against.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Before importing trnscrb: point HOME at a fixed path so the repo_dir
# fixtures are byte-identical on every machine — a mkdtemp name would drift
# per run and fail the CI fixture-drift job.
TMPDIR = "/tmp/trnscrb-catalog-fixture-home"
os.makedirs(TMPDIR, exist_ok=True)
os.environ["HOME"] = TMPDIR
os.environ["TRNSCRB_LOG_DIR"] = TMPDIR

# Add repo root to sys.path so trnscrb is importable.
WORKTREE = Path(__file__).resolve().parents[3]  # swift/Scripts/fixtures → swift → worktree root
sys.path.insert(0, str(WORKTREE))

from trnscrb.catalog import (  # noqa: E402
    CATALOG,
    configured_entries,
    disk_size,
    recommend,
    verify,
    verify_all,
)
from trnscrb.catalog import _entry_by_id as entry_by_id  # noqa: E402
from trnscrb.catalog import _repo_dir as repo_dir  # noqa: E402

OUT = WORKTREE / "swift" / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


def main() -> None:
    # ---------------------------------------------------------- recommend matrix
    rec_cases = [
        # Apple Silicon, low RAM (8 GB)
        {"apple_silicon": True, "ram_gb": 8.0},
        # Apple Silicon, medium RAM (16 GB)
        {"apple_silicon": True, "ram_gb": 16.0},
        # Apple Silicon, high RAM (32 GB)
        {"apple_silicon": True, "ram_gb": 32.0},
        # Intel, low RAM (4 GB)
        {"apple_silicon": False, "ram_gb": 4.0},
        # Intel, medium RAM (8 GB)
        {"apple_silicon": False, "ram_gb": 8.0},
        # Intel, high RAM (16 GB)
        {"apple_silicon": False, "ram_gb": 16.0},
        # Intel, very high RAM (64 GB)
        {"apple_silicon": False, "ram_gb": 64.0},
        # Very constrained (2 GB) — should fall back to whisper-tiny
        {"apple_silicon": False, "ram_gb": 2.0},
        # Apple Silicon, minimal (6 GB)
        {"apple_silicon": True, "ram_gb": 6.0},
        # Fixed constrained profile: the facts=None path probes the live
        # machine (machine_facts) and would drift per host, so the
        # constrained fallback branch is pinned instead.
        {"apple_silicon": True, "ram_gb": 1.0},
    ]
    rec_results = []
    for facts in rec_cases:
        result = recommend(facts)
        rec_results.append({"facts": facts, "result": result})
    dump("catalog_recommend.json", rec_results)

    # ----------------------------------------------------- configured_entries
    entry_configs = [
        {"transcription_backend": "auto", "model_size": "small"},
        {"transcription_backend": "parakeet", "model_size": "small"},
        {"transcription_backend": "qwen3", "model_size": "small"},
        {"transcription_backend": "whisper", "model_size": "medium"},
        {"transcription_backend": "voxtral", "model_size": "large-v3"},
        {"transcription_backend": "auto", "model_size": "tiny"},
        {"transcription_backend": "auto", "model_size": "large-v3"},
        # Custom parakeet model id
        {
            "transcription_backend": "parakeet",
            "model_size": "small",
            "parakeet_model_id": "custom/parakeet-model",
        },
        # Empty settings (defaults)
        {},
    ]
    ce_results = []
    for cfg in entry_configs:
        entries = configured_entries(cfg)
        ce_results.append({"settings": cfg, "entries": entries})
    dump("catalog_configured_entries.json", ce_results)

    # ------------------------------------------------------------- verify_all
    # verify_all on empty cache (nothing downloaded)
    all_results = verify_all()
    dump("catalog_verify_all.json", all_results)

    # --------------------------------------------------------- hash fixture
    # Write a known-vector file and compute its sha256
    test_data = b"hello world"
    sha256 = __import__("hashlib").sha256(test_data).hexdigest()
    hash_result = {"data": test_data.hex(), "sha256": sha256}
    dump("catalog_sha256_vector.json", hash_result)

    # -------------------------------------------------------- repo_dir paths
    repo_paths = []
    for entry in CATALOG[:3]:
        rd = repo_dir(entry)
        repo_paths.append(
            {
                "entry_id": entry["id"],
                "source": entry["source"],
                "repo_dir": str(rd),
            }
        )
    dump("catalog_repo_dir.json", repo_paths)

    # ----------------------------------------------------------- disk_size zero
    # All entries should report 0 in an empty cache
    ds_results = []
    for entry in CATALOG:
        ds = disk_size(entry)
        ds_results.append({"entry_id": entry["id"], "size_bytes": ds})
    dump("catalog_disk_size.json", ds_results)

    # -------------------------------------------------------- verify individual
    # verify for a few entries in empty cache
    verify_results = []
    for entry in CATALOG[:5]:
        v = verify(entry)
        verify_results.append({"entry_id": entry["id"], "result": v})
    dump("catalog_verify.json", verify_results)

    # ------------------------------------------------------- entry_by_id lookup
    lookup = []
    for eid in ["parakeet-tdt-0.6b-v3", "whisper-tiny", "nonexistent-model"]:
        e = entry_by_id(eid)
        lookup.append({"id": eid, "found": e is not None, "entry": e})
    dump("catalog_entry_lookup.json", lookup)

    # ---------------------------------------------------- recommend defaults
    # Verify that the fallback to whisper-tiny works
    fallback = recommend({"apple_silicon": True, "ram_gb": 1.0})
    dump("catalog_recommend_fallback.json", [fallback])

    print(f"catalog fixtures written to {OUT}")


if __name__ == "__main__":
    main()
