#!/usr/bin/env python3
"""Golden fixtures for the Swift Backlog port.

Runs the real Python backlog functions over a curated corpus and writes JSON
fixtures the Swift test suite compares against.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
from pathlib import Path

# Before importing trnscrb: point HOME at a fresh tempdir.
TMPDIR = tempfile.mkdtemp()
os.environ["HOME"] = TMPDIR
os.environ["TRNSCRB_LOG_DIR"] = TMPDIR

# Add repo root to sys.path so trnscrb is importable.
WORKTREE = Path(__file__).resolve().parents[3]  # swift/Scripts/fixtures → swift → worktree root
sys.path.insert(0, str(WORKTREE))

from trnscrb.recorder import SAMPLE_RATE, _wav_header  # noqa: E402

OUT = WORKTREE / "swift" / "Tests" / "TrnscrbCoreTests" / "Fixtures"


def dump(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({len(json.dumps(payload))} bytes)")


def make_wav_file(path: Path, data_size: int) -> None:
    """Write a WAV file with a placeholder header (no RIFF magic)."""
    with open(path, "wb") as f:
        f.write(_wav_header(SAMPLE_RATE, 1, data_size))
        # Write some dummy audio data
        f.write(b"\x00" * data_size)


def make_valid_wav_file(path: Path, data_size: int) -> None:
    """Write a proper WAV file with RIFF magic."""
    header = _wav_header(SAMPLE_RATE, 1, data_size)
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"\x00" * data_size)


def main() -> None:
    # -------------------------------------------------------- finalize_wav_header
    # Test cases for finalize_wav_header on various synthetic WAV files.

    finalize_cases = []

    # Case 1: zero-length audio (data_size = 0)
    tmp0 = Path(TMPDIR) / "test0.wav"
    make_wav_file(tmp0, 0)
    from trnscrb.backlog import finalize_wav_header  # noqa: E402

    frames0 = finalize_wav_header(tmp0)
    with open(tmp0, "rb") as f:
        header0 = f.read(44)
    finalize_cases.append(
        {
            "name": "zero_audio",
            "data_size": 0,
            "frames_recovered": frames0,
            "header_hex": header0.hex(),
            "header": {
                "riff": header0[0:4].decode("ascii", errors="replace"),
                "file_size": struct.unpack("<I", header0[4:8])[0],
                "data_size": struct.unpack("<I", header0[36:40])[0],
            },
        }
    )

    # Case 2: small audio (1000 bytes)
    tmp1 = Path(TMPDIR) / "test1.wav"
    make_wav_file(tmp1, 1000)
    frames1 = finalize_wav_header(tmp1)
    with open(tmp1, "rb") as f:
        header1 = f.read(44)
    finalize_cases.append(
        {
            "name": "small_audio",
            "data_size": 1000,
            "file_size": 44 + 1000,
            "frames_recovered": frames1,
            "header_hex": header1.hex(),
            "header": {
                "riff": header1[0:4].decode("ascii", errors="replace"),
                "file_size": struct.unpack("<I", header1[4:8])[0],
                "data_size": struct.unpack("<I", header1[36:40])[0],
            },
        }
    )

    # Case 3: medium audio (16000 bytes = 1 second)
    tmp2 = Path(TMPDIR) / "test2.wav"
    make_wav_file(tmp2, 16000)
    frames2 = finalize_wav_header(tmp2)
    with open(tmp2, "rb") as f:
        header2 = f.read(44)
    finalize_cases.append(
        {
            "name": "one_second",
            "data_size": 16000,
            "file_size": 44 + 16000,
            "frames_recovered": frames2,
            "header_hex": header2.hex(),
            "header": {
                "riff": header2[0:4].decode("ascii", errors="replace"),
                "file_size": struct.unpack("<I", header2[4:8])[0],
                "data_size": struct.unpack("<I", header2[36:40])[0],
            },
        }
    )

    # Case 4: already valid WAV (no-op)
    tmp3 = Path(TMPDIR) / "test3.wav"
    make_valid_wav_file(tmp3, 500)
    frames3 = finalize_wav_header(tmp3)
    finalize_cases.append(
        {
            "name": "already_valid",
            "data_size": 500,
            "frames_recovered": frames3,
        }
    )

    # Case 5: idempotent re-finalization
    finalize_wav_header(tmp1)  # re-finalize the small file
    frames5 = finalize_wav_header(tmp1)
    with open(tmp1, "rb") as f:
        header5 = f.read(44)
    finalize_cases.append(
        {
            "name": "idempotent",
            "data_size": 1000,
            "frames_recovered": frames5,
            "header_hex": header5.hex(),
        }
    )

    dump("backlog_finalize_wav_header.json", finalize_cases)

    # ----------------------------------------------------------- WAV header bytes
    # Test the raw header output for various sizes
    header_cases = []
    for data_size in [0, 44, 100, 16000, 160000]:
        hdr = _wav_header(SAMPLE_RATE, 1, data_size)
        header_cases.append(
            {
                "data_size": data_size,
                "total_file_size": 44 + data_size,
                "header_hex": hdr.hex(),
                "header_size": len(hdr),
                "riff_size": struct.unpack("<I", hdr[4:8])[0],
                "fmt_chunk_size": struct.unpack("<I", hdr[16:20])[0],
                "audio_format": struct.unpack("<H", hdr[20:22])[0],
                "channels": struct.unpack("<H", hdr[22:24])[0],
                "sample_rate": struct.unpack("<I", hdr[24:28])[0],
                "byte_rate": struct.unpack("<I", hdr[28:32])[0],
                "block_align": struct.unpack("<H", hdr[32:34])[0],
                "bits_per_sample": struct.unpack("<H", hdr[34:36])[0],
                "data_chunk_size": struct.unpack("<I", hdr[40:44])[0],
            }
        )
    dump("backlog_wav_header.json", header_cases)

    print(f"backlog fixtures written to {OUT}")


if __name__ == "__main__":
    main()
