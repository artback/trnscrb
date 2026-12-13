#!/usr/bin/env python3
"""Export the semantic-search sentence encoder to ONNX for the Swift CLI.

The Swift ``ONNXVectorIndex`` loads exactly one graph from
``~/.config/trnscrb/models/search_embed.onnx`` and calls the tokenized
``embed`` path in ``Sources/TrnscrbONNX``: two inputs named ``input_ids``
(int64) and ``attention_mask`` (int32), one output holding the pooled
sentence embedding. That contract is narrower than a stock
sentence-transformers export, so this script wraps all-MiniLM-L6-v2 with
the same pooling and normalisation ``SentenceTransformer.encode`` applies
and bakes them into the graph:

    last_hidden_state -> attention-mask mean pool -> L2 normalise

The result is byte-for-byte compatible with the vectors already in
``search_vectors.npy`` (both are L2-normalised, so a dot product is
cosine similarity).

Usage:
    python swift/Scripts/export_search_embed.py [--out DIR]

Requires: torch, transformers, onnx, onnxruntime, sentence-transformers.
Writes ``search_embed.onnx`` and copies the model's ``vocab.txt`` next to
it; the Swift tokenizer reads the vocab from the same directory.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
MAX_SEQ_LEN = 256


class PooledEncoder:
    """Transformer + mean pooling + L2 normalise, as a torch Module."""

    @staticmethod
    def build(model_id: str):
        import torch
        import torch.nn as nn
        from transformers import AutoModel

        class _Wrapper(nn.Module):
            def __init__(self, transformer):
                super().__init__()
                self.transformer = transformer

            def forward(self, input_ids, attention_mask):
                mask = attention_mask.long()
                out = self.transformer(input_ids=input_ids, attention_mask=mask)
                hidden = out.last_hidden_state
                maskf = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * maskf).sum(dim=1) / maskf.sum(dim=1).clamp(min=1e-9)
                return torch.nn.functional.normalize(pooled, p=2, dim=1)

        transformer = AutoModel.from_pretrained(model_id, attn_implementation="eager")
        transformer.eval()
        return _Wrapper(transformer).eval()


def export(out_dir: Path) -> Path:
    import torch
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    model = PooledEncoder.build(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    dummy_ids = torch.zeros((1, 12), dtype=torch.long)
    dummy_mask = torch.ones((1, 12), dtype=torch.int32)
    onnx_path = out_dir / "search_embed.onnx"

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["sentence_embedding"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "sentence_embedding": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    vocab_src = Path(tokenizer.vocab_file)
    shutil.copyfile(vocab_src, out_dir / "vocab.txt")
    return onnx_path


def verify(onnx_path: Path) -> None:
    """Compare the ONNX output to SentenceTransformer.encode."""
    import numpy as np
    import onnxruntime as ort
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    texts = [
        "kubernetes node drain and scheduling",
        "we discussed the database migration rollback plan",
        "totally unrelated sentence about bananas and oranges",
    ]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        return_tensors="np",
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = session.run(
        None,
        {
            "input_ids": enc["input_ids"].astype("int64"),
            "attention_mask": enc["attention_mask"].astype("int32"),
        },
    )[0]

    reference = SentenceTransformer(MODEL_ID).encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )

    if out.shape != (len(texts), EMBED_DIM):
        raise SystemExit(f"unexpected ONNX output shape {out.shape}")

    cos = (out * reference).sum(axis=1)
    print("  per-text cosine vs SentenceTransformer:", np.round(cos, 6).tolist())
    if cos.min() < 0.999:
        raise SystemExit("ONNX output diverges from SentenceTransformer.encode")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".config" / "trnscrb" / "models",
        help="directory for search_embed.onnx + vocab.txt",
    )
    args = parser.parse_args()

    print(f"Exporting {MODEL_ID} -> {args.out}")
    onnx_path = export(args.out)
    print(f"  wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  wrote {args.out / 'vocab.txt'}")

    print("Verifying against SentenceTransformer.encode")
    verify(onnx_path)
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
