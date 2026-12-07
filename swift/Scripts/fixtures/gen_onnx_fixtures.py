#!/usr/bin/env python3
"""Golden fixtures for the ONNX Runtime FFI (swift/Sources/TrnscrbONNX).

Two tiny ONNX models plus their expected outputs:

- ``onnx_embed_model.onnx`` — the tokenized embedding contract (int64
  ``input_ids`` + int32 ``attention_mask`` in, float32 embedding out). It
  is a miniature of the sentence-transformers ONNX export: a Gather into a
  weight matrix, a mask-weighted sum. Exercises ``trnscrb_orx_load`` +
  ``trnscrb_orx_embed``.
- ``onnx_run_model.onnx`` — a float32 MatMul/Add graph with two outputs.
  Exercises ``trnscrb_orx_run`` (named inputs, multiple outputs, shapes).

Expected values are computed with explicit float32 accumulation loops
(deterministic across numpy versions and machines — no BLAS, whose SIMD
reduction order drifts at the ULP level). The Swift tests compare with a
small tolerance, since ORT's own kernels may use a different reduction
order than the generator.

Requires: numpy, onnx. Pin ``onnx`` in CI (the model bytes depend on the
onnx package's protobuf/IR defaults): see .github/workflows/swift.yml.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORKTREE = (
    Path(__file__).resolve().parents[3]
)  # swift/Scripts/fixtures → swift → worktree root
OUT = WORKTREE / "swift" / "Tests" / "TrnscrbCoreTests" / "Fixtures"

# Fixed constants — no RNG, so the fixtures are byte-identical everywhere.
EMBED_DIM = 4
VOCAB = 8
SEQ = 5


def matmul_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Float32 matmul with explicit accumulation — BLAS-free and
    deterministic (a BLAS call's SIMD reduction order would drift the
    low-order bits across builds)."""
    rows = a.shape[0]
    cols = b.shape[1]
    out = np.empty((rows, cols), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            acc = np.float32(0.0)
            for k in range(a.shape[1]):
                acc = acc + a[i, k] * b[k, j]
            out[i, j] = acc
    return out


def dump_json(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"  {path.name} ({path.stat().st_size} bytes)")


def make_embed_model(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ids/mask in, mask-weighted Gather out. Returns (ids, mask, expected)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = np.array(
        [
            [0.125, -0.25, 0.5, -0.0625],
            [1.0, 0.5, -0.5, 0.25],
            [-0.125, 0.375, 0.75, -1.0],
            [0.0625, -0.4375, 0.9375, 0.25],
            [-1.5, 0.5, 0.125, -0.75],
            [0.25, 1.5, -0.25, 0.625],
            [-0.5, -0.125, 0.125, 0.375],
            [0.875, -0.625, -1.25, 0.0625],
        ],
        dtype=np.float32,
    )

    ids = np.array([[0, 3, 5, 7, 1]], dtype=np.int64)
    mask = np.array([[1, 1, 1, 0, 1]], dtype=np.int32)

    # embedding = sum over seq of mask * W[ids]
    # Unsqueeze [1,SEQ] -> [1,SEQ,1] (insert axis 2) so the mask broadcasts
    # against the [1,SEQ,EMBED_DIM] gather; ReduceSum drops the seq axis.
    gathered = helper.make_node("Gather", ["w", "input_ids"], ["gathered"], axis=0)
    unsqueezed = helper.make_node("Unsqueeze", ["attention_mask", "axes_u"], ["masku"])
    cast = helper.make_node("Cast", ["masku"], ["maskf"], to=TensorProto.FLOAT)
    masked = helper.make_node("Mul", ["maskf", "gathered"], ["masked"])
    reduced = helper.make_node(
        "ReduceSum", ["masked", "axes_r"], ["embedding"], keepdims=0
    )
    axes_u = helper.make_tensor("axes_u", TensorProto.INT64, [1], [2])
    axes_r = helper.make_tensor("axes_r", TensorProto.INT64, [1], [1])
    graph = helper.make_graph(
        [unsqueezed, cast, gathered, masked, reduced],
        "trnscrb-embed",
        inputs=[
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, SEQ]),
            helper.make_tensor_value_info(
                "attention_mask", TensorProto.INT32, [1, SEQ]
            ),
        ],
        outputs=[
            helper.make_tensor_value_info(
                "embedding", TensorProto.FLOAT, [1, EMBED_DIM]
            ),
        ],
        initializer=[numpy_helper.from_array(w, name="w"), axes_u, axes_r],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="trnscrb-fixtures",
    )
    # onnx >= 1.19 defaults to IR 14, which ORT <= 1.32 rejects — pin IR 13
    # so the fixture loads on every ORT the app will ship with.
    model.ir_version = 13
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    print(f"  {path.name} ({path.stat().st_size} bytes)")

    # Expected: explicit float32 accumulation, no BLAS.
    expected = np.zeros((1, EMBED_DIM), dtype=np.float32)
    for t in range(SEQ):
        m = np.float32(mask[0, t])
        if m == 0:
            continue
        idx = int(ids[0, t])
        for d in range(EMBED_DIM):
            expected[0, d] = expected[0, d] + m * w[idx, d]
    return ids, mask, expected


def make_run_model(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x in, y = x@w1 and z = x + c out. Returns (x, y, z)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w1 = np.array(
        [
            [0.25, -0.5, 1.0, -0.125],
            [-0.75, 0.25, 0.5, 0.5],
            [0.125, 0.625, -0.25, 1.5],
            [-1.0, 0.125, 0.375, -0.375],
            [0.5, -0.25, -0.75, 0.25],
            [0.375, 0.875, -0.125, -0.5],
            [-0.625, 0.0625, 1.25, 0.125],
            [0.0625, -0.9375, -0.5, 0.625],
        ],
        dtype=np.float32,
    )
    c = np.array([0.5, -0.25, 1.25, -0.75, 0.125, 0.375, -1.0, 0.625], dtype=np.float32)
    x = np.array(
        [
            [0.25, -1.5, 0.75, 2.0, -0.5, 1.25, -0.25, 0.875],
            [-0.75, 0.125, -2.5, 0.5, 1.75, -0.375, 0.625, -1.25],
        ],
        dtype=np.float32,
    )

    y = helper.make_node("MatMul", ["x", "w1"], ["y"])
    z = helper.make_node("Add", ["x", "c"], ["z"])
    graph = helper.make_graph(
        [y, z],
        "trnscrb-run",
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8]),
        ],
        outputs=[
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, EMBED_DIM]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 8]),
        ],
        initializer=[
            numpy_helper.from_array(w1, name="w1"),
            numpy_helper.from_array(c, name="c"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="trnscrb-fixtures",
    )
    # Pin IR 13 — see the embed model above.
    model.ir_version = 13
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    print(f"  {path.name} ({path.stat().st_size} bytes)")
    return x, matmul_f32(x, w1), x + c


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    ids, mask, expected_embed = make_embed_model(OUT / "onnx_embed_model.onnx")
    dump_json(
        "onnx_embed.json",
        {
            "inputIds": ids.tolist(),
            "attentionMask": mask.tolist(),
            "expected": expected_embed.tolist(),
            "outputDim": EMBED_DIM,
        },
    )

    x, expected_y, expected_z = make_run_model(OUT / "onnx_run_model.onnx")
    dump_json(
        "onnx_run.json",
        {
            "x": x.tolist(),
            "expectedY": expected_y.tolist(),
            "expectedZ": expected_z.tolist(),
        },
    )
    print(f"onnx fixtures written to {OUT}")


if __name__ == "__main__":
    main()
