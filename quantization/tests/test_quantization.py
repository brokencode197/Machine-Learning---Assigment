"""Verification tests for ChessNet ONNX export and INT8 quantization."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chessnet.data.dataset import ChessNumpyDataset
from chessnet.models import ChessNet, WDLPOutput
from quantization.quantize import bake_chess_depthwise

ARTIFACTS_DIR = ROOT / "quantization" / "artifacts"
CHECKPOINT = ROOT / "checkpoints" / "m4_kingbase200k" / "best.pt"
DATA_DIR = ROOT / "dataset" / "kingbase_200k"


@pytest.fixture(scope="module")
def eval_batch():
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = ChessNet(**payload["model_config"]).eval()
    model.load_state_dict(payload["model_state_dict"])

    ds = ChessNumpyDataset(
        data_dir=DATA_DIR,
        split="test",
        version=payload["model_config"]["version"],
        dtype=np.float32,
        return_legal_mask=True,
    )
    idx = np.linspace(0, len(ds) - 1, num=128, dtype=np.int64)
    samples = [ds[int(i)] for i in idx]
    x = np.stack([s["planes"] for s in samples], axis=0).astype(np.float32)
    legal = np.stack([s["legal_mask"] for s in samples], axis=0)
    with torch.inference_mode():
        pol, val_out = model(torch.from_numpy(x))
        assert isinstance(val_out, WDLPOutput)
        ref = (pol.numpy(), val_out.wdl_logits.numpy(), val_out.plies_left.numpy())
    return model, x, legal, ref


def test_bake_chess_depthwise_exact_parity(eval_batch):
    model, x, _, (ref_pol, ref_wdl, ref_ply) = eval_batch
    baked = bake_chess_depthwise(model)
    with torch.inference_mode():
        pol, val_out = baked(torch.from_numpy(x[:16]))
        assert isinstance(val_out, WDLPOutput)
    np.testing.assert_allclose(pol.numpy(), ref_pol[:16], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(val_out.wdl_logits.numpy(), ref_wdl[:16], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(val_out.plies_left.numpy(), ref_ply[:16], rtol=1e-5, atol=1e-5)


def test_onnx_fp32_exact_parity(eval_batch):
    _, x, _, (ref_pol, ref_wdl, ref_ply) = eval_batch
    fp32_path = ARTIFACTS_DIR / "model_fp32.onnx"
    assert fp32_path.is_file(), f"Missing {fp32_path}. Run quantization/quantize.py first."

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    pol, wdl, ply = sess.run(None, {"planes": x[:32]})
    assert pol.shape == (32, 4672)
    assert wdl.shape == (32, 3)
    assert ply.shape == (32,)
    np.testing.assert_allclose(pol, ref_pol[:32], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(wdl, ref_wdl[:32], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ply, ref_ply[:32], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("filename", ["model_int8_full.onnx", "model_int8_hybrid.onnx"])
def test_int8_models_quality_and_size(eval_batch, filename: str):
    _, x, legal, (ref_pol, ref_wdl, ref_ply) = eval_batch
    fp32_path = ARTIFACTS_DIR / "model_fp32.onnx"
    q_path = ARTIFACTS_DIR / filename
    assert q_path.is_file(), f"Missing {q_path}. Run quantization/quantize.py first."

    # Quantized model must be substantially smaller than FP32
    assert q_path.stat().st_size < fp32_path.stat().st_size * 0.65

    sess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
    pol, wdl, ply = sess.run(None, {"planes": x})
    assert pol.shape == ref_pol.shape
    assert wdl.shape == ref_wdl.shape
    assert ply.shape == ref_ply.shape
    assert np.all(np.isfinite(pol)) and np.all(np.isfinite(wdl)) and np.all(np.isfinite(ply))

    # Top-1 legal move agreement with FP32 should remain high
    pred_top1 = np.argmax(np.where(legal, pol, -1e9), axis=-1)
    ref_top1 = np.argmax(np.where(legal, ref_pol, -1e9), axis=-1)
    agree = float(np.mean(pred_top1 == ref_top1))
    assert agree >= 0.85, f"{filename} policy agreement too low: {agree:.3f}"

    # WDL value drift should remain small
    def _val(logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        p = e / np.sum(e, axis=-1, keepdims=True)
        return p[:, 2] - p[:, 0]

    val_mae = float(np.mean(np.abs(_val(wdl) - _val(ref_wdl))))
    assert val_mae < 0.10, f"{filename} value MAE too high: {val_mae:.4f}"
