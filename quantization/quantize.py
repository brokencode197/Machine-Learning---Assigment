"""Export ChessNet checkpoint to ONNX FP32, Full Static INT8, and Hybrid Static INT8.

Workflow:
1. Load any `ChessNet` checkpoint (`.pt`, e.g. M1/M2/M3/M4).
2. Bake `ChessDepthwise` (9-weight scatter -> static 5x5 depthwise `Conv2d`) if present so
   the exported graph contains only standard ONNX operators.
3. Export FP32 ONNX (`<prefix>_fp32.onnx`) and run `onnxruntime.quantization.shape_inference.quant_pre_process`
   to fold BatchNorm / optimize graph (`<prefix>_fp32_prep.onnx`).
4. Calibrate using real positions uniformly sampled from the dataset (`val` split).
5. Produce two quantized models:
   - `<prefix>_int8_full.onnx`: Full Static INT8 (QDQ, per-channel weights).
   - `<prefix>_int8_hybrid.onnx`: Selective Static INT8 keeping sensitive layers
     (Squeeze-and-Excitation blocks + final policy/value/plies heads) in FP32.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
from torch import nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chessnet.data.dataset import ChessNumpyDataset
from chessnet.models import ChessNet, WDLPOutput
from chessnet.models.blocks import ChessDepthwise


def bake_chess_depthwise(model: ChessNet) -> ChessNet:
    """Replace dynamic `ChessDepthwise` scatter ops with static 5x5 depthwise `nn.Conv2d`."""
    baked = copy.deepcopy(model).cpu().eval()
    for module in baked.modules():
        if hasattr(module, "body") and isinstance(module.body, nn.Sequential):
            for idx, layer in enumerate(module.body):
                if isinstance(layer, ChessDepthwise):
                    with torch.no_grad():
                        w = (
                            layer.weight.new_zeros(layer.channels, 25)
                            .scatter(1, layer.indices, layer.weight)
                            .reshape(layer.channels, 1, 5, 5)
                            .contiguous()
                        )
                    conv = nn.Conv2d(
                        layer.channels,
                        layer.channels,
                        kernel_size=5,
                        padding=2,
                        groups=layer.channels,
                        bias=False,
                    )
                    with torch.no_grad():
                        conv.weight.copy_(w)
                    module.body[idx] = conv
    return baked.eval()


class ChessNetOnnxWrapper(nn.Module):
    """Tuple-returning wrapper around `ChessNet` for clean ONNX export."""

    def __init__(self, model: ChessNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        policy_logits, value_output = self.model(planes)
        if isinstance(value_output, WDLPOutput):
            return policy_logits, value_output.wdl_logits, value_output.plies_left
        return policy_logits, value_output


class DatasetCalibrationReader(CalibrationDataReader):
    """Streams real chess positions from `ChessNumpyDataset` in batches for ORT calibration."""

    def __init__(
        self,
        dataset: ChessNumpyDataset,
        indices: np.ndarray,
        batch_size: int = 256,
        input_name: str = "planes",
        desc: str = "Calibrating",
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.batch_size = batch_size
        self.input_name = input_name
        self.desc = desc
        self._cursor = 0
        self._pbar: tqdm | None = None

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._pbar is None:
            total_batches = (len(self.indices) + self.batch_size - 1) // self.batch_size
            self._pbar = tqdm(total=total_batches, desc=self.desc, unit="batch")

        if self._cursor >= len(self.indices):
            self._pbar.close()
            self._pbar = None
            return None

        end = min(self._cursor + self.batch_size, len(self.indices))
        batch_idx = self.indices[self._cursor : end]
        self._cursor = end

        planes_list = [self.dataset[int(i)]["planes"] for i in batch_idx]
        arr = np.stack(planes_list, axis=0).astype(np.float32, copy=False)
        self._pbar.update(1)
        return {self.input_name: arr}

    def rewind(self) -> None:
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None
        self._cursor = 0


def find_hybrid_exclude_nodes(onnx_path: Path) -> list[str]:
    """Identify sensitive nodes (SE blocks + policy/value/plies heads) to keep in FP32."""
    model = onnx.load(str(onnx_path))
    excluded: list[str] = []
    sensitive_tokens = (
        "/se/",
        ".se.",
        "/policy/",
        ".policy.",
        "/value/",
        ".value.",
        "/plies/",
        ".plies.",
    )
    for node in model.graph.node:
        name = node.name or ""
        if any(tok in name for tok in sensitive_tokens):
            excluded.append(name)
    return excluded


def export_and_quantize(
    checkpoint: Path,
    data_dir: Path,
    out_dir: Path,
    calib_split: str = "val",
    calib_samples: int = 10000,
    calib_batch_size: int = 256,
    calib_method: str = "minmax",
    prefix: str = "model",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"[1/5] Loading checkpoint: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_config = dict(payload["model_config"])
    model = ChessNet(**model_config).eval()
    model.load_state_dict(payload["model_state_dict"])

    print("[2/5] Baking ChessDepthwise -> static 5x5 Conv2d & verifying parity...")
    baked_model = bake_chess_depthwise(model)
    dummy = torch.randn(2, model.input_channels, 8, 8, dtype=torch.float32)
    with torch.no_grad():
        p_orig, v_orig = model(dummy)
        p_bake, v_bake = baked_model(dummy)
    max_diff = float((p_orig - p_bake).abs().max().item())
    if isinstance(v_orig, WDLPOutput) and isinstance(v_bake, WDLPOutput):
        max_diff = max(
            max_diff,
            float((v_orig.wdl_logits - v_bake.wdl_logits).abs().max().item()),
            float((v_orig.plies_left - v_bake.plies_left).abs().max().item()),
        )
    print(f"      Baked max abs diff vs original PyTorch: {max_diff:.2e}")
    if max_diff > 1e-5:
        raise RuntimeError(f"ChessDepthwise baking mismatch: max_diff={max_diff}")

    fp32_path = out_dir / f"{prefix}_fp32.onnx"
    prep_path = out_dir / f"{prefix}_fp32_prep.onnx"
    int8_full_path = out_dir / f"{prefix}_int8_full.onnx"
    int8_hybrid_path = out_dir / f"{prefix}_int8_hybrid.onnx"

    wrapper = ChessNetOnnxWrapper(baked_model).eval()
    is_wdlp = model_config.get("head") == "wdlp"
    output_names = (
        ["policy_logits", "wdl_logits", "plies_left"]
        if is_wdlp
        else ["policy_logits", "value"]
    )
    dynamic_axes = {"planes": {0: "batch"}, **{n: {0: "batch"} for n in output_names}}

    print(f"[3/5] Exporting ONNX FP32 -> {fp32_path.name} (opset 17)...")
    torch.onnx.export(
        wrapper,
        (dummy[:1],),
        str(fp32_path),
        input_names=["planes"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    print(f"      Running quant_pre_process -> {prep_path.name}...")
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)

    print(f"[4/5] Preparing calibration dataset from {data_dir} ({calib_split} split)...")
    ds = ChessNumpyDataset(
        data_dir=data_dir,
        split=calib_split,
        version=model_config["version"],
        dtype=np.float32,
        return_legal_mask=False,
    )
    n_avail = len(ds)
    n_calib = min(calib_samples, n_avail)
    # Uniformly stride across the split for diverse openings/middlegames/endgames
    calib_indices = np.linspace(0, n_avail - 1, num=n_calib, dtype=np.int64)
    print(f"      Selected {n_calib:,} / {n_avail:,} positions (batch_size={calib_batch_size}, method={calib_method})")

    method_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    if calib_method.lower() not in method_map:
        raise ValueError(f"Unsupported calib_method={calib_method!r}; use minmax|entropy|percentile")
    ort_method = method_map[calib_method.lower()]

    print(f"[5/5] Quantizing Full INT8 -> {int8_full_path.name}...")
    t_q1 = time.perf_counter()
    reader_full = DatasetCalibrationReader(
        ds, calib_indices, batch_size=calib_batch_size, desc="Calib Full INT8"
    )
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_full_path),
        calibration_data_reader=reader_full,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=ort_method,
    )
    dt_full = time.perf_counter() - t_q1

    exclude_nodes = find_hybrid_exclude_nodes(prep_path)
    print(
        f"      Quantizing Hybrid INT8 -> {int8_hybrid_path.name} "
        f"(keeping {len(exclude_nodes)} SE + head nodes in FP32)..."
    )
    t_q2 = time.perf_counter()
    reader_hybrid = DatasetCalibrationReader(
        ds, calib_indices, batch_size=calib_batch_size, desc="Calib Hybrid INT8"
    )
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_hybrid_path),
        calibration_data_reader=reader_hybrid,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=ort_method,
        nodes_to_exclude=exclude_nodes,
    )
    dt_hybrid = time.perf_counter() - t_q2

    summary = {
        "checkpoint": str(checkpoint),
        "model_config": model_config,
        "data_dir": str(data_dir),
        "calib_split": calib_split,
        "calib_samples": n_calib,
        "calib_batch_size": calib_batch_size,
        "calib_method": calib_method,
        "hybrid_excluded_nodes_count": len(exclude_nodes),
        "hybrid_excluded_nodes": exclude_nodes,
        "files": {
            "fp32": {"path": str(fp32_path), "size_mb": round(fp32_path.stat().st_size / 1e6, 3)},
            "fp32_prep": {"path": str(prep_path), "size_mb": round(prep_path.stat().st_size / 1e6, 3)},
            "int8_full": {
                "path": str(int8_full_path),
                "size_mb": round(int8_full_path.stat().st_size / 1e6, 3),
                "quantize_seconds": round(dt_full, 2),
            },
            "int8_hybrid": {
                "path": str(int8_hybrid_path),
                "size_mb": round(int8_hybrid_path.stat().st_size / 1e6, 3),
                "quantize_seconds": round(dt_hybrid, 2),
            },
        },
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "quantization_info.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== Export & Quantization Complete ===")
    for k, info in summary["files"].items():
        print(f"  {k:12s}: {info['size_mb']:6.3f} MB -> {info['path']}")
    print(f"  Total time  : {summary['total_seconds']:.1f}s")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and INT8-quantize a ChessNet checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "m4_kingbase200k" / "best.pt",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "dataset" / "kingbase_200k",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--prefix", type=str, default="model", help="Output filename prefix (default: model)")
    parser.add_argument("--calib-split", type=str, default="val", choices=("train", "val", "test"))
    parser.add_argument("--calib-samples", type=int, default=10000)
    parser.add_argument("--calib-batch-size", type=int, default=256)
    parser.add_argument("--calib-method", type=str, default="minmax", choices=("minmax", "entropy", "percentile"))
    args = parser.parse_args()

    export_and_quantize(
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        calib_split=args.calib_split,
        calib_samples=args.calib_samples,
        calib_batch_size=args.calib_batch_size,
        calib_method=args.calib_method,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
