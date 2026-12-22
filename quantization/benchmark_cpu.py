"""CPU Latency, Throughput, and Accuracy Benchmark for PyTorch FP32 vs ONNX FP32 / INT8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from chessnet.data.dataset import ChessNumpyDataset
from chessnet.models import ChessNet, WDLPOutput
from quantization.quantize import bake_chess_depthwise


def _softmax_np(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _create_ort_session(onnx_path: Path, num_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _run_pytorch(model: ChessNet, x_np: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pol_list, wdl_list, ply_list = [], [], []
    with torch.inference_mode():
        for i in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[i : i + batch_size])
            pol, val_out = model(xb)
            assert isinstance(val_out, WDLPOutput)
            pol_list.append(pol.numpy())
            wdl_list.append(val_out.wdl_logits.numpy())
            ply_list.append(val_out.plies_left.numpy())
    return (
        np.concatenate(pol_list, axis=0),
        np.concatenate(wdl_list, axis=0),
        np.concatenate(ply_list, axis=0),
    )


def _run_ort(sess: ort.InferenceSession, x_np: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pol_list, wdl_list, ply_list = [], [], []
    for i in range(0, len(x_np), batch_size):
        pol, wdl, ply = sess.run(None, {"planes": x_np[i : i + batch_size]})
        pol_list.append(pol)
        wdl_list.append(wdl)
        ply_list.append(ply)
    return (
        np.concatenate(pol_list, axis=0),
        np.concatenate(wdl_list, axis=0),
        np.concatenate(ply_list, axis=0),
    )


def _eval_metrics(
    pol: np.ndarray,
    wdl: np.ndarray,
    ply: np.ndarray,
    ref_pol: np.ndarray,
    ref_wdl: np.ndarray,
    ref_ply: np.ndarray,
    gt_policy: np.ndarray,
    gt_wdl: np.ndarray,
    gt_legal_masks: np.ndarray,
) -> dict[str, float]:
    masked_pol = np.where(gt_legal_masks, pol, -1e9)
    masked_ref = np.where(gt_legal_masks, ref_pol, -1e9)

    pred_top1 = np.argmax(masked_pol, axis=-1)
    ref_top1 = np.argmax(masked_ref, axis=-1)
    top5 = np.argpartition(masked_pol, -5, axis=-1)[:, -5:]

    wdl_probs = _softmax_np(wdl)
    ref_wdl_probs = _softmax_np(ref_wdl)
    val_scalar = wdl_probs[:, 2] - wdl_probs[:, 0]
    ref_val_scalar = ref_wdl_probs[:, 2] - ref_wdl_probs[:, 0]

    return {
        "policy_top1_acc": float(np.mean(pred_top1 == gt_policy)),
        "policy_top5_acc": float(np.mean(np.any(top5 == gt_policy[:, None], axis=-1))),
        "policy_top1_agree_fp32": float(np.mean(pred_top1 == ref_top1)),
        "wdl_acc": float(np.mean(np.argmax(wdl, axis=-1) == gt_wdl)),
        "value_mae_vs_fp32": float(np.mean(np.abs(val_scalar - ref_val_scalar))),
        "plies_mae_vs_fp32": float(np.mean(np.abs(ply - ref_ply) * 100.0)),
    }


def _bench_pytorch_latency(model: ChessNet, x_batch: np.ndarray, warmup: int, runs: int, threads: int) -> dict[str, float]:
    torch.set_num_threads(threads)
    xb = torch.from_numpy(x_batch)
    with torch.inference_mode():
        for _ in range(warmup):
            model(xb)
        t0 = time.perf_counter()
        for _ in range(runs):
            model(xb)
        elapsed = time.perf_counter() - t0
    bsz = len(x_batch)
    ms_per_batch = (elapsed / runs) * 1000.0
    return {
        "ms_per_batch": round(ms_per_batch, 3),
        "ms_per_pos": round(ms_per_batch / bsz, 3),
        "pos_per_sec": round((bsz * runs) / elapsed, 1),
    }


def _bench_ort_latency(onnx_path: Path, x_batch: np.ndarray, warmup: int, runs: int, threads: int) -> dict[str, float]:
    sess = _create_ort_session(onnx_path, num_threads=threads)
    feed = {"planes": x_batch}
    for _ in range(warmup):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, feed)
    elapsed = time.perf_counter() - t0
    bsz = len(x_batch)
    ms_per_batch = (elapsed / runs) * 1000.0
    return {
        "ms_per_batch": round(ms_per_batch, 3),
        "ms_per_pos": round(ms_per_batch / bsz, 3),
        "pos_per_sec": round((bsz * runs) / elapsed, 1),
    }


def run_benchmark(
    checkpoint: Path,
    artifacts_dir: Path,
    data_dir: Path,
    eval_split: str = "test",
    eval_samples: int = 1000,
    bench_runs: int = 200,
    threads: int = 2,
    prefix: str = "model",
) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_cfg = dict(payload["model_config"])
    pt_model = ChessNet(**model_cfg).eval()
    pt_model.load_state_dict(payload["model_state_dict"])
    pt_baked = bake_chess_depthwise(pt_model)

    fp32_path = artifacts_dir / f"{prefix}_fp32.onnx"
    int8_full_path = artifacts_dir / f"{prefix}_int8_full.onnx"
    int8_hybrid_path = artifacts_dir / f"{prefix}_int8_hybrid.onnx"

    ds = ChessNumpyDataset(
        data_dir=data_dir,
        split=eval_split,
        version=model_cfg["version"],
        dtype=np.float32,
        return_legal_mask=True,
    )
    n_eval = min(eval_samples, len(ds))
    eval_idx = np.linspace(0, len(ds) - 1, num=n_eval, dtype=np.int64)
    samples = [ds[int(i)] for i in eval_idx]
    x_eval = np.stack([s["planes"] for s in samples], axis=0).astype(np.float32, copy=False)
    gt_policy = np.array([s["policy"] for s in samples], dtype=np.int64)
    gt_wdl = np.array([s["wdl"] for s in samples], dtype=np.int64)
    gt_legal = np.stack([s["legal_mask"] for s in samples], axis=0)

    print(f"Evaluating accuracy on {n_eval:,} positions from `{eval_split}` split (threads={threads})...")
    torch.set_num_threads(threads)
    ref_pol, ref_wdl, ref_ply = _run_pytorch(pt_model, x_eval)

    variants: list[tuple[str, Path | None]] = [
        ("pytorch_fp32", None),
        ("pytorch_baked", None),
        ("onnx_fp32", fp32_path),
        ("onnx_int8_full", int8_full_path),
        ("onnx_int8_hybrid", int8_hybrid_path),
    ]

    x_b1 = x_eval[:1].copy()
    x_b16 = x_eval[:16].copy()
    results: dict[str, Any] = {
        "eval_split": eval_split,
        "eval_samples": n_eval,
        "threads": threads,
        "bench_runs_b1": bench_runs,
        "models": {},
    }

    for name, path in variants:
        if name == "pytorch_fp32":
            pol, wdl, ply = ref_pol, ref_wdl, ref_ply
            b1 = _bench_pytorch_latency(pt_model, x_b1, warmup=15, runs=bench_runs, threads=threads)
            b16 = _bench_pytorch_latency(pt_model, x_b16, warmup=5, runs=max(20, bench_runs // 4), threads=threads)
            size_mb = round(checkpoint.stat().st_size / 1e6, 3)
        elif name == "pytorch_baked":
            pol, wdl, ply = _run_pytorch(pt_baked, x_eval)
            b1 = _bench_pytorch_latency(pt_baked, x_b1, warmup=15, runs=bench_runs, threads=threads)
            b16 = _bench_pytorch_latency(pt_baked, x_b16, warmup=5, runs=max(20, bench_runs // 4), threads=threads)
            size_mb = round(checkpoint.stat().st_size / 1e6, 3)
        else:
            assert path is not None
            sess = _create_ort_session(path, num_threads=threads)
            pol, wdl, ply = _run_ort(sess, x_eval)
            b1 = _bench_ort_latency(path, x_b1, warmup=20, runs=bench_runs, threads=threads)
            b16 = _bench_ort_latency(path, x_b16, warmup=5, runs=max(20, bench_runs // 4), threads=threads)
            size_mb = round(path.stat().st_size / 1e6, 3)

        acc = _eval_metrics(pol, wdl, ply, ref_pol, ref_wdl, ref_ply, gt_policy, gt_wdl, gt_legal)
        results["models"][name] = {
            "size_mb": size_mb,
            "batch1": b1,
            "batch16": b16,
            "accuracy": acc,
        }

    report_path = artifacts_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== CPU Benchmark & Accuracy Summary (threads=%d, eval=%d pos) ===" % (threads, n_eval))
    header = (
        f"{'Model':17s} | {'Size':>7s} | {'B=1 ms':>7s} | {'B=1 pos/s':>9s} | "
        f"{'B=16 pos/s':>10s} | {'Top1%':>6s} | {'Agree%':>6s} | {'WDL%':>6s} | {'|dV|':>6s} | {'dPly':>5s}"
    )
    print(header)
    print("-" * len(header))
    for name, info in results["models"].items():
        a = info["accuracy"]
        print(
            f"{name:17s} | {info['size_mb']:5.2f}MB | {info['batch1']['ms_per_pos']:7.2f} | "
            f"{info['batch1']['pos_per_sec']:9.1f} | {info['batch16']['pos_per_sec']:10.1f} | "
            f"{a['policy_top1_acc']*100:6.2f} | {a['policy_top1_agree_fp32']*100:6.2f} | "
            f"{a['wdl_acc']*100:6.2f} | {a['value_mae_vs_fp32']:6.4f} | {a['plies_mae_vs_fp32']:5.2f}"
        )
    print(f"\nSaved full report to {report_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX FP32/INT8 on CPU.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "m4_kingbase200k" / "best.pt")
    parser.add_argument("--artifacts-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset" / "kingbase_200k")
    parser.add_argument("--eval-split", type=str, default="test", choices=("train", "val", "test"))
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--bench-runs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads (2 matches HF Spaces cpu-basic)")
    parser.add_argument("--prefix", type=str, default="model", help="ONNX filename prefix (default: model)")
    args = parser.parse_args()

    run_benchmark(
        checkpoint=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        data_dir=args.data_dir,
        eval_split=args.eval_split,
        eval_samples=args.eval_samples,
        bench_runs=args.bench_runs,
        threads=args.threads,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
