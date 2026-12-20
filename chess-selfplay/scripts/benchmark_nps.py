"""Throughput (NPS) & GPU Utilization Benchmark for Ping-Pong Self-Play."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from python.model_adapter import build_adapter  # noqa: E402
from python.self_play import PingPongSelfPlayRunner  # noqa: E402
from python.train import resolve_device, resolve_precision  # noqa: E402


def run_one(adapter_name: str, cfg: dict, device: torch.device, num_games: int, steps: int) -> dict:
    ecfg = dict(cfg["engine"])
    ecfg["num_games"] = num_games
    amp_dtype, _ = resolve_precision(str(cfg["training"].get("precision", "auto")), device)

    adapter = build_adapter(adapter_name, cfg, device)
    runner = PingPongSelfPlayRunner(ecfg, adapter, device=device, amp_dtype=amp_dtype)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    # Short warmup
    runner.run_batches(10, show_progress=True, progress_desc=f"{adapter_name} warmup")
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    stats_before = runner.get_stats()
    t0 = time.perf_counter()
    stats_after = runner.run_batches(steps, show_progress=True, progress_desc=f"{adapter_name} bench")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    nn_evals = stats_after["total_nn_evals"] - stats_before["total_nn_evals"]
    moves = stats_after["total_moves_played"] - stats_before["total_moves_played"]
    games = stats_after["total_games_finished"] - stats_before["total_games_finished"]
    nps = nn_evals / max(1e-6, elapsed)
    batches_per_sec = (2 * steps) / max(1e-6, elapsed)
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )

    print(
        f"[{adapter_name:12s} | G={num_games:3d} | {device}] "
        f"elapsed={elapsed:.2f}s | NN-NPS={nps:,.0f} nodes/s | "
        f"batches/s={batches_per_sec:.1f} | moves={moves} | games={games} | "
        f"VRAM_peak={peak_mem_mb:.1f} MB"
    )
    return {"adapter": adapter_name, "nps": nps, "elapsed": elapsed, "peak_mem_mb": peak_mem_mb}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ping-Pong MCTS + GPU Inference NPS")
    parser.add_argument("--config", type=str, default=str(_ROOT / "python" / "config.yaml"))
    parser.add_argument("--adapter", type=str, default="both", choices=["mock", "dummy_resnet", "both"])
    parser.add_argument("--games", type=int, default=64, help="Total parallel games across A+B")
    parser.add_argument("--steps", type=int, default=150, help="Ping-pong rounds to measure")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(args.device)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("Running on CPU")

    if args.adapter in ("mock", "both"):
        run_one("mock", cfg, torch.device("cpu"), args.games, args.steps)
    if args.adapter in ("dummy_resnet", "both"):
        run_one("dummy_resnet", cfg, device, args.games, args.steps)


if __name__ == "__main__":
    main()
