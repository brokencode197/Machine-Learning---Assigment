"""Run complete CPU vs GPU hardware, footprint, gameplay speed, and M1-M4 benchmark.

Combines fresh hardware & inference profiling for a target ChessNet checkpoint
(default: checkpoints/m4_kingbase200k/best.pt) with architectural comparison
across M1-M4 and previously computed Elo/OCB results into one unified report.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chessnet.eval.agents import load_checkpoint_model
from chessnet.eval.benchmark import (
    DetailedLatencyRecord,
    ModelFootprint,
    PipelineBreakdown,
    GameplaySpeedRecord,
    benchmark_gameplay_speed,
    benchmark_inference_detailed,
    benchmark_pipeline_breakdown,
    collect_hardware_info,
    generate_master_benchmark_report,
    plot_cpu_vs_gpu_benchmark,
    plot_gameplay_and_breakdown,
    plot_m1_m4_architecture_comparison,
    profile_model_footprint,
)
from chessnet.models.network import ChessNet


M1_M4_SPECS = [
    ("M1 (lc0/3×3)", {"version": "lc0", "head": "wdlp", "backbone": "mobilenet", "kernel": "standard", "channels": 96, "blocks": 6, "expansion": 6}),
    ("M2 (v2/3×3)", {"version": "v2", "head": "wdlp", "backbone": "mobilenet", "kernel": "standard", "channels": 96, "blocks": 6, "expansion": 6}),
    ("M3 (lc0/KRB)", {"version": "lc0", "head": "wdlp", "backbone": "mobilenet", "kernel": "krb", "channels": 96, "blocks": 6, "expansion": 6}),
    ("M4 (v2/KRB)", {"version": "v2", "head": "wdlp", "backbone": "mobilenet", "kernel": "krb", "channels": 96, "blocks": 6, "expansion": 6}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "m4_kingbase200k" / "best.pt",
    )
    parser.add_argument("--label", type=str, default="M4-200k")
    parser.add_argument(
        "--elo-summary",
        type=Path,
        default=ROOT / "results" / "elo_eval" / "summary.json",
    )
    parser.add_argument("--mcts-sims", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "benchmark_full")
    args = parser.parse_args()

    t0 = time.perf_counter()
    hw = collect_hardware_info()
    print("=== ChessNet Full CPU vs GPU Performance Benchmark ===", flush=True)
    print(f"CPU: {hw.cpu_name} ({hw.cpu_logical_cores} logical cores, PyTorch {hw.torch_num_threads}T)", flush=True)
    print(f"GPU: {hw.gpu_name} ({hw.gpu_vram_total_mb} MB VRAM) | RAM: {hw.ram_total_gb} GB", flush=True)

    # 1. Load main checkpoint
    model, cfg, _ = load_checkpoint_model(args.checkpoint, device="cpu")
    has_cuda = torch.cuda.is_available()

    # 2. Footprint & MACs/FLOPs across M1-M4 (attaching real checkpoint disk size to M4)
    print("\n--- Stage 1: Model Footprint & FLOPs (M1–M4) ---", flush=True)
    footprints: list[ModelFootprint] = []
    arch_models: list[tuple[str, ChessNet]] = []
    for name, spec in M1_M4_SPECS:
        is_m4 = name.startswith("M4")
        m = model if is_m4 else ChessNet(**spec)
        m.eval()
        fp = profile_model_footprint(
            m,
            model_name=name,
            model_config=spec,
            checkpoint_path=args.checkpoint if is_m4 else None,
        )
        footprints.append(fp)
        arch_models.append((name, m))
        print(
            f"  {fp.model_name:14s}: {fp.total_params:,} params | "
            f"Theo {fp.theoretical_flops/1e6:.2f}M FLOPs | Exec {fp.executed_flops/1e6:.2f}M FLOPs",
            flush=True,
        )

    # 3. Detailed CPU (multi-thread + 1-thread) vs GPU (fp32 + fp16) on main checkpoint
    print(f"\n--- Stage 2: Detailed CPU vs GPU Latency & Throughput ({args.label}) ---", flush=True)
    batch_sizes = (1, 8, 16, 64, 256)
    cpu_gpu_records: list[DetailedLatencyRecord] = []

    if has_cuda:
        for prec in ("fp32", "fp16"):
            recs = benchmark_inference_detailed(
                model,
                model_name=args.label,
                device_str="cuda",
                precision=prec,
                batch_sizes=batch_sizes,
                warmup_iters=20,
                measure_iters=80,
            )
            cpu_gpu_records.extend(recs)
            for r in recs:
                print(
                    f"  [CUDA {prec}] bs={r.batch_size:3d}: p50={r.p50_ms:6.2f}ms p95={r.p95_ms:6.2f}ms | "
                    f"{r.positions_per_sec:8.1f} pos/s | VRAM={r.peak_vram_mb} MB",
                    flush=True,
                )

    for threads in (hw.torch_num_threads, 1):
        if threads == 1 and hw.torch_num_threads == 1:
            continue
        recs = benchmark_inference_detailed(
            model,
            model_name=args.label,
            device_str="cpu",
            precision="fp32",
            batch_sizes=batch_sizes,
            cpu_threads=threads,
            warmup_iters=8,
            measure_iters=30,
        )
        cpu_gpu_records.extend(recs)
        for r in recs:
            print(
                f"  [CPU {threads}T]   bs={r.batch_size:3d}: p50={r.p50_ms:6.2f}ms p95={r.p95_ms:6.2f}ms | "
                f"{r.positions_per_sec:8.1f} pos/s",
                flush=True,
            )

    # 4. Pipeline Breakdown (Encode vs Mask/Transfer vs NN Forward vs Decode)
    print("\n--- Stage 3: Single-Move Pipeline Breakdown (CPU vs GPU) ---", flush=True)
    breakdowns: list[PipelineBreakdown] = []
    for dev in (["cuda", "cpu"] if has_cuda else ["cpu"]):
        bd = benchmark_pipeline_breakdown(model, device_str=dev, n_positions=40)
        breakdowns.append(bd)
        print(
            f"  [{dev.upper():4s}] encode={bd.encode_ms:.2f}ms | xfer={bd.mask_transfer_ms:.2f}ms | "
            f"fwd={bd.nn_forward_ms:.2f}ms | dec={bd.decode_ms:.2f}ms | TOTAL={bd.total_ms:.2f}ms",
            flush=True,
        )

    # 5. Real Gameplay Speed: Policy & MCTS-64 on GPU vs CPU
    print("\n--- Stage 4: Real-Game Policy & MCTS-64 Speed (GPU vs CPU) ---", flush=True)
    gameplay_records: list[GameplaySpeedRecord] = []
    for dev in (["cuda", "cpu"] if has_cuda else ["cpu"]):
        # Fewer MCTS positions on CPU since single-board CPU MCTS-64 takes ~1.5-2s/move
        n_mcts = 12 if dev == "cuda" else 5
        gp = benchmark_gameplay_speed(
            model,
            model_name=args.label,
            device_str=dev,
            mcts_sims=args.mcts_sims,
            leaf_batch_size=16 if dev == "cuda" else 1,
            n_policy_positions=30,
            n_mcts_positions=n_mcts,
        )
        gameplay_records.extend(gp)
        for g in gp:
            nps = f" | {g.mcts_nodes_per_sec:.1f} nodes/s" if g.mcts_nodes_per_sec else ""
            print(
                f"  [{dev.upper():4s}] {g.mode:18s}: mean={g.mean_ms_per_move:6.1f}ms (p95={g.p95_ms_per_move:6.1f}ms){nps}",
                flush=True,
            )

    # 6. M1-M4 Architecture Speed Comparison (CUDA fp32 & CPU fp32 at bs=1, 16, 64)
    print("\n--- Stage 5: M1–M4 Architecture Speed Comparison ---", flush=True)
    arch_records: list[DetailedLatencyRecord] = []
    for name, m in arch_models:
        if has_cuda:
            recs_g = benchmark_inference_detailed(
                m,
                model_name=name,
                device_str="cuda",
                precision="fp32",
                batch_sizes=(1, 16, 64),
                warmup_iters=15,
                measure_iters=60,
            )
            arch_records.extend(recs_g)
        recs_c = benchmark_inference_detailed(
            m,
            model_name=name,
            device_str="cpu",
            precision="fp32",
            batch_sizes=(1, 16, 64),
            warmup_iters=6,
            measure_iters=20,
        )
        arch_records.extend(recs_c)
        g64 = next((r for r in arch_records if r.model_name == name and r.device == "cuda" and r.batch_size == 64), None)
        c16 = next((r for r in arch_records if r.model_name == name and r.device == "cpu" and r.batch_size == 16), None)
        print(
            f"  {name:14s}: GPU(bs=64)={g64.positions_per_sec if g64 else 0:7.1f} pos/s | "
            f"CPU(bs=16)={c16.positions_per_sec if c16 else 0:6.1f} pos/s",
            flush=True,
        )

    # 7. Plots + Unified Master Report
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_cpu_vs_gpu_benchmark(cpu_gpu_records, out_path=out_dir / "perf_cpu_vs_gpu.png")
    plot_m1_m4_architecture_comparison(arch_records, out_path=out_dir / "perf_m1_m4_comparison.png")
    plot_gameplay_and_breakdown(breakdowns, gameplay_records, out_path=out_dir / "perf_gameplay_breakdown.png")

    generate_master_benchmark_report(
        out_dir=out_dir,
        hw=hw,
        footprints=footprints,
        cpu_gpu_records=cpu_gpu_records,
        arch_records=arch_records,
        breakdowns=breakdowns,
        gameplay_records=gameplay_records,
        elo_summary_path=args.elo_summary if args.elo_summary.is_file() else None,
    )

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s! Outputs written to: {out_dir}", flush=True)
    print(f"  - Master Report: {out_dir / 'REPORT_BENCHMARK.md'}", flush=True)
    print(f"  - Summary JSON:  {out_dir / 'benchmark_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
