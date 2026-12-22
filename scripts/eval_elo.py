"""End-to-end academic Elo, OCB Endgame, and Latency evaluation suite for ChessNet.

Combines:
  1. Paired-opening Round-Robin (ECO A00-E99, color-swapped pairs)
  2. Stockfish UCI_Elo multi-anchor Gauntlet (CCRL Blitz calibration)
  3. Pentanomial ΔElo ± 95% CI + LOS and Joint Bradley-Terry MLE + Bootstrap CI
  4. Paper 1 Table 11 Opposite-Colored Bishops (20 endgames) Value diagnostic
  5. Warmed-up Latency & Throughput benchmark (CHECKLIST_TRAIN.md)
  6. Automatic PNG charts, CSV/JSON tables, PGN archive, and Vietnamese report.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chessnet.eval.agents import (
    ChessAgent,
    MCTSAgent,
    PolicyAgent,
    StockfishAgent,
    load_checkpoint_model,
)
from chessnet.eval.elo_stats import (
    PairOutcome,
    PentanomialStats,
    bradley_terry_elo,
    format_elo_delta,
    pentanomial_stats,
)
from chessnet.eval.endgames_ocb import OCBSummary, evaluate_ocb_endgames
from chessnet.eval.latency import LatencyRecord, benchmark_model_latency
from chessnet.eval.openings import get_default_openings, load_openings_from_pgn
from chessnet.eval.report import (
    generate_vietnamese_report,
    plot_elo_ratings,
    plot_latency_throughput,
    plot_matchup_matrix,
    plot_ocb_comparison,
    save_structured_results,
)
from chessnet.eval.tournament import play_paired_match


def _find_default_stockfish() -> Path | None:
    matches = sorted(glob.glob(str(ROOT / "tools" / "stockfish" / "**" / "*.exe"), recursive=True))
    return Path(matches[0]) if matches else None


def _parse_checkpoints(items: list[str] | None) -> list[tuple[str, Path]]:
    if items:
        parsed: list[tuple[str, Path]] = []
        for item in items:
            if "=" in item:
                label, raw_path = item.split("=", 1)
                parsed.append((label.strip(), Path(raw_path.strip())))
            else:
                p = Path(item.strip())
                parsed.append((p.parent.name, p))
        return parsed

    # Auto-discover trained checkpoints currently in checkpoints/
    defaults = [
        ("M4-10k", ROOT / "checkpoints" / "m4_kingbase_10k_datdepzai" / "best.pt"),
        ("M4-200k", ROOT / "checkpoints" / "m4_kingbase200k" / "best.pt"),
    ]
    found = [(label, path) for label, path in defaults if path.is_file()]
    if not found:
        raise FileNotFoundError("No checkpoints specified and none found in default locations.")
    return found


def _load_offline_metrics(label: str, ckpt_path: Path, model_config: dict[str, Any]) -> dict[str, Any]:
    info = dict(model_config)
    test_json = ckpt_path.parent / "test.json"
    if test_json.is_file():
        data = json.loads(test_json.read_text(encoding="utf-8"))
        metrics = data.get("metrics", data.get("test", data))
        if isinstance(metrics, dict):
            info.update(metrics)
        if "examples" in data:
            info["test_examples"] = data["examples"]
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="List of `Label=path/to/best.pt` entries (defaults to available M4 checkpoints).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("policy", "mcts"),
        default=["policy", "mcts"],
        help="Search modes to evaluate per checkpoint.",
    )
    parser.add_argument("--openings", type=int, default=20, help="Paired openings per matchup (2*N games).")
    parser.add_argument("--openings-pgn", type=Path, default=None, help="Optional external PGN opening book.")
    parser.add_argument("--mcts-sims", type=int, default=64, help="PUCT simulations per move for MCTS agents.")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--leaf-batch-size", type=int, default=16)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fp16", action="store_true", help="Use CUDA fp16 autocast during inference.")
    parser.add_argument("--stockfish", type=Path, default=None, help="Path to Stockfish UCI executable.")
    parser.add_argument("--no-stockfish", action="store_true", help="Skip Stockfish anchor gauntlet.")
    parser.add_argument(
        "--stockfish-elos",
        nargs="+",
        type=int,
        default=[1320, 1500, 1700],
        help="Stockfish UCI_Elo anchor ratings.",
    )
    parser.add_argument("--stockfish-movetime-ms", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap replicates for 95% CI.")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "elo_eval")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = out_dir / "games.pgn"
    if pgn_path.exists():
        pgn_path.unlink()

    ckpts = _parse_checkpoints(args.checkpoints)
    openings = (
        load_openings_from_pgn(args.openings_pgn, limit=args.openings)
        if args.openings_pgn
        else get_default_openings(limit=args.openings)
    )

    print(f"=== ChessNet Academic Elo Evaluation Suite ===", flush=True)
    print(f"Checkpoints: {', '.join(f'{lbl} ({p.name})' for lbl, p in ckpts)}", flush=True)
    print(f"Openings: {len(openings)} paired lines ({2 * len(openings)} games per matchup)", flush=True)

    # 1. Load models, build agents, collect offline metrics & OCB diagnostics
    loaded_models: list[tuple[str, Any, dict[str, Any]]] = []
    agents: list[ChessAgent] = []
    offline_metrics: dict[str, dict[str, Any]] = {}
    ocb_results: list[OCBSummary] = []
    used_device = "cpu"

    for label, path in ckpts:
        model, cfg, dev = load_checkpoint_model(path, device=args.device)
        used_device = str(dev)
        loaded_models.append((label, model, cfg))
        offline_metrics[label] = _load_offline_metrics(label, path, cfg)
        ocb = evaluate_ocb_endgames(model, model_name=label)
        ocb_results.append(ocb)
        print(
            f"[OCB Table 11] {label}: Mean|v| draws = {ocb.mean_abs_draws:.4f} (↓), "
            f"wins = {ocb.mean_abs_wins:.4f} (↑), win-sign = {ocb.win_sign_accuracy*100:.0f}%",
            flush=True,
        )

        if "policy" in args.modes:
            agents.append(PolicyAgent(name=f"{label} (Policy)", model=model, use_fp16=args.fp16))
        if "mcts" in args.modes:
            agents.append(
                MCTSAgent(
                    name=f"{label} (MCTS-{args.mcts_sims})",
                    model=model,
                    simulations=args.mcts_sims,
                    c_puct=args.c_puct,
                    leaf_batch_size=args.leaf_batch_size,
                    use_fp16=args.fp16,
                )
            )

    # 2. Prepare Stockfish anchors
    sf_path = None if args.no_stockfish else (args.stockfish or _find_default_stockfish())
    sf_agents: list[StockfishAgent] = []
    sf_anchors: dict[str, float] = {}
    sf_name = "None"
    if sf_path is not None and sf_path.is_file():
        for elo_val in args.stockfish_elos:
            name = f"Stockfish-{elo_val}"
            sf_agent = StockfishAgent(
                name=name,
                engine_path=sf_path,
                uci_elo=elo_val,
                movetime_sec=args.stockfish_movetime_ms / 1000.0,
            )
            sf_name = sf_agent._engine.id.get("name", "Stockfish")
            sf_agents.append(sf_agent)
            sf_anchors[name] = float(elo_val)
        print(f"Stockfish anchors ({sf_name}): {list(sf_anchors.keys())}")
    else:
        print("Stockfish binary not found/disabled — running Relative Elo Round-Robin only.")

    all_pairs: list[PairOutcome] = []
    pairwise_summaries: list[PentanomialStats] = []
    total_games = 0

    try:
        # 3. Internal Round-Robin among all ChessNet agents
        rr_matchups = list(combinations(agents, 2))
        print(f"\n--- Stage 1: Internal Paired-Opening Round-Robin ({len(rr_matchups)} matchups) ---")
        for a, b in rr_matchups:
            t_m = time.perf_counter()
            pairs, games = play_paired_match(
                a,
                b,
                openings=openings,
                max_plies=args.max_plies,
                pgn_path=pgn_path,
                event_name="ChessNet Round-Robin",
            )
            all_pairs.extend(pairs)
            total_games += len(games)
            st = pentanomial_stats(a.name, b.name, pairs)
            pairwise_summaries.append(st)
            dt = time.perf_counter() - t_m
            print(
                f"  {a.name} vs {b.name}: "
                f"{st.wins_a}-{st.draws}-{st.losses_a} ({st.score_rate*100:.1f}%) | "
                f"{format_elo_delta(st)} [{dt:.1f}s]",
                flush=True,
            )

        # 4. Stockfish Anchor Gauntlet
        if sf_agents:
            print(f"\n--- Stage 2: Stockfish 19 Anchor Gauntlet ({len(agents) * len(sf_agents)} matchups) ---")
            for cand in agents:
                for sf in sf_agents:
                    t_m = time.perf_counter()
                    pairs, games = play_paired_match(
                        cand,
                        sf,
                        openings=openings,
                        max_plies=args.max_plies,
                        pgn_path=pgn_path,
                        event_name="ChessNet vs Stockfish Anchor",
                    )
                    all_pairs.extend(pairs)
                    total_games += len(games)
                    st = pentanomial_stats(cand.name, sf.name, pairs)
                    pairwise_summaries.append(st)
                    dt = time.perf_counter() - t_m
                    print(
                        f"  {cand.name} vs {sf.name}: "
                        f"{st.wins_a}-{st.draws}-{st.losses_a} ({st.score_rate*100:.1f}%) | "
                        f"{format_elo_delta(st)} [{dt:.1f}s]",
                        flush=True,
                    )
    finally:
        for ag in agents + sf_agents:
            ag.close()

    # 5. Joint Bradley-Terry MLE (both Stockfish-anchored and Relative Elo)
    print("\n--- Stage 3: Joint Bradley-Terry MLE & Pair-Cluster Bootstrap 95% CI ---")
    if sf_anchors:
        anchored_ratings = bradley_terry_elo(
            all_pairs,
            anchors=sf_anchors,
            n_bootstrap=args.bootstrap,
            seed=42,
        )
    else:
        anchored_ratings = bradley_terry_elo(
            all_pairs,
            anchors={agents[0].name: 0.0},
            n_bootstrap=args.bootstrap,
            seed=42,
        )

    # Relative Elo anchored at weakest ChessNet agent = 0.0
    non_anchor_ranked = [r for r in anchored_ratings if not r.is_anchor]
    weakest_name = non_anchor_ranked[-1].player if non_anchor_ranked else agents[0].name
    relative_ratings = bradley_terry_elo(
        all_pairs,
        anchors={weakest_name: 0.0},
        n_bootstrap=args.bootstrap,
        seed=42,
    )

    for est in anchored_ratings:
        tag = "[Anchor]" if est.is_anchor else f"± {est.error_margin:.1f}"
        print(f"  {est.player:26s}: {est.elo:7.1f} {tag:10s} (score {est.score_rate*100:5.1f}%, {est.games} games)")

    # 6. Warmed-up Latency Benchmark (measure once per unique architecture/checkpoint)
    latency_records: list[LatencyRecord] = []
    if not args.skip_latency:
        print("\n--- Stage 4: Warmed-Up Inference Latency Benchmark ---")
        # Benchmark the first model (or each distinct architecture) on CUDA + CPU
        seen_sigs: set[tuple[Any, ...]] = set()
        for label, model, cfg in loaded_models:
            sig = (cfg.get("version"), cfg.get("backbone"), cfg.get("kernel"), cfg.get("channels"), cfg.get("blocks"))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            arch_label = f"{cfg.get('version')}-{cfg.get('kernel')}"
            if torch.cuda.is_available():
                latency_records.extend(
                    benchmark_model_latency(
                        model,
                        model_name=arch_label,
                        device_str="cuda",
                        batch_sizes=(1, 16, 64),
                        precision="fp32",
                    )
                )
                latency_records.extend(
                    benchmark_model_latency(
                        model,
                        model_name=arch_label,
                        device_str="cuda",
                        batch_sizes=(1, 16, 64),
                        precision="fp16",
                    )
                )
            latency_records.extend(
                benchmark_model_latency(
                    model,
                    model_name=arch_label,
                    device_str="cpu",
                    batch_sizes=(1, 16, 64),
                    precision="fp32",
                    warmup_iters=5,
                    measure_iters=20,
                )
            )
            # Move model back to original device
            model.to(torch.device(used_device))
        for rec in latency_records:
            print(
                f"  {rec.model_name} [{rec.device} {rec.precision}] bs={rec.batch_size:2d}: "
                f"{rec.ms_per_batch:6.2f} ms/batch | {rec.positions_per_sec:8.1f} pos/s"
            )

    # 7. Save structured results, charts, and Vietnamese report
    agent_runtime_stats = {
        ag.name: {
            "moves_played": ag.stats.moves_played,
            "total_time_sec": round(ag.stats.total_time_sec, 3),
            "avg_ms_per_move": round(ag.stats.avg_ms_per_move, 2),
            "total_nn_evals": ag.stats.total_nn_evals,
            "total_simulations": ag.stats.total_simulations,
            "nodes_per_sec": round(ag.stats.nodes_per_sec, 1),
        }
        for ag in agents + sf_agents
    }

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    metadata = {
        "total_games": total_games,
        "total_pairs": len(all_pairs),
        "n_openings": len(openings),
        "mcts_sims": args.mcts_sims,
        "c_puct": args.c_puct,
        "leaf_batch_size": args.leaf_batch_size,
        "max_plies": args.max_plies,
        "device": used_device,
        "gpu_name": gpu_name,
        "fp16_eval": args.fp16,
        "stockfish_name": sf_name,
        "stockfish_elos": args.stockfish_elos if sf_agents else [],
        "stockfish_movetime_ms": args.stockfish_movetime_ms,
        "bootstrap_replicates": args.bootstrap,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    save_structured_results(
        out_dir=out_dir,
        metadata=metadata,
        anchored_ratings=anchored_ratings,
        relative_ratings=relative_ratings,
        pairwise_stats=pairwise_summaries,
        ocb_results=ocb_results,
        latency_records=latency_records,
        agent_runtime_stats=agent_runtime_stats,
        offline_metrics=offline_metrics,
    )

    player_order = [r.player for r in anchored_ratings]
    plot_elo_ratings(
        anchored_ratings,
        out_path=out_dir / "elo_ratings.png",
        x_label=(
            "Estimated Elo (Stockfish 19 UCI_Elo / CCRL Scale)"
            if sf_anchors
            else "Relative Elo (Bradley-Terry MLE)"
        ),
    )
    plot_matchup_matrix(pairwise_summaries, player_order=player_order, out_path=out_dir / "matchup_matrix.png")
    if ocb_results:
        plot_ocb_comparison(ocb_results, out_path=out_dir / "ocb_endgame_comparison.png")
    if latency_records:
        plot_latency_throughput(latency_records, out_path=out_dir / "latency_throughput.png")

    generate_vietnamese_report(
        out_path=out_dir / "REPORT_ELO.md",
        metadata=metadata,
        anchored_ratings=anchored_ratings,
        relative_ratings=relative_ratings,
        pairwise_stats=pairwise_summaries,
        ocb_results=ocb_results,
        latency_records=latency_records,
        agent_runtime_stats=agent_runtime_stats,
        offline_metrics=offline_metrics,
    )

    print(f"\nDone in {time.perf_counter() - t_start:.1f}s! Outputs written to: {out_dir}")
    print(f"  - Report:  {out_dir / 'REPORT_ELO.md'}")
    print(f"  - Summary: {out_dir / 'summary.json'}")
    print(f"  - PGN:     {out_dir / 'games.pgn'}")


if __name__ == "__main__":
    main()
