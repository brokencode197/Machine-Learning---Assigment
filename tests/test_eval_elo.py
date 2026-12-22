"""Unit tests for the academic Elo evaluation suite (chessnet.eval)."""

from __future__ import annotations

import math
from pathlib import Path

import chess
import chess.pgn
import pytest
import torch

from chessnet.eval.agents import MCTSAgent, PolicyAgent, RandomLegalAgent
from chessnet.eval.benchmark import (
    benchmark_inference_detailed,
    benchmark_pipeline_breakdown,
    collect_hardware_info,
    profile_model_footprint,
)
from chessnet.eval.elo_stats import (
    PairOutcome,
    bradley_terry_elo,
    elo_to_score,
    pentanomial_stats,
    score_to_elo,
)
from chessnet.eval.endgames_ocb import OCB_POSITIONS, evaluate_ocb_endgames
from chessnet.eval.latency import benchmark_model_latency
from chessnet.eval.openings import DEFAULT_OPENINGS, get_default_openings
from chessnet.eval.tournament import play_paired_match
from chessnet.models.network import ChessNet


def test_default_openings_all_legal_and_subsetting() -> None:
    assert len(DEFAULT_OPENINGS) == 40
    for op in DEFAULT_OPENINGS:
        board = op.to_board()
        assert len(board.move_stack) == len(op.moves_san)
        assert not board.is_game_over(claim_draw=True)
    sub = get_default_openings(limit=10)
    assert len(sub) == 10
    assert len({(o.eco, o.name) for o in sub}) == 10


def test_ocb_positions_valid_and_evaluate_both_versions() -> None:
    assert len(OCB_POSITIONS) == 20
    for pos in OCB_POSITIONS:
        board = chess.Board(pos.fen)
        assert board.is_valid()

    for version in ("v2", "lc0"):
        model = ChessNet(
            version=version,
            head="wdlp",
            channels=16,
            blocks=1,
            backbone="mobilenet",
            kernel="standard",
            expansion=2,
        )
        summary = evaluate_ocb_endgames(model, model_name=f"tiny-{version}")
        assert 0.0 <= summary.mean_abs_draws <= 1.0
        assert 0.0 <= summary.mean_abs_wins <= 1.0
        assert len(summary.positions) == 20


def test_pentanomial_stats_exact_and_edge_cases() -> None:
    # Balanced match: 50% score -> 0 Elo diff, LOS = 0.5
    even_pairs = [
        PairOutcome("A", "B", "C50", "Italian", 1.0, 0.0) for _ in range(10)
    ] + [
        PairOutcome("A", "B", "D30", "QGD", 0.5, 0.5) for _ in range(10)
    ]
    st_even = pentanomial_stats("A", "B", even_pairs)
    assert math.isclose(st_even.score_rate, 0.5, abs_tol=1e-9)
    assert math.isclose(st_even.elo_diff, 0.0, abs_tol=1e-6)
    assert st_even.pentanomial == (0, 0, 20, 0, 0)

    # Strong superiority: 75% score (10 WD + 10 WW vs 10 DD/WL? Let's use 20 WD pairs -> 75%)
    strong_pairs = [
        PairOutcome("A", "B", "C50", "Italian", 1.0, 0.5) for _ in range(15)
    ] + [
        PairOutcome("A", "B", "D30", "QGD", 1.0, 1.0) for _ in range(5)
    ]
    st_strong = pentanomial_stats("A", "B", strong_pairs)
    assert st_strong.score_rate > 0.75
    assert st_strong.elo_diff > 180.0
    assert st_strong.los > 0.99
    assert st_strong.elo_ci95_low < st_strong.elo_diff < st_strong.elo_ci95_high

    # Unanimous 100% win edge case stays finite
    sweep_pairs = [PairOutcome("A", "B", "C50", "Italian", 1.0, 1.0) for _ in range(10)]
    st_sweep = pentanomial_stats("A", "B", sweep_pairs)
    assert math.isfinite(st_sweep.elo_diff)
    assert st_sweep.los == 1.0


def test_bradley_terry_recovers_known_ratings() -> None:
    true_elos = {"AnchorLow": 1200.0, "Mid": 1400.0, "High": 1600.0, "AnchorHigh": 1800.0}
    names = list(true_elos.keys())
    pairs: list[PairOutcome] = []

    # Create deterministic pair outcomes closely matching true logistic expected scores
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            p_ab = elo_to_score(true_elos[a] - true_elos[b])
            # 100 pairs = 200 games -> integer wins matching p_ab
            n_pairs = 100
            wins = int(round(p_ab * n_pairs))
            for k in range(n_pairs):
                s = 1.0 if k < wins else 0.0
                pairs.append(PairOutcome(a, b, "C50", "Italian", s, s))

    estimates = bradley_terry_elo(
        pairs,
        anchors={"AnchorLow": 1200.0, "AnchorHigh": 1800.0},
        n_bootstrap=100,
        seed=7,
    )
    est_map = {e.player: e.elo for e in estimates}
    assert abs(est_map["Mid"] - 1400.0) < 15.0
    assert abs(est_map["High"] - 1600.0) < 15.0
    assert math.isclose(est_map["AnchorLow"], 1200.0)
    assert math.isclose(est_map["AnchorHigh"], 1800.0)


@pytest.mark.parametrize("version", ["v2", "lc0"])
def test_policy_and_mcts_agents_legal_and_mate_in_one(version: str) -> None:
    torch.manual_seed(0)
    model = ChessNet(
        version=version,
        head="wdlp",
        channels=16,
        blocks=1,
        backbone="mobilenet",
        kernel="standard",
        expansion=2,
    )
    pol = PolicyAgent(name=f"pol-{version}", model=model)
    mcts = MCTSAgent(name=f"mcts-{version}", model=model, simulations=32, leaf_batch_size=4)

    # Opening board with move history
    board = DEFAULT_OPENINGS[0].to_board()
    m1 = pol.select_move(board)
    m2 = mcts.select_move(board)
    assert m1 in board.legal_moves
    assert m2 in board.legal_moves

    # Mate-in-1 tactical sanity test: White Queen on g6, King on f6 vs Black King on h8 -> Qg7#
    mate_board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    chosen = mcts.select_move(mate_board)
    mate_board.push(chosen)
    assert mate_board.is_checkmate(), f"MCTS failed trivial mate-in-1, played {chosen.uci()}"


def test_paired_match_and_pgn_export(tmp_path: Path) -> None:
    a = RandomLegalAgent("RandA", seed=1)
    b = RandomLegalAgent("RandB", seed=2)
    pgn_file = tmp_path / "out.pgn"
    openings = get_default_openings(limit=2)

    pairs, games = play_paired_match(a, b, openings=openings, max_plies=40, pgn_path=pgn_file)
    assert len(pairs) == 2
    assert len(games) == 4
    assert pgn_file.is_file()

    # Verify all 4 games are valid parseable PGNs
    parsed = 0
    with pgn_file.open("r", encoding="utf-8") as handle:
        while chess.pgn.read_game(handle) is not None:
            parsed += 1
    assert parsed == 4


def test_latency_benchmark_cpu() -> None:
    model = ChessNet(
        version="v2",
        head="wdlp",
        channels=16,
        blocks=1,
        backbone="mobilenet",
        kernel="standard",
        expansion=2,
    )
    recs = benchmark_model_latency(
        model,
        model_name="tiny",
        device_str="cpu",
        batch_sizes=(1, 4),
        warmup_iters=1,
        measure_iters=3,
    )
    assert len(recs) == 2
    assert all(r.positions_per_sec > 0 for r in recs)


def test_score_elo_roundtrip() -> None:
    for d in (-300.0, -50.0, 0.0, 120.0, 400.0):
        assert math.isclose(score_to_elo(elo_to_score(d)), d, abs_tol=1e-6)


def test_footprint_macs_standard_vs_krb() -> None:
    cfg_std = {"version": "v2", "head": "wdlp", "channels": 24, "blocks": 1, "backbone": "mobilenet", "kernel": "standard", "expansion": 3}
    cfg_krb = {**cfg_std, "kernel": "krb"}
    m_std = ChessNet(**cfg_std)
    m_krb = ChessNet(**cfg_krb)

    fp_std = profile_model_footprint(m_std, "std", cfg_std)
    fp_krb = profile_model_footprint(m_krb, "krb", cfg_krb)

    assert fp_std.total_params == fp_krb.total_params
    assert fp_std.theoretical_macs == fp_std.executed_macs
    assert fp_krb.theoretical_macs == fp_std.theoretical_macs
    assert fp_krb.executed_macs > fp_krb.theoretical_macs


def test_detailed_latency_and_pipeline_breakdown_cpu() -> None:
    hw = collect_hardware_info()
    assert hw.cpu_logical_cores >= 1

    model = ChessNet(
        version="v2",
        head="wdlp",
        channels=16,
        blocks=1,
        backbone="mobilenet",
        kernel="standard",
        expansion=2,
    )
    recs = benchmark_inference_detailed(
        model,
        model_name="tiny",
        device_str="cpu",
        precision="fp32",
        batch_sizes=(1, 4),
        warmup_iters=1,
        measure_iters=5,
    )
    assert len(recs) == 2
    for r in recs:
        assert r.p50_ms <= r.p95_ms <= r.p99_ms
        assert r.positions_per_sec > 0

    bd = benchmark_pipeline_breakdown(model, device_str="cpu", n_positions=3)
    assert bd.total_ms > 0
    assert math.isclose(
        bd.total_ms,
        bd.encode_ms + bd.mask_transfer_ms + bd.nn_forward_ms + bd.decode_ms,
        abs_tol=0.01,
    )
